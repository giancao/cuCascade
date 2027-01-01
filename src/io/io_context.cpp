/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "io/detail/io_event.hpp"

#include <cucascade/error.hpp>
#include <cucascade/io/cache/config.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/templated_ioctx.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/stream_pool.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace cucascade::io {
namespace detail {

struct ioctx_access {
  [[nodiscard]] static bool supports_deferred_destroy(ioctx const& ctx) noexcept
  {
    return ctx.supports_deferred_destroy();
  }

  [[nodiscard]] static std::weak_ptr<cache::fs_cache> cache_weak(ioctx const& ctx) noexcept
  {
    return ctx.cache_weak();
  }
};

namespace {

/// The stand-in streams of one device and the event that orders one after a
/// per-thread default stream; recycled via a local FIFO across calls and kept
/// for the process. Returning a lease under OOM destroys the stream outside the
/// lock instead of letting a noexcept destructor abort on deque growth.
struct stand_in_pool {
  static constexpr std::size_t initial_streams = 16;

  explicit stand_in_pool(rmm::cuda_device_id device) : device_id(device)
  {
    rmm::cuda_set_device_raii const guard{device_id};
    for (std::size_t i = 0; i < initial_streams; ++i) {
      idle.emplace_back(rmm::cuda_stream::flags::non_blocking);
    }
    ordering.emplace();
  }

  rmm::cuda_device_id device_id;
  std::mutex mutex;  ///< Guards @c ordering and @c idle.
  std::optional<io_event> ordering;
  std::deque<rmm::cuda_stream> idle;
};

struct stand_in_lease {
  stand_in_pool* pool{nullptr};
  std::optional<rmm::cuda_stream> stream;

  explicit stand_in_lease(stand_in_pool* p) noexcept : pool(p) {}
  stand_in_lease(stand_in_lease const&)            = delete;
  stand_in_lease& operator=(stand_in_lease const&) = delete;

  [[nodiscard]] ::cuda::stream_ref get() const noexcept { return *stream; }

  ~stand_in_lease() noexcept
  {
    if (pool == nullptr || !stream.has_value()) { return; }
    std::optional<rmm::cuda_stream> dropped;
    {
      std::lock_guard const lock(pool->mutex);
      try {
        pool->idle.push_back(std::move(*stream));
      } catch (...) {
        dropped.emplace(std::move(*stream));
      }
      stream.reset();
    }
  }
};

stand_in_pool& stand_ins_of(int device)
{
  static std::mutex mutex;
  static auto* const pools = new std::map<int, std::unique_ptr<stand_in_pool>>{};
  std::lock_guard const lock(mutex);
  auto& pool = (*pools)[device];
  if (pool == nullptr) { pool = std::make_unique<stand_in_pool>(rmm::cuda_device_id{device}); }
  return *pool;
}

/// A pooled non-blocking stream ordered after the work the calling thread has
/// queued on its per-thread default stream of @p device; usable from any thread.
std::shared_ptr<stand_in_lease> per_thread_stand_in(int device)
{
  auto& pool = stand_ins_of(device);
  // Allocate the shared lease outside the lock so any later failure unwinds the
  // lock first and returns any borrowed stream outside the lock.
  auto lease = std::make_shared<stand_in_lease>(&pool);
  rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{device}};
  // A stream waits on the event as recorded when the wait is queued, so the
  // event is free for the next caller as soon as these two calls return.
  std::lock_guard const lock(pool.mutex);
  if (!pool.idle.empty()) {
    lease->stream.emplace(std::move(pool.idle.front()));
    pool.idle.pop_front();
  } else {
    lease->stream.emplace(rmm::cuda_stream::flags::non_blocking);
  }
  check_cuda_status(cudaEventRecord(pool.ordering->get(), cudaStreamPerThread));
  check_cuda_status(cudaStreamWaitEvent(lease->get().get(), pool.ordering->get(), 0));
  return lease;
}

}  // namespace

void resolve_default_streams(std::vector<prepared_io_slice>& slices)
{
  std::vector<std::pair<int, std::shared_ptr<stand_in_lease>>> stand_ins;
  for (auto& slice : slices) {
    if (!slice.has_device_request()) continue;
    if (slice.d_buffer.stream.get() == nullptr) {
      slice.d_buffer.stream = ::cuda::stream_ref{cudaStreamLegacy};
      continue;
    }
    if (slice.d_buffer.stream.get() != cudaStreamPerThread) continue;
    auto const device =
      slice.d_buffer.device_id >= 0 ? slice.d_buffer.device_id : current_cuda_device();
    std::shared_ptr<stand_in_lease> stand_in;
    for (auto const& [served, existing] : stand_ins) {
      if (served == device) stand_in = existing;
    }
    if (stand_in == nullptr) {
      stand_in = per_thread_stand_in(device);
      stand_ins.emplace_back(device, stand_in);
    }
    slice.d_buffer.stream       = stand_in->get();
    slice.d_buffer.stream_owner = stand_in;
  }
}

}  // namespace detail

namespace {

using nvtx_range = nvtx3::scoped_range_in<libcucascade_domain>;

struct io_read_to_host_message {
  static constexpr char const* message{"io:read_to_host"};
};

struct io_write_from_host_message {
  static constexpr char const* message{"io:write_from_host"};
};

[[noreturn]] void throw_errc(std::errc code, std::string const& what)
{
  throw std::system_error(std::make_error_code(code), what);
}

/// Name of a backend in error messages.
[[nodiscard]] std::string_view backend_name(io_context_type type) noexcept
{
  switch (type) {
    case io_context_type::uring: return "uring";
    case io_context_type::restful: return "rest";
    case io_context_type::s3rdma: return "s3rdma";
    case io_context_type::cufile: return "cufile";
  }
  return "ioctx";
}

/// Throw unless @p ctx can write @p obj (with a device source when @p device).
/// A backend that cannot write at all reports @c not_implemented_error; one
/// that writes host sources only reports a plain @c not_supported for a device
/// source.
void require_writable(ioctx const& ctx, io_object const& obj, bool device, char const* operation)
{
  if (!ctx.supports_write()) {
    throw not_implemented_error(std::string(backend_name(ctx.type())) + ": " + operation);
  }
  if (device && !ctx.supports_device_write()) {
    throw_errc(std::errc::not_supported, "ioctx: backend cannot write from device memory");
  }
  if (!obj.writable()) {
    throw_errc(std::errc::bad_file_descriptor,
               "ioctx: '" + obj.object_path() + "' was not opened for writing");
  }
}

}  // namespace

namespace detail {

namespace {
std::exception_ptr const k_fallback_bad_alloc = std::make_exception_ptr(std::bad_alloc{});
}  // namespace

std::size_t& defer_destroy_scope_depth() noexcept
{
  thread_local std::size_t depth = 0;
  return depth;
}

std::size_t& completion_callback_scope_depth() noexcept
{
  thread_local std::size_t depth = 0;
  return depth;
}

std::exception_ptr fallback_bad_alloc_ptr() noexcept { return k_fallback_bad_alloc; }

}  // namespace detail

io_attribution_ledger& global_attribution_ledger(io_attribution_role role) noexcept
{
  static std::array<io_attribution_ledger, 4> ledgers;
  auto const idx = static_cast<std::size_t>(role);
  return ledgers[idx < ledgers.size() ? idx : 0];
}

io_attribution_snapshot global_attribution_snapshot(io_attribution_role role) noexcept
{
  return global_attribution_ledger(role).snapshot();
}

ioctx::ioctx() = default;
ioctx::~ioctx() { shutdown_cache(); }

void ioctx::initialize_cache(
  cucascade::memory::memory_reservation_manager& reservation_manager,
  io::cache::config const& cache_config,
  std::shared_ptr<const cucascade::memory::topology_index> topology_index) noexcept
{
  // One-shot.  Repeated calls are silent no-ops so callers can be
  // robust to multiple wiring sites.
  if (_cache) {
    CUCASCADE_LOG_WARN("ioctx::initialize_cache() called but fs_cache already present");
    return;
  }
  if (!can_use_fs_cache()) {
    CUCASCADE_LOG_WARN(
      "ioctx::initialize_cache() called but backend does not support vector host read");
    return;
  }
  try {
    _cache = std::make_shared<cache::fs_cache>(
      reservation_manager, this, cache_config, std::move(topology_index));
  } catch (const std::exception& e) {
    CUCASCADE_LOG_ERROR("fs_cache construction failed: {}", e.what());
    _cache.reset();
  } catch (...) {
    CUCASCADE_LOG_ERROR("fs_cache construction failed: unknown error");
    _cache.reset();
  }
  // The reactors plan a fragmented fill's extent with
  // cache::fill_span(fill, chunk->offset, their own staging block size).  A
  // cache whose chunks are a different size makes every partial fill compute
  // the wrong extent -- with the larger staging block that is an out-of-bounds
  // write past the end of a pinned chunk.  The two are equal today only because
  // both read the same front HOST arena; refuse the cache rather than let a
  // future split of those resources corrupt the heap silently.
  if (_cache && staging_block_size() != 0 && staging_block_size() != _cache->chunk_size()) {
    CUCASCADE_LOG_ERROR(
      "ioctx::initialize_cache: backend {} stages in {}-byte blocks but the prefetching cache "
      "chunk is {} bytes; the two must match because fragmented fills are planned with the "
      "staging block size -- running without a cache",
      static_cast<int>(type()),
      staging_block_size(),
      _cache->chunk_size());
    auto rejected = std::move(_cache);
    rejected->shutdown();
    return;
  }
  if (_cache) {
    _cache_weak = _cache;
    // The eviction budget is based on reservation limits rounded down to whole chunks.
    // Express it in the same physical-capacity units as each staging allocator's probe.
    auto const& pool = *_cache->_pool;
    double capacity  = 0.0;
    for (auto const* space :
         reservation_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST)) {
      auto const* mr = space->get_memory_resource_of<cucascade::memory::Tier::HOST>();
      // Each getter samples the same allocation counter independently. A concurrent
      // allocation can skew one sum. Take the median per arena, only at cache creation.
      auto const sample = [mr] {
        return static_cast<double>(mr->get_total_allocated_bytes()) +
               static_cast<double>(mr->get_available_memory());
      };
      auto const a = sample();
      auto const b = sample();
      capacity += a == b ? a : std::clamp(sample(), std::min(a, b), std::max(a, b));
    }
    if (capacity > 0.0) {
      auto const budget = static_cast<double>(pool.max_allowed_budget_for_prefetching());
      set_staging_pressure_threshold(std::clamp(0.95 * budget / capacity, 0.05, 0.95));
    }
  }
}

void ioctx::shutdown_cache() noexcept
{
  auto c = std::move(_cache);
  if (c) { c->shutdown(); }
}

std::shared_ptr<io_object> ioctx::create_io_object(std::string path, open_hint /*hint*/)
{
  return create_io_object(std::move(path));
}

std::shared_ptr<io_object> ioctx::create_io_object(std::string path, std::uint64_t /*known_size*/)
{
  return create_io_object(std::move(path));
}

void ioctx::list_objects_paged(
  std::string_view /*bucket*/,
  std::string_view /*prefix*/,
  std::size_t /*page_size*/,
  std::function<bool(rest::s3::list_objects_v2_page const&)> const& /*sink*/,
  std::optional<std::size_t> /*max_scanned*/)
{
  throw not_implemented_error("ioctx: list_objects_paged");
}

std::vector<rest::s3::list_entry> ioctx::list_objects(std::string_view /*bucket*/,
                                                      std::string_view /*prefix*/,
                                                      std::size_t /*page_size*/,
                                                      std::optional<std::size_t> /*max_keys*/)
{
  throw not_implemented_error("ioctx: list_objects");
}

std::size_t ioctx::list_max_matches() const
{
  throw not_implemented_error("ioctx: list_max_matches");
}

void ioctx::resolve_footer_objects(
  std::span<std::string const> /*paths*/,
  std::function<void(rest::footer_resolve_result)> const& /*on_result*/,
  std::stop_token /*stop*/)
{
  throw not_implemented_error("ioctx: resolve_footer_objects");
}

std::exception_ptr ioctx::read_admission_error(io_object const& obj) const noexcept
{
  try {
    validate_read_admission(obj);
  } catch (detail::closed_read const& reason) {
    io_attribution_commit{_attribution, _attribution_role}.commit_failure_category(true);
    return detail::make_error_ptr_from([&] {
      return std::system_error(std::make_error_code(std::errc::operation_canceled), reason.message);
    });
  } catch (...) {
    auto error = std::current_exception();
    io_attribution_commit{_attribution, _attribution_role}.commit_failure(error);
    return error;
  }
  return {};
}

size_t ioctx::host_read_uncached(const io_object& obj, size_t offset, size_t size, uint8_t* dst)
{
  auto const start = std::chrono::steady_clock::now();
  try {
    auto const n          = host_read_io(obj, offset, size, dst);
    auto const elapsed_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
        .count());
    auto record = [&](io_attribution_ledger& target) noexcept {
      target.record_host_read_io(n, elapsed_ns);
      if (_attribution_role == io_attribution_role::disk_spill) {
        target.record_disk_spill_read(n);
      } else {
        target.record_scan_success(n, 0, 0, 0);
      }
    };
    record(*_attribution);
    if (_attribution_role != io_attribution_role::none) {
      record(global_attribution_ledger(_attribution_role));
    }
    return n;
  } catch (...) {
    if (host_read_io_records_failure()) { throw; }
    io_attribution_commit{_attribution, _attribution_role}.commit_failure(std::current_exception());
    throw;
  }
}

size_t ioctx::host_read(const io_object& obj,
                        size_t offset,
                        size_t size,
                        uint8_t* dst,
                        cache::cache_handle* handle,
                        io_priority priority)
{
  auto const& message =
    nvtx3::registered_string_in<libcucascade_domain>::get<io_read_to_host_message>();
  nvtx_range const read_range{message, nvtx3::payload{static_cast<std::uint64_t>(size)}};
  // Without a cache the backend reads synchronously on this thread, bypassing
  // the reactor queues, so the priority only matters on the cache path.
  if (uses_fs_cache()) { return _cache->host_read(obj, offset, size, dst, handle, priority); }
  return host_read_uncached(obj, offset, size, dst);
}

bytes_sender ioctx::host_read_async(const io_object& obj,
                                    size_t offset,
                                    size_t size,
                                    uint8_t* dst,
                                    cache::cache_handle* handle,
                                    io_priority priority) noexcept
{
  if (uses_fs_cache()) { return _cache->host_read_async(obj, offset, size, dst, handle, priority); }
  return host_read_async_io(obj, offset, size, dst, priority);
}

bytes_sender ioctx::device_read_async(const io_object& obj,
                                      size_t offset,
                                      size_t size,
                                      uint8_t* dst,
                                      ::cuda::stream_ref stream,
                                      cache::cache_handle* handle,
                                      io_priority priority) noexcept
{
  if (uses_fs_cache()) {
    return _cache->device_read_async(obj, offset, size, dst, stream, handle, priority);
  }
  return device_read_async_io(obj, offset, size, dst, stream, priority);
}

bytes_sender ioctx::host_read_async_io(
  const io_object& obj, size_t offset, size_t size, uint8_t* dst, io_priority priority) noexcept
{
  if (size == 0) {
    if (auto error = read_admission_error(obj)) return detail::make_error_sender<size_t>(error);
    return detail::make_value_sender<size_t>(0);
  }
  try {
    if (dst == nullptr) throw std::invalid_argument("host read destination is null");
    std::vector<prepared_io_slice> slices{prepared_io_slice{range{offset, size}, host_buffer{dst}}};
    slices.front().priority = resolve_priority(priority, io_priority::high);
    return host_device_readv_async_io(obj, std::move(slices));
  } catch (...) {
    auto error = std::current_exception();
    io_attribution_commit{_attribution, _attribution_role}.commit_failure(error);
    return detail::make_error_sender<size_t>(std::move(error));
  }
}

bytes_sender ioctx::device_read_async_io(const io_object& obj,
                                         size_t offset,
                                         size_t size,
                                         uint8_t* dst,
                                         ::cuda::stream_ref stream,
                                         io_priority priority) noexcept
{
  if (size == 0) {
    if (auto error = read_admission_error(obj)) return detail::make_error_sender<size_t>(error);
    return detail::make_value_sender<size_t>(0);
  }
  try {
    if (dst == nullptr) throw std::invalid_argument("device read destination is null");
    std::vector<prepared_io_slice> slices{
      prepared_io_slice{range{offset, size}, device_buffer{dst, stream}}};
    slices.front().priority = resolve_priority(priority, io_priority::high);
    return host_device_readv_async_io(obj, std::move(slices));
  } catch (...) {
    auto error = std::current_exception();
    io_attribution_commit{_attribution, _attribution_role}.commit_failure(error);
    return detail::make_error_sender<size_t>(std::move(error));
  }
}

bytes_sender ioctx::host_readv_async_io(const io_object& obj,
                                        std::span<const slice> slices,
                                        io_priority priority) noexcept
{
  if (slices.empty()) {
    if (auto error = read_admission_error(obj)) return detail::make_error_sender<size_t>(error);
    return detail::make_value_sender<size_t>(0);
  }
  try {
    auto const resolved = resolve_priority(priority, io_priority::high);
    std::vector<prepared_io_slice> prepared_slices;
    prepared_slices.reserve(slices.size());
    for (auto const& current : slices) {
      if (current.size() == 0) continue;
      if (current.dst == nullptr) throw std::invalid_argument("host readv destination is null");
      prepared_slices.emplace_back(range{current.offset(), current.size()},
                                   host_buffer{current.dst});
      prepared_slices.back().priority = resolved;
    }
    return host_device_readv_async_io(obj, std::move(prepared_slices));
  } catch (...) {
    auto error = std::current_exception();
    io_attribution_commit{_attribution, _attribution_role}.commit_failure(error);
    return detail::make_error_sender<size_t>(std::move(error));
  }
}

bytes_sender ioctx::device_readv_async_io(const io_object& obj,
                                          std::span<const slice> slices,
                                          ::cuda::stream_ref stream,
                                          io_priority priority) noexcept
{
  if (slices.empty()) {
    if (auto error = read_admission_error(obj)) return detail::make_error_sender<size_t>(error);
    return detail::make_value_sender<size_t>(0);
  }
  try {
    auto const resolved = resolve_priority(priority, io_priority::high);
    std::vector<prepared_io_slice> prepared_slices;
    prepared_slices.reserve(slices.size());
    for (auto const& current : slices) {
      if (current.size() == 0) continue;
      if (current.dst == nullptr) throw std::invalid_argument("device readv destination is null");
      prepared_slices.emplace_back(range{current.offset(), current.size()},
                                   device_buffer{current.dst, stream});
      prepared_slices.back().priority = resolved;
    }
    return host_device_readv_async_io(obj, std::move(prepared_slices));
  } catch (...) {
    auto error = std::current_exception();
    io_attribution_commit{_attribution, _attribution_role}.commit_failure(error);
    return detail::make_error_sender<size_t>(std::move(error));
  }
}

// ---------------------------------------------------------------------------
// Writes
// ---------------------------------------------------------------------------

std::shared_ptr<io_object> ioctx::open_io_object_for_write(std::string path,
                                                           write_open_options options)
{
  auto stripped = strip_file_scheme(path);
  // Truncating (or replacing) the file changes its bytes as much as a write.  A
  // backend can truncate and still fail afterwards (building the object), so the
  // path is invalidated on that exit too.
  bool const destructive =
    options.mode == write_mode::create_or_truncate || options.mode == write_mode::create_new;
  std::shared_ptr<io_object> object;
  try {
    object = create_io_object_for_write(stripped, options);
  } catch (...) {
    if (destructive) invalidate_cached(stripped);
    throw;
  }
  if (object == nullptr) return object;
  if (destructive) invalidate_cached(object->object_path());
  return stamped(std::move(object));
}

void ioctx::invalidate_cached(std::string_view object_path) noexcept
{
  if (_cache) { _cache->invalidate(object_path); }
  _metadata_store->invalidate_written(object_path);
}

std::size_t ioctx::host_write(const io_object& obj,
                              std::size_t offset,
                              std::size_t size,
                              const std::uint8_t* src)
{
  auto const& message =
    nvtx3::registered_string_in<libcucascade_domain>::get<io_write_from_host_message>();
  nvtx_range const write_range{message, nvtx3::payload{static_cast<std::uint64_t>(size)}};
  if (size == 0) return 0;
  if (src == nullptr) throw std::invalid_argument("host write source is null");
  constexpr auto max_end = static_cast<std::size_t>(std::numeric_limits<off_t>::max());
  if (size > max_end || offset > max_end - size) {
    throw std::invalid_argument("host write range exceeds the largest file offset");
  }
  require_writable(*this, obj, false, "host_write");

  // Drop cached bytes of the path before and after the write: the second pass
  // catches a prefetch that read pre-write bytes while the write ran.
  invalidate_cached(obj.object_path());
  try {
    auto const written = host_write_io(obj, offset, size, src);
    invalidate_cached(obj.object_path());
    if (_attribution_role == io_attribution_role::disk_spill) {
      _attribution->record_disk_spill_write(written);
      global_attribution_ledger(_attribution_role).record_disk_spill_write(written);
    }
    return written;
  } catch (std::system_error const& e) {
    invalidate_cached(obj.object_path());
    auto record_err = [&](io_attribution_ledger& target) noexcept {
      if (e.code() == std::errc::operation_canceled) {
        target.record_canceled();
      } else {
        target.record_error();
      }
    };
    record_err(*_attribution);
    if (_attribution_role != io_attribution_role::none) {
      record_err(global_attribution_ledger(_attribution_role));
    }
    throw;
  } catch (...) {
    invalidate_cached(obj.object_path());
    _attribution->record_error();
    if (_attribution_role != io_attribution_role::none) {
      global_attribution_ledger(_attribution_role).record_error();
    }
    throw;
  }
}

namespace {

class write_invalidation_source final : public detail::async_source<std::size_t> {
 public:
  write_invalidation_source(ioctx* ctx_raw,
                            bool ctx_managed,
                            std::weak_ptr<ioctx> ctx_weak,
                            std::shared_ptr<ioctx> ctx_keepalive,
                            std::shared_ptr<io_object const> obj_owner,
                            std::shared_ptr<cache::metadata_store> metadata,
                            std::string invalidation_path,
                            bytes_sender backend) noexcept
    : _ctx_raw(ctx_raw),
      _ctx_managed(ctx_managed),
      _ctx_weak(std::move(ctx_weak)),
      _ctx_keepalive(std::move(ctx_keepalive)),
      _obj_owner(std::move(obj_owner)),
      _metadata(std::move(metadata)),
      _invalidation_path(std::move(invalidation_path)),
      _backend(std::move(backend)),
      _attribution(ctx_raw != nullptr ? ctx_raw->attribution_ledger() : nullptr),
      _attribution_role(ctx_raw != nullptr ? ctx_raw->attribution_role()
                                           : io_attribution_role::none)
  {
  }

  void start(detail::waiter<std::size_t>& w) noexcept override
  {
    detail::defer_destroy_scope const defer_guard;
    if (_stop_requested.load(std::memory_order_acquire)) {
      _backend = bytes_sender{};
      _ctx_keepalive.reset();
      w.complete_stopped();
      return;
    }

    if (!_ctx_keepalive && _ctx_managed && _ctx_weak.expired()) {
      _backend = bytes_sender{};
      if (!w.external_failure_attribution) {
        io_attribution_commit{_attribution, _attribution_role}.commit_failure_category(
          /*canceled=*/true);
      }
      auto err = detail::make_error_ptr_from([] {
        return std::system_error(std::make_error_code(std::errc::operation_canceled),
                                 "ioctx: context destroyed before write start");
      });
      w.complete_error(std::move(err), /*is_canceled=*/true);
      return;
    }

    auto const& path = _obj_owner->object_path();
    if (auto current_cache = detail::ioctx_access::cache_weak(*_ctx_raw).lock()) {
      _pending = current_cache->invalidate_later(std::move(_invalidation_path));
      if (!_pending) {
        current_cache.reset();
        _backend = bytes_sender{};
        _ctx_keepalive.reset();
        if (_stop_requested.load(std::memory_order_acquire)) {
          w.complete_stopped();
        } else {
          if (!w.external_failure_attribution) {
            io_attribution_commit{_attribution, _attribution_role}.commit_failure_category(
              /*canceled=*/true);
          }
          auto err = detail::make_error_ptr_from([] {
            return std::system_error(std::make_error_code(std::errc::operation_canceled),
                                     "ioctx: fs_cache shutting down before write start");
          });
          w.complete_error(std::move(err), /*is_canceled=*/true);
        }
        return;
      }
      current_cache->invalidate(path);
      _metadata->invalidate_written(path);
      current_cache.reset();
    } else {
      _metadata->invalidate_written(path);
    }

    _waiter = &w;
    this->add_ref();
    _child_op.emplace(detail::in_place_from(
      [this]() noexcept { return stdexec::connect(std::move(_backend), child_receiver{this}); }));
    stdexec::start(*_child_op);
  }

  void request_stop() noexcept override
  {
    _stop_requested.store(true, std::memory_order_release);
    _child_stop.request_stop();
  }

 private:
  struct child_env {
    stdexec::inplace_stop_token token;

    [[nodiscard]] stdexec::inplace_stop_token query(stdexec::get_stop_token_t) const noexcept
    {
      return token;
    }
  };

  struct child_receiver {
    using receiver_concept = stdexec::receiver_t;

    write_invalidation_source* self;

    [[nodiscard]] child_env get_env() const noexcept { return {self->_child_stop.get_token()}; }

    void set_value(std::size_t bytes) && noexcept
    {
      detail::defer_destroy_scope defer_guard;
      auto* raw = self;
      detail::source_ref<std::size_t> keep(raw, detail::adopt_ref);
      raw->_child_op.reset();
      raw->_pending.fire();
      raw->_metadata->invalidate_written(raw->_obj_owner->object_path());
      auto* waiter  = raw->_waiter;
      auto ctx_keep = std::move(raw->_ctx_keepalive);
      keep.reset();
      waiter->complete_value(bytes);
    }

    void set_error(std::exception_ptr err) && noexcept
    {
      std::move(*this).set_error_classified(std::move(err), false);
    }

    void set_error_classified(std::exception_ptr err, bool is_canceled) && noexcept
    {
      detail::defer_destroy_scope defer_guard;
      auto* raw = self;
      detail::source_ref<std::size_t> keep(raw, detail::adopt_ref);
      raw->_child_op.reset();
      raw->_pending.fire();
      raw->_metadata->invalidate_written(raw->_obj_owner->object_path());
      auto* waiter  = raw->_waiter;
      auto ctx_keep = std::move(raw->_ctx_keepalive);
      keep.reset();
      waiter->complete_error(std::move(err), is_canceled);
    }

    void set_stopped() && noexcept { std::move(*this).set_stopped_classified(false); }

    void set_stopped_classified(bool by_shutdown) && noexcept
    {
      detail::defer_destroy_scope defer_guard;
      auto* raw = self;
      detail::source_ref<std::size_t> keep(raw, detail::adopt_ref);
      raw->_child_op.reset();
      raw->_pending.fire();
      raw->_metadata->invalidate_written(raw->_obj_owner->object_path());
      auto* waiter  = raw->_waiter;
      auto ctx_keep = std::move(raw->_ctx_keepalive);
      keep.reset();
      waiter->complete_stopped(by_shutdown);
    }
  };

  using child_op_t =
    decltype(stdexec::connect(std::declval<bytes_sender>(), std::declval<child_receiver>()));

  ioctx* _ctx_raw{nullptr};
  bool _ctx_managed{false};
  std::weak_ptr<ioctx> _ctx_weak;
  std::shared_ptr<ioctx> _ctx_keepalive;
  std::shared_ptr<io_object const> _obj_owner;
  std::shared_ptr<cache::metadata_store> _metadata;
  std::string _invalidation_path;
  bytes_sender _backend;
  std::shared_ptr<io_attribution_ledger> _attribution;
  io_attribution_role _attribution_role{io_attribution_role::none};
  cache::fs_cache::pending_invalidation _pending;
  detail::waiter<std::size_t>* _waiter{nullptr};
  std::atomic<bool> _stop_requested{false};
  // Declared before `_child_op` (I-STOP-BEFORE-START).
  stdexec::inplace_stop_source _child_stop;
  std::optional<child_op_t> _child_op;
};

}  // namespace

bytes_sender ioctx::host_write_async(const io_object& obj,
                                     std::size_t offset,
                                     std::size_t size,
                                     const std::uint8_t* src,
                                     io_priority priority) noexcept
{
  write_slice const slice{offset, size, src};
  return submit_write(
    obj, std::span{&slice, 1}, {}, ::cuda::stream_ref{cudaStream_t{nullptr}}, priority);
}

bytes_sender ioctx::device_write_async(const io_object& obj,
                                       std::size_t offset,
                                       std::size_t size,
                                       const std::uint8_t* src,
                                       ::cuda::stream_ref stream,
                                       io_priority priority) noexcept
{
  write_slice const slice{offset, size, src};
  return submit_write(obj, {}, std::span{&slice, 1}, stream, priority);
}

bytes_sender ioctx::host_writev_async(const io_object& obj,
                                      std::span<const write_slice> slices,
                                      io_priority priority) noexcept
{
  return submit_write(obj, slices, {}, ::cuda::stream_ref{cudaStream_t{nullptr}}, priority);
}

bytes_sender ioctx::device_writev_async(const io_object& obj,
                                        std::span<const write_slice> slices,
                                        ::cuda::stream_ref stream,
                                        io_priority priority) noexcept
{
  return submit_write(obj, {}, slices, stream, priority);
}

bytes_sender ioctx::mixed_writev_async(const io_object& obj,
                                       std::span<const write_slice> host_slices,
                                       std::span<const write_slice> device_slices,
                                       ::cuda::stream_ref stream,
                                       io_priority priority) noexcept
{
  return submit_write(obj, host_slices, device_slices, stream, priority);
}

bytes_sender ioctx::submit_write(const io_object& obj,
                                 std::span<const write_slice> host_slices,
                                 std::span<const write_slice> device_slices,
                                 ::cuda::stream_ref stream,
                                 io_priority priority) noexcept
{
  try {
    auto const resolved = resolve_priority(priority, io_priority::high);
    std::vector<prepared_io_slice> slices;
    slices.reserve(host_slices.size() + device_slices.size());
    for (auto const& current : host_slices) {
      if (current.size() == 0) continue;
      if (current.src == nullptr) throw std::invalid_argument("host write source is null");
      slices.push_back(make_host_write_slice(current.rng, current.src, resolved));
    }
    bool const has_device = std::ranges::any_of(
      device_slices, [](write_slice const& current) { return current.size() != 0; });
    for (auto const& current : device_slices) {
      if (current.size() == 0) continue;
      if (current.src == nullptr) throw std::invalid_argument("device write source is null");
      slices.push_back(make_device_write_slice(current.rng, current.src, stream, -1, resolved));
    }
    if (slices.empty()) return detail::make_value_sender<std::size_t>(0);
    require_writable(*this, obj, has_device, "write");

    auto backend = mixed_writev_async_io(obj, std::move(slices));
    // Call-time backend rejection (foreign object, unsupported write, overlapping slices):
    // short-circuit without constructing write_invalidation_source or invalidating cache/metadata.
    if (detail::is_inline_error(backend)) { return backend; }

    auto obj_owner      = obj.shared_from_this();
    auto ctx_shared     = weak_from_this().lock();
    bool const deferred = supports_deferred_destroy();
    if (deferred && !ctx_shared) {
      throw std::logic_error("ioctx: deferred-destroy backend requires shared ownership");
    }
    bool const ctx_managed = (ctx_shared != nullptr);
    std::weak_ptr<ioctx> ctx_weak;
    std::shared_ptr<ioctx> ctx_keepalive;
    if (deferred) {
      ctx_keepalive = std::move(ctx_shared);
    } else if (ctx_managed) {
      ctx_weak = ctx_shared;
    }

    // Pre-copy the path string while inside the try-block so start() moves it into
    // invalidate_later() without allocating in noexcept code.
    std::string inv_path{obj.object_path()};
    detail::source_ref<std::size_t> src(new write_invalidation_source(this,
                                                                      ctx_managed,
                                                                      std::move(ctx_weak),
                                                                      std::move(ctx_keepalive),
                                                                      std::move(obj_owner),
                                                                      _metadata_store,
                                                                      std::move(inv_path),
                                                                      std::move(backend)),
                                        detail::adopt_ref);
    return detail::make_source_sender<std::size_t>(std::move(src));
  } catch (...) {
    auto error = std::current_exception();
    io_attribution_commit{_attribution, _attribution_role}.commit_failure(error);
    return detail::make_error_sender<std::size_t>(std::move(error));
  }
}

void ioctx::flush(const io_object& obj)
{
  require_writable(*this, obj, false, "flush");
  flush_io(obj);
}

done_sender ioctx::flush_async(const io_object& obj, io_priority priority) noexcept
{
  try {
    require_writable(*this, obj, false, "flush_async");
  } catch (...) {
    auto error = std::current_exception();
    io_attribution_commit{_attribution, _attribution_role}.commit_failure(error);
    return detail::make_error_sender<void>(std::move(error));
  }
  return flush_async_io(obj, resolve_priority(priority, io_priority::high));
}

// -- Default write hooks: not implemented ---------------------------------------

std::shared_ptr<io_object> ioctx::create_io_object_for_write(std::string /*path*/,
                                                             write_open_options /*options*/)
{
  throw not_implemented_error(std::string(backend_name(type())) + ": open_io_object_for_write");
}

std::size_t ioctx::host_write_io(const io_object& /*obj*/,
                                 std::size_t /*offset*/,
                                 std::size_t /*size*/,
                                 const std::uint8_t* /*src*/)
{
  throw not_implemented_error(std::string(backend_name(type())) + ": host_write");
}

bytes_sender ioctx::mixed_writev_async_io(const io_object& /*obj*/,
                                          std::vector<prepared_io_slice>&& slices) noexcept
{
  detail::defer_destroy_scope const guard;
  auto error = detail::make_error_ptr_from([this] {
    return not_implemented_error(std::string(backend_name(type())) + ": mixed_writev_async");
  });
  for (auto& slice : slices) {
    if (slice.on_complete) { (*slice.on_complete)(slice.h_buffer.fragments(), false); }
  }
  return detail::make_error_sender<std::size_t>(std::move(error));
}

void ioctx::flush_io(const io_object& /*obj*/)
{
  throw not_implemented_error(std::string(backend_name(type())) + ": flush");
}

done_sender ioctx::flush_async_io(const io_object& /*obj*/, io_priority /*priority*/) noexcept
{
  return detail::make_error_sender<void>(detail::make_error_ptr_from(
    [this] { return not_implemented_error(std::string(backend_name(type())) + ": flush_async"); }));
}

}  // namespace cucascade::io
