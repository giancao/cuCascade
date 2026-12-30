/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

// Compiled with -Dkvikio=cucascade_kvikio (cmake/kvikio_private.cmake): every `kvikio`
// reference below, and in KvikIO's headers, names the private static copy.

#include "io/detail/kvikio_adapter.hpp"

#include <cucascade/error.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/cache/types.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/io_request.hpp>
#include <cucascade/io/rest/rest_reactor.hpp>
#include <cucascade/io/templated_ioctx.hpp>
#include <cucascade/log/logging.hpp>

#include <kvikio/experimental/http_options.hpp>
#include <kvikio/logger.hpp>

#include <sched.h>
#include <stdexec/execution.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace cucascade::io::detail::kvikio_adapter {

namespace {

std::atomic<std::uint64_t> g_deferred_destroy_count{0};

void forward_record(int lvl, char const* message)
{
  auto const level = lvl <= 0   ? log::level::trace
                     : lvl == 1 ? log::level::debug
                     : lvl == 2 ? log::level::info
                     : lvl == 3 ? log::level::warn
                                : log::level::error;
  CUCASCADE_LOG_IMPL(level, "kvikio: {}", std::string_view{message});
}

[[nodiscard]] rapids_logger::level_enum to_kvikio_level(log::level level) noexcept
{
  switch (level) {
    case log::level::trace: return rapids_logger::level_enum::trace;
    case log::level::debug: return rapids_logger::level_enum::debug;
    case log::level::info: return rapids_logger::level_enum::info;
    case log::level::warn: return rapids_logger::level_enum::warn;
    case log::level::error: return rapids_logger::level_enum::error;
    case log::level::fatal: return rapids_logger::level_enum::critical;
    case log::level::off: return rapids_logger::level_enum::off;
  }
  return rapids_logger::level_enum::warn;
}

[[nodiscard]] bool is_fatal_cuda_error(std::exception_ptr const& ep) noexcept
{
  if (ep == nullptr) { return false; }
  try {
    std::rethrow_exception(ep);
  } catch (cucascade::cuda_status_error const& e) {
    return io::detail::fatal_io_status(e.error_code());
  } catch (...) {
    return false;
  }
}

[[nodiscard]] bool is_canceled_error(std::exception_ptr const& ep) noexcept
{
  if (ep == nullptr) { return false; }
  try {
    std::rethrow_exception(ep);
  } catch (std::system_error const& e) {
    return e.code() == std::errc::operation_canceled;
  } catch (...) {
    return false;
  }
}

void merge_error(std::exception_ptr& current, std::exception_ptr incoming) noexcept
{
  if (incoming == nullptr) { return; }
  if (current == nullptr) {
    current = std::move(incoming);
    return;
  }
  if (is_fatal_cuda_error(current)) { return; }
  if (is_fatal_cuda_error(incoming)) {
    current = std::move(incoming);
    return;
  }
  if (is_canceled_error(current) && !is_canceled_error(incoming)) { current = std::move(incoming); }
}

[[nodiscard]] std::string make_remote_cache_id(std::string const& path,
                                               std::string const& etag,
                                               bool has_strong_identity)
{
  if (has_strong_identity) { return rest::rest_io_object::generation_key(path, etag); }
  static std::atomic<std::uint64_t> next_open{0};
  return rest::rest_io_object::generation_key(
    path, "open#" + std::to_string(next_open.fetch_add(1, std::memory_order_relaxed)));
}

/// Constructs an immovable stdexec operation state in place inside std::optional.
template <class Make>
struct in_place_from {
  Make make;
  // NOLINTNEXTLINE(google-explicit-constructor)
  operator std::invoke_result_t<Make>() && { return make(); }
};
template <class Make>
in_place_from(Make) -> in_place_from<Make>;

struct batch_job;

struct sub_batch_receiver {
  using receiver_concept = stdexec::receiver_t;
  batch_job* job;

  void set_value(std::size_t) && noexcept;
  void set_error(std::exception_ptr error) && noexcept;
  void set_stopped() && noexcept;
};

struct sub_batch_key {
  bool has_device{false};
  int device_id{-1};
  CUstream stream{nullptr};
  kx::IoPriority priority{kx::IoPriority::HIGH};

  bool operator==(sub_batch_key const&) const noexcept = default;
};

struct batch_job {
  struct target {
    std::size_t slice_index{0};
    cache::cached_chunk* chunk{nullptr};  ///< non-null for fragmented cache chunks
    bool submitted{false};
    std::atomic<bool> reported{false};
  };

  struct pending_slice_desc {
    sub_batch_key key;
    kx::ReadSlice slice;
    std::size_t host_chunks_offset{0};
    std::size_t host_chunks_count{0};
  };

  struct sub_batch {
    sub_batch_key key;
    std::size_t slices_offset{0};
    std::size_t slices_count{0};
    std::optional<stdexec::connect_result_t<kx::BytesSender, sub_batch_receiver>> op;
  };

  std::shared_ptr<ioctx const> ctx_keepalive;
  std::shared_ptr<kx::IoContext> kx_ctx;
  std::atomic<bool> const* ctx_closed{nullptr};
  char const* caller_tag{"kvikio_ioctx"};
  bool defer_host_publication{false};

  std::vector<prepared_io_slice> slices;
  std::vector<kx::HostChunk> host_chunks;
  std::vector<kx::ReadSlice> ordered_slices;
  std::unique_ptr<target[]> targets;
  std::size_t target_count{0};
  std::deque<sub_batch> sub_batches;

  std::size_t logical_bytes{0};
  io_attribution_commit attribution{};

  std::atomic<std::size_t> pending_batches{0};
  std::mutex err_mtx;
  std::exception_ptr error;

  exec::promise<std::size_t> promise;
  std::shared_ptr<batch_job> self;

  void complete_target(target& t, bool success) noexcept
  {
    auto& slice = slices[t.slice_index];
    if (slice.on_complete == nullptr) { return; }
    if (t.chunk != nullptr) {
      (*slice.on_complete)(std::span<cache::cached_chunk* const>{&t.chunk, 1}, success);
    } else {
      (*slice.on_complete)(std::span<cache::cached_chunk* const>{}, success);
    }
  }

  static void on_chunk_ready(std::span<kx::ReadyChunk const> ready, void* user) noexcept
  {
    io::detail::defer_destroy_scope const guard;
    auto* job                       = static_cast<batch_job*>(user);
    constexpr std::size_t max_batch = 32;
    std::array<cache::cached_chunk*, max_batch> cached{};
    std::size_t cached_count = 0;
    std::size_t cached_slice = 0;

    auto flush_cached = [&]() noexcept {
      if (cached_count == 0) { return; }
      auto& slice = job->slices[cached_slice];
      if (slice.on_complete != nullptr) {
        (*slice.on_complete)(std::span<cache::cached_chunk* const>{cached.data(), cached_count},
                             true);
      }
      cached_count = 0;
    };

    for (auto const& rc : ready) {
      // R04: only MemoryKind::HOST drives fs_cache chunk publication. For dual-target
      // slices KvikIO withholds MemoryKind::HOST until H2D DMA has finished reading
      // the chunk (or the stream has drained on H2D error), guaranteeing zero DMA race.
      if (rc.memory_kind != kx::MemoryKind::HOST) { continue; }
      auto const idx = static_cast<std::size_t>(rc.id);
      if (idx >= job->target_count) { continue; }
      auto& t = job->targets[idx];
      if (!t.submitted) { continue; }
      if (t.reported.exchange(true, std::memory_order_acq_rel)) { continue; }
      // Only local io_uring allows a ready target to be released before
      // terminal completion. For HTTP, remember valid siblings across errors.
      if (job->defer_host_publication) { continue; }
      if (t.chunk == nullptr) {
        flush_cached();
        job->complete_target(t, true);
        continue;
      }
      if (cached_count != 0 && (t.slice_index != cached_slice || cached_count == max_batch)) {
        flush_cached();
      }
      cached_slice           = t.slice_index;
      cached[cached_count++] = t.chunk;
    }
    flush_cached();
  }

  void on_sub_batch_done(std::exception_ptr incoming, bool stopped) noexcept
  {
    io::detail::defer_destroy_scope const guard;
    if (incoming != nullptr || stopped) {
      bool const closed = ctx_closed != nullptr && ctx_closed->load(std::memory_order_acquire);
      std::exception_ptr translated =
        incoming != nullptr ? translate_exception(std::move(incoming), closed, caller_tag)
                            : make_canceled_ptr("kvikio: read was canceled");
      std::lock_guard<std::mutex> lock(err_mtx);
      merge_error(error, std::move(translated));
    }
    if (pending_batches.fetch_sub(1, std::memory_order_acq_rel) == 1) { finalize(); }
  }

  void finalize() noexcept
  {
    auto keep = std::move(self);
    // The last acq_rel decrement observes every writer to error.
    auto const final_error = std::move(error);
    bool const success     = (final_error == nullptr);

    // Every sub-batch and every on_chunk_ready call strictly happened-before here.
    // Never publish an unsubmitted target (e.g. past-EOF fragmented chunk) or an
    // undelivered cache chunk as READY (A-P0-2).
    for (std::size_t i = 0; i < target_count; ++i) {
      auto& t = targets[i];
      if (t.reported.load(std::memory_order_acquire)) {
        if (defer_host_publication) { complete_target(t, true); }
      } else {
        complete_target(t, success && t.submitted && t.chunk == nullptr);
      }
    }

    if (success) {
      attribution.commit_success();
    } else {
      attribution.commit_failure(final_error);
    }

    try {
      if (final_error != nullptr) {
        promise.set_exception(std::move(final_error));
      } else {
        promise.set_value(logical_bytes);
      }
    } catch (...) {
      CUCASCADE_LOG_ERROR("{}: failed to fulfill read promise", caller_tag);
    }
    // `keep` drops here while io::detail::defer_destroy_scope is active, so if
    // `ctx_keepalive` is the final reference to the KvikIO ioctx, its custom
    // deleter defers destruction safely to the lifetime_domain reaper thread.
  }
};

void sub_batch_receiver::set_value(std::size_t) && noexcept
{
  job->on_sub_batch_done(nullptr, false);
}
void sub_batch_receiver::set_error(std::exception_ptr error) && noexcept
{
  job->on_sub_batch_done(std::move(error), false);
}
void sub_batch_receiver::set_stopped() && noexcept { job->on_sub_batch_done(nullptr, true); }

}  // namespace

void forward_kvikio_logs(char const* caller_tag) noexcept
{
  static std::once_flag once;
  std::call_once(once, [caller_tag] {
    try {
      auto& logger = kvikio::default_logger();
      if (std::getenv("KVIKIO_LOG_LEVEL") == nullptr) {
        logger.set_level(to_kvikio_level(log::get_min_level()));
      }
      logger.sinks().push_back(std::make_shared<rapids_logger::callback_sink_mt>(&forward_record));
    } catch (std::exception const& e) {
      CUCASCADE_LOG_WARN("{}: cannot forward KvikIO logs: {}", caller_tag, e.what());
    }
  });
}

std::exception_ptr make_canceled_ptr(char const* what) noexcept
try {
  return std::make_exception_ptr(
    std::system_error(std::make_error_code(std::errc::operation_canceled), what));
} catch (...) {
  return std::current_exception();
}

cudaError_t cu_result_to_cuda_error(CUresult code) noexcept
{
  switch (code) {
    case CUDA_SUCCESS: return cudaSuccess;
    case CUDA_ERROR_INVALID_VALUE: return cudaErrorInvalidValue;
    case CUDA_ERROR_OUT_OF_MEMORY: return cudaErrorMemoryAllocation;
    case CUDA_ERROR_NOT_INITIALIZED: return cudaErrorInitializationError;
    case CUDA_ERROR_DEINITIALIZED: return cudaErrorCudartUnloading;
    case CUDA_ERROR_NO_DEVICE: return cudaErrorNoDevice;
    case CUDA_ERROR_INVALID_DEVICE: return cudaErrorInvalidDevice;
    case CUDA_ERROR_INVALID_CONTEXT: return cudaErrorDeviceUninitialized;
    case CUDA_ERROR_ECC_UNCORRECTABLE: return cudaErrorECCUncorrectable;
    case CUDA_ERROR_ILLEGAL_ADDRESS: return cudaErrorIllegalAddress;
    case CUDA_ERROR_LAUNCH_TIMEOUT: return cudaErrorLaunchTimeout;
    case CUDA_ERROR_CONTEXT_IS_DESTROYED: return cudaErrorContextIsDestroyed;
    case CUDA_ERROR_ASSERT: return cudaErrorAssert;
    case CUDA_ERROR_HARDWARE_STACK_ERROR: return cudaErrorHardwareStackError;
    case CUDA_ERROR_ILLEGAL_INSTRUCTION: return cudaErrorIllegalInstruction;
    case CUDA_ERROR_MISALIGNED_ADDRESS: return cudaErrorMisalignedAddress;
    case CUDA_ERROR_INVALID_ADDRESS_SPACE: return cudaErrorInvalidAddressSpace;
    case CUDA_ERROR_INVALID_PC: return cudaErrorInvalidPc;
    case CUDA_ERROR_LAUNCH_FAILED: return cudaErrorLaunchFailure;
    case CUDA_ERROR_MPS_CLIENT_TERMINATED: return cudaErrorMpsClientTerminated;
    case CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED: return cudaErrorStreamCaptureUnsupported;
    case CUDA_ERROR_STREAM_CAPTURE_INVALIDATED: return cudaErrorStreamCaptureInvalidated;
    case CUDA_ERROR_UNKNOWN: return cudaErrorUnknown;
    default: return static_cast<cudaError_t>(code);
  }
}

std::exception_ptr translate_exception(std::exception_ptr ep,
                                       bool context_closed,
                                       char const* caller_tag) noexcept
try {
  if (ep == nullptr) { return nullptr; }
  try {
    std::rethrow_exception(ep);
  } catch (kx::NotImplementedError const& e) {
    return std::make_exception_ptr(not_implemented_error(e.what()));
  } catch (kx::ObjectChangedError const& e) {
    return std::make_exception_ptr(
      object_changed_error(e.object_path(), e.expected_tag(), e.observed_tag()));
  } catch (kx::CredentialError const& e) {
    return std::make_exception_ptr(credential_error(e.what()));
  } catch (kx::CudaError const& e) {
    auto const status = cu_result_to_cuda_error(e.code());
    return std::make_exception_ptr(
      cuda_status_error(status,
                        std::string(caller_tag) + ": CUDA driver error (CUresult=" +
                          std::to_string(static_cast<int>(e.code())) + "): " + e.what()));
  } catch (std::invalid_argument const&) {
    return ep;
  } catch (std::logic_error const& e) {
    if (context_closed) { return make_canceled_ptr(e.what()); }
    return ep;
  } catch (...) {
    return ep;
  }
} catch (...) {
  // Formatting the translated exception can itself run out of memory.
  return std::current_exception();
}

std::vector<int> intersect_with_process_affinity(std::vector<int> const& requested,
                                                 char const* caller_tag)
{
  if (requested.empty()) { return {}; }
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (::sched_getaffinity(0, sizeof(mask), &mask) != 0) { return {}; }
  std::vector<int> result;
  result.reserve(requested.size());
  for (int const cpu : requested) {
    if (cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(static_cast<std::size_t>(cpu), &mask)) {
      result.push_back(cpu);
    }
  }
  if (result.empty()) {
    CUCASCADE_LOG_WARN(
      "{}: NUMA CPU list has empty intersection with process affinity; "
      "leaving reactor workers unpinned",
      caller_tag);
  }
  return result;
}

kx::IoPriority to_kvikio_priority(io_priority priority) noexcept
{
  return resolve_priority(priority, io_priority::high) == io_priority::low ? kx::IoPriority::LOW
                                                                           : kx::IoPriority::HIGH;
}

int current_cuda_device(char const* caller_tag)
{
  int device        = 0;
  auto const status = cudaGetDevice(&device);
  if (status != cudaSuccess) {
    throw cuda_status_error(status, std::string(caller_tag) + ": cudaGetDevice");
  }
  return device;
}

kvikio_io_object::kvikio_io_object(std::string path,
                                   kx::IoObject handle,
                                   ioctx const* owner,
                                   bool is_remote)
  : _path(std::move(path)),
    _handle(std::move(handle)),
    _size(_handle.size()),
    _owner(owner->weak_from_this()),
    _is_remote(is_remote)
{
  auto const id = _handle.identity();
  if (_is_remote) {
    _etag                = std::string(_handle.etag());
    _has_strong_identity = !id.empty() && !_etag.empty();
    _cache_id            = make_remote_cache_id(_path, _etag, _has_strong_identity);
  } else {
    _cache_id = _path;
    if (!id.empty()) {
      _identity.kind = identity_kind::object_tag;
      _identity.size = _size;
      _identity.version.assign(id.data(), id.size());
      _has_strong_identity = true;
    }
  }
}

kvikio_io_object const& as_kvikio_object(io_object const& object,
                                         ioctx const* expected_owner,
                                         char const* caller_tag)
{
  auto const* file = dynamic_cast<kvikio_io_object const*>(&object);
  if (file == nullptr) {
    throw std::invalid_argument(std::string(caller_tag) + ": io_object was not opened by a " +
                                caller_tag);
  }
  if (expected_owner != nullptr && !file->owned_by(*expected_owner)) {
    throw std::invalid_argument(std::string(caller_tag) + ": io_object was opened by a different " +
                                caller_tag);
  }
  return *file;
}

static void fail_unsubmitted_slices(std::vector<prepared_io_slice>& pending) noexcept
{
  for (auto& slice : pending) {
    if (slice.on_complete != nullptr) {
      (*slice.on_complete)(slice.h_buffer.fragments(), false);
      slice.on_complete.reset();
    }
  }
}

exec::semi_future<std::size_t> reject_mixed_readv(std::vector<prepared_io_slice>& pending,
                                                  std::exception_ptr error) noexcept
{
  exec::semi_future<std::size_t> future;
  try {
    future = exec::make_semi_future<std::size_t>(std::move(error));
  } catch (std::bad_alloc const&) {
    // A ready state is required even to report allocation failure.
    future = exec::make_semi_future<std::size_t>(std::current_exception());
  }
  fail_unsubmitted_slices(pending);
  return future;
}

std::size_t run_host_read(ioctx const& owner,
                          std::shared_ptr<kx::IoContext> const& kx_ctx,
                          std::atomic<bool> const& closed,
                          io_object const& obj,
                          std::size_t offset,
                          std::size_t size,
                          std::uint8_t* dst,
                          char const* caller_tag)
try {
  auto const& file = as_kvikio_object(obj, &owner, caller_tag);

  if (size == 0 || offset >= file.size()) { return 0; }
  if (dst == nullptr) { throw std::invalid_argument("host read destination is null"); }
  size = std::min(size, file.size() - offset);

  kx::ReadSlice slice{};
  slice.range       = kx::ByteRange{offset, size};
  slice.host_buffer = dst;
  kx::ReadOptions opts{};
  opts.priority = kx::IoPriority::HIGH;

  try {
    auto const result = stdexec::sync_wait(kx_ctx->read(file.handle(), slice, opts));
    if (!result.has_value()) {
      throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                              std::string(caller_tag) + ": host read was canceled");
    }
    return std::get<0>(*result);
  } catch (...) {
    std::rethrow_exception(translate_exception(
      std::current_exception(), closed.load(std::memory_order_acquire), caller_tag));
  }
} catch (...) {
  io_attribution_commit{owner.attribution_ledger(), owner.attribution_role()}.commit_failure(
    std::current_exception());
  throw;
}

exec::semi_future<std::size_t> submit_mixed_readv(ioctx& owner,
                                                  std::shared_ptr<kx::IoContext> kx_ctx,
                                                  submission_tracker::scope&& submission,
                                                  std::atomic<bool> const& closed,
                                                  std::size_t staging_block_size,
                                                  bool has_device_staging,
                                                  io_object const& obj,
                                                  std::vector<prepared_io_slice>&& input_slices,
                                                  char const* caller_tag) noexcept
{
  io::detail::defer_destroy_scope const guard;
  auto keepalive        = owner.shared_from_this();
  auto submission_guard = std::move(submission);

  std::shared_ptr<batch_job> job;
  exec::semi_future<std::size_t> future;
  try {
    auto const& file = as_kvikio_object(obj, &owner, caller_tag);

    if (input_slices.empty()) { return exec::make_semi_future<std::size_t>(0); }

    // An inline EOF callback may drop the last external file handle before
    // the remaining slices have been connected to their senders.
    auto const file_owner       = file.shared_from_this();
    std::size_t const file_size = file.size();

    job                         = std::make_shared<batch_job>();
    job->ctx_keepalive          = std::move(keepalive);
    job->kx_ctx                 = std::move(kx_ctx);
    job->ctx_closed             = &closed;
    job->caller_tag             = caller_tag;
    job->defer_host_publication = owner.type() == io_context_type::restful;
    job->attribution.ledger     = owner.attribution_ledger();
    job->attribution.role       = owner.attribution_role();

    // Even inline EOF callbacks can release resources needed to construct a result.
    future = job->promise.get_semi_future();
    job->slices.reserve(input_slices.size());
    int resolved_current_device = -1;

    // 1. Validate, drop empty / past-EOF slices, clamp logical windows, compute R12 attribution.
    for (auto& slice : input_slices) {
      if (slice.is_write() || slice.is_flush()) {
        throw not_implemented_error(std::string(caller_tag) +
                                    ": write/flush slices are not supported");
      }
      if (slice.rng.size == 0 || slice.rng.offset >= file_size) {
        if (slice.is_fragmented()) {
          CUCASCADE_LOG_WARN(
            "{}: dropping fragmented slice [{}, +{}) outside object of {} bytes; "
            "caller must clamp to EOF",
            caller_tag,
            slice.rng.offset,
            slice.rng.size,
            file_size);
        }
        if (slice.on_complete != nullptr) {
          (*slice.on_complete)(slice.h_buffer.fragments(), false);
          slice.on_complete.reset();
        }
        continue;
      }

      if (!slice.has_host_request() && !slice.has_device_request()) {
        throw std::invalid_argument(std::string(caller_tag) +
                                    ": slice has neither host nor device target");
      }
      if (slice.has_device_request() && !has_device_staging) {
        throw std::system_error(
          std::make_error_code(std::errc::not_supported),
          std::string(caller_tag) + ": device read on a 0-GPU host-only context");
      }

      slice.rng.size = std::min(slice.rng.size, file_size - slice.rng.offset);
      if (slice.rng.size > std::numeric_limits<std::size_t>::max() - job->logical_bytes) {
        throw std::overflow_error(std::string(caller_tag) + ": mixed read byte count overflow");
      }
      job->logical_bytes += slice.rng.size;

      if (slice.has_device_request() && slice.d_buffer.device_id < 0) {
        if (resolved_current_device < 0) {
          resolved_current_device = current_cuda_device(caller_tag);
        }
        slice.d_buffer.device_id = resolved_current_device;
      }

      if (slice.is_prefetch) {
        job->attribution.prefetch_bytes += slice.rng.size;
      } else if (slice.has_host_request() && slice.has_device_request()) {
        job->attribution.dual_target_bytes += slice.rng.size;
        if (slice.is_fragmented() && slice.h_buffer.fragments().size() > 1) {
          ++job->attribution.dual_merged_slices;
        }
      } else if (slice.has_device_request()) {
        job->attribution.demand_device_bytes += slice.rng.size;
      } else {
        job->attribution.demand_host_bytes += slice.rng.size;
      }

      job->slices.push_back(std::move(slice));
    }

    if (job->slices.empty()) {
      job->promise.set_value(std::size_t{0});
      return future;
    }

    // Pin nullptr -> cudaStreamLegacy and replace cudaStreamPerThread with a borrowed stand-in
    // stream (kept alive via `slice.d_buffer.stream_owner` inside `job->slices`), matching
    // `uring_ioctx` / `rest_ioctx` provider parity while keeping KvikIO PTDS-free.
    io::detail::resolve_default_streams(job->slices);

    // 2. Count total targets upfront so target array (containing std::atomic<bool>) is
    //    allocated once with stable addresses.
    std::size_t total_targets     = 0;
    std::size_t total_host_chunks = 0;
    for (auto const& s : job->slices) {
      if (s.is_fragmented()) {
        auto const n = s.h_buffer.fragments().size();
        total_targets += n;
        total_host_chunks += n;
      } else {
        ++total_targets;
      }
    }
    job->targets      = std::make_unique<batch_job::target[]>(total_targets);
    job->target_count = total_targets;
    if (total_host_chunks != 0) { job->host_chunks.reserve(total_host_chunks); }

    std::vector<batch_job::pending_slice_desc> pending_descs;
    pending_descs.reserve(job->slices.size());
    std::size_t next_target = 0;

    auto make_key = [](prepared_io_slice const& s, bool force_device) noexcept {
      sub_batch_key k{};
      k.priority = to_kvikio_priority(s.priority);
      if (force_device) {
        k.has_device = true;
        k.device_id  = s.d_buffer.device_id;
        k.stream     = reinterpret_cast<CUstream>(s.d_buffer.stream.get());
      }
      return k;
    };

    // 3. Build ReadSlice descriptors for all 4 prepared_io_slice shapes (R04/R05).
    for (std::size_t si = 0; si < job->slices.size(); ++si) {
      auto const& s = job->slices[si];
      range const L = s.rng;

      if (!s.is_fragmented()) {
        std::size_t const tid = next_target++;
        auto& t               = job->targets[tid];
        t.slice_index         = si;
        t.chunk               = nullptr;
        t.submitted           = true;

        kx::ReadSlice rs{};
        rs.range = kx::ByteRange{L.offset, L.size};
        rs.id    = static_cast<std::uint64_t>(tid);
        if (s.is_contiguous()) {
          auto* hptr = std::get<std::uint8_t*>(s.h_buffer.buffer);
          if (hptr == nullptr) {
            throw std::invalid_argument(std::string(caller_tag) +
                                        ": host read destination is null");
          }
          rs.host_buffer = hptr;
        }
        if (s.has_device_request()) { rs.device_buffer = s.d_buffer.data; }
        pending_descs.push_back(batch_job::pending_slice_desc{
          .key                = make_key(s, s.has_device_request()),
          .slice              = rs,
          .host_chunks_offset = 0,
          .host_chunks_count  = 0,
        });
        continue;
      }

      // Fragmented slice (pure HOST or dual-target HOST + DEVICE).
      if (staging_block_size == 0) {
        throw std::invalid_argument(
          std::string(caller_tag) +
          ": fragmented cache slice requires non-zero staging_block_size");
      }
      auto const frags = s.h_buffer.fragments();
      if (frags.empty()) {
        throw std::invalid_argument(std::string(caller_tag) + ": fragmented slice has no chunks");
      }

      struct chunk_piece {
        kx::HostChunk hc;
        std::size_t target_id;
      };
      std::vector<chunk_piece> pieces;
      pieces.reserve(frags.size());

      std::size_t prev_end = 0;
      for (auto* chunk : frags) {
        std::size_t const tid = next_target++;
        auto& t               = job->targets[tid];
        t.slice_index         = si;
        t.chunk               = chunk;
        t.submitted           = false;

        if (chunk == nullptr || chunk->data == nullptr) {
          throw std::invalid_argument(std::string(caller_tag) +
                                      ": fragmented slice has null chunk/data");
        }
        if (chunk->offset > std::numeric_limits<std::size_t>::max() - staging_block_size) {
          throw std::overflow_error(std::string(caller_tag) +
                                    ": chunk offset + staging_block_size overflow");
        }
        auto const fill             = chunk->state.load().fill();
        auto const [raw_lo, raw_hi] = cache::fill_span(fill, chunk->offset, staging_block_size);
        std::size_t const lo        = raw_lo;
        std::size_t const hi        = std::min(raw_hi, file_size);
        if (lo >= file_size || hi <= lo) {
          // Chunk lies wholly past EOF or has empty fill: keep submitted=false so
          // finalize() always reports failure rather than publishing as READY.
          continue;
        }
        if (!pieces.empty() && lo < prev_end) {
          throw std::invalid_argument(std::string(caller_tag) +
                                      ": fragmented chunks must be sorted and non-overlapping");
        }
        prev_end = hi;

        std::size_t const chunk_end_offset = chunk->offset + staging_block_size;
        std::size_t const tail_cap =
          (hi == file_size && chunk_end_offset > lo) ? (chunk_end_offset - lo) : 0;

        t.submitted = true;
        kx::HostChunk hc{};
        hc.range    = kx::ByteRange{lo, hi - lo};
        hc.data     = chunk->data + (lo - chunk->offset);
        hc.id       = static_cast<std::uint64_t>(tid);
        hc.capacity = tail_cap;
        pieces.push_back(chunk_piece{hc, tid});
      }

      // R04: pure-HOST fragmented slices must cover the entire logical range L
      // without gaps (dual-target slices fill any gaps via emit_device_gap).
      if (!s.has_device_request()) {
        if (pieces.empty() || pieces.front().hc.range.offset > L.offset ||
            pieces.back().hc.range.end() < L.end()) {
          throw std::invalid_argument(std::string(caller_tag) +
                                      ": pure-HOST fragmented slice does not cover requested "
                                      "range");
        }
        for (std::size_t p = 1; p < pieces.size(); ++p) {
          std::size_t const gap_lo = pieces[p - 1].hc.range.end();
          std::size_t const gap_hi = pieces[p].hc.range.offset;
          if (gap_lo < gap_hi && gap_lo < L.end() && gap_hi > L.offset) {
            throw std::invalid_argument(
              std::string(caller_tag) +
              ": pure-HOST fragmented slice has uncovered gap in requested range");
          }
        }
      }

      auto emit_device_gap = [&](std::size_t gap_lo, std::size_t gap_hi) {
        if (!s.has_device_request() || gap_lo >= gap_hi) { return; }
        std::size_t const ov_lo = std::max(gap_lo, L.offset);
        std::size_t const ov_hi = std::min(gap_hi, L.end());
        if (ov_lo >= ov_hi) { return; }
        kx::ReadSlice gap_rs{};
        gap_rs.range         = kx::ByteRange{ov_lo, ov_hi - ov_lo};
        gap_rs.device_buffer = s.d_buffer.data + (ov_lo - L.offset);
        gap_rs.id            = std::numeric_limits<std::uint64_t>::max();
        pending_descs.push_back(batch_job::pending_slice_desc{
          .key                = make_key(s, /*force_device=*/true),
          .slice              = gap_rs,
          .host_chunks_offset = 0,
          .host_chunks_count  = 0,
        });
      };

      if (pieces.empty()) {
        emit_device_gap(L.offset, L.end());
        continue;
      }

      if (L.offset < pieces.front().hc.range.offset) {
        emit_device_gap(L.offset, pieces.front().hc.range.offset);
      }

      bool slice_strict_subrange = false;
      std::size_t run_begin      = 0;
      while (run_begin < pieces.size()) {
        std::size_t run_end = run_begin + 1;
        while (run_end < pieces.size() &&
               pieces[run_end - 1].hc.range.end() == pieces[run_end].hc.range.offset) {
          ++run_end;
        }
        std::size_t const run_lo = pieces[run_begin].hc.range.offset;
        std::size_t const run_hi = pieces[run_end - 1].hc.range.end();
        std::size_t const hc_off = job->host_chunks.size();
        for (std::size_t p = run_begin; p < run_end; ++p) {
          job->host_chunks.push_back(pieces[p].hc);
        }
        std::size_t const hc_cnt = run_end - run_begin;

        kx::ReadSlice rs{};
        rs.range = kx::ByteRange{run_lo, run_hi - run_lo};
        rs.id    = static_cast<std::uint64_t>(pieces[run_begin].target_id);

        bool attach_device = false;
        if (s.has_device_request()) {
          std::size_t const dev_lo = std::max(run_lo, L.offset);
          std::size_t const dev_hi = std::min(run_hi, L.end());
          if (dev_lo < dev_hi) {
            attach_device    = true;
            rs.device_buffer = s.d_buffer.data + (dev_lo - L.offset);
            if (dev_lo != run_lo || dev_hi != run_hi) {
              rs.device_range = kx::ByteRange{dev_lo, dev_hi - dev_lo};
              if (!s.is_prefetch) { slice_strict_subrange = true; }
            }
          }
        }

        pending_descs.push_back(batch_job::pending_slice_desc{
          .key                = make_key(s, attach_device),
          .slice              = rs,
          .host_chunks_offset = hc_off,
          .host_chunks_count  = hc_cnt,
        });

        if (run_end < pieces.size()) { emit_device_gap(run_hi, pieces[run_end].hc.range.offset); }
        run_begin = run_end;
      }
      if (slice_strict_subrange) { ++job->attribution.dual_strict_subrange_slices; }

      if (pieces.back().hc.range.end() < L.end()) {
        emit_device_gap(pieces.back().hc.range.end(), L.end());
      }
    }

    // 4. Freeze `job->host_chunks` (never push again!) and bind `ReadSlice::host_chunks` spans.
    for (auto& desc : pending_descs) {
      if (desc.host_chunks_count != 0) {
        desc.slice.host_chunks = std::span<kx::HostChunk const>{
          job->host_chunks.data() + desc.host_chunks_offset, desc.host_chunks_count};
      }
    }

    // 5. Group descriptors by (has_device, device_id, stream, priority) while preserving order.
    job->ordered_slices.reserve(pending_descs.size());
    bool homogeneous = true;
    for (std::size_t i = 1; i < pending_descs.size(); ++i) {
      if (!(pending_descs[i].key == pending_descs[0].key)) {
        homogeneous = false;
        break;
      }
    }
    if (!pending_descs.empty() && homogeneous) {
      for (auto const& desc : pending_descs) {
        job->ordered_slices.push_back(desc.slice);
      }
      auto& sb         = job->sub_batches.emplace_back();
      sb.key           = pending_descs[0].key;
      sb.slices_offset = 0;
      sb.slices_count  = pending_descs.size();
    } else if (!pending_descs.empty()) {
      std::vector<sub_batch_key> group_keys;
      std::vector<std::vector<std::size_t>> group_indices;
      for (std::size_t i = 0; i < pending_descs.size(); ++i) {
        auto const& k = pending_descs[i].key;
        std::size_t g = 0;
        for (; g < group_keys.size(); ++g) {
          if (group_keys[g] == k) { break; }
        }
        if (g == group_keys.size()) {
          group_keys.push_back(k);
          group_indices.emplace_back();
        }
        group_indices[g].push_back(i);
      }
      for (std::size_t g = 0; g < group_keys.size(); ++g) {
        std::size_t const off = job->ordered_slices.size();
        for (std::size_t const idx : group_indices[g]) {
          job->ordered_slices.push_back(pending_descs[idx].slice);
        }
        auto& sb         = job->sub_batches.emplace_back();
        sb.key           = group_keys[g];
        sb.slices_offset = off;
        sb.slices_count  = group_indices[g].size();
      }
    }

    if (job->sub_batches.empty()) {
      for (std::size_t i = 0; i < job->target_count; ++i) {
        job->complete_target(job->targets[i], false);
      }
      job->promise.set_value(std::size_t{0});
      return future;
    }

    // 6. Connect EVERY sub-batch BEFORE starting ANY sub-batch, so any synchronous
    //    validation throw leaves zero sub-batches in flight.
    kx::ReadyChunkCallback const ready_cb{&batch_job::on_chunk_ready, job.get()};
    for (auto& sb : job->sub_batches) {
      kx::ReadOptions opts{};
      opts.priority = sb.key.priority;
      if (sb.key.has_device) {
        opts.device_id = sb.key.device_id;
        opts.stream    = sb.key.stream;
      }
      std::span<kx::ReadSlice const> const span{job->ordered_slices.data() + sb.slices_offset,
                                                sb.slices_count};
      sb.op.emplace(in_place_from{[&] {
        return stdexec::connect(job->kx_ctx->batch_read(file.handle(), span, opts, ready_cb),
                                sub_batch_receiver{job.get()});
      }});
    }

    // 7. Arm self-ownership & fan-in counter, then start all sub-batches.
    job->pending_batches.store(job->sub_batches.size(), std::memory_order_release);
    job->self = job;

    // Keep job alive even when every sender completes inside start().
    for (auto& sb : job->sub_batches) {
      stdexec::start(sb.op.value());
    }
    return future;
  } catch (...) {
    auto translated = translate_exception(
      std::current_exception(), closed.load(std::memory_order_acquire), caller_tag);
    if (job != nullptr) {
      job->promise.set_exception(translated);
      job->attribution.commit_failure(translated);
    } else {
      io_attribution_commit attr{};
      attr.ledger = owner.attribution_ledger();
      attr.role   = owner.attribution_role();
      attr.commit_failure(translated);
    }
    // The future is acquired before moving a single input slice.
    if (!future.valid()) { return reject_mixed_readv(input_slices, std::move(translated)); }
    fail_unsubmitted_slices(job->slices);
    fail_unsubmitted_slices(input_slices);
    return future;
  }
}

void record_deferred_destroy() noexcept
{
  g_deferred_destroy_count.fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t deferred_destroy_count() noexcept
{
  return g_deferred_destroy_count.load(std::memory_order_acquire);
}

void reset_deferred_destroy_count() noexcept
{
  g_deferred_destroy_count.store(0, std::memory_order_release);
}

}  // namespace cucascade::io::detail::kvikio_adapter
