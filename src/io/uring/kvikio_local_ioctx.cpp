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
#include "kvikio_test_hooks.hpp"

#include <cucascade/error.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/uring/kvikio_local_ioctx.hpp>
#include <cucascade/io/uring/uring_reactor.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <kvikio/experimental/io_context.hpp>

#include <stdexec/execution.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace cucascade::io::uring {

namespace kx      = kvikio::experimental;
namespace adapter = cucascade::io::detail::kvikio_adapter;

namespace {

constexpr std::size_t STAGING_BUDGET_BYTES = std::size_t{64} << 20;
constexpr std::size_t MAX_NUM_SLOTS        = 64;
constexpr char const* k_tag                = "kvikio_local_ioctx";

}  // namespace

struct kvikio_local_ioctx::impl {
  // close() only knows about submitted senders. Cover validation, inline
  // completions and the interval between successive sub-batch starts too.
  adapter::submission_tracker tracker;
  std::shared_ptr<void> allocator_owner;
  std::shared_ptr<void> ctx_owner;

  [[nodiscard]] std::shared_ptr<kx::IoContext> ctx() const noexcept
  {
    return std::static_pointer_cast<kx::IoContext>(ctx_owner);
  }
  [[nodiscard]] kx::IoContext* ctx_raw() const noexcept
  {
    return static_cast<kx::IoContext*>(ctx_owner.get());
  }
};

kvikio_local_ioctx::kvikio_local_ioctx(passkey,
                                       config const& cfg,
                                       std::size_t staging_block_size,
                                       bool has_device_staging,
                                       cucascade::memory::lifetime_domain* domain,
                                       std::unique_ptr<impl> pimpl)
  : _config(cfg),
    _staging_block_size(staging_block_size),
    _has_device_staging(has_device_staging),
    _lifetime_domain(domain),
    _impl(std::move(pimpl))
{
  _destroy_node.self = this;
  _close_node.self   = this;
  // Pin the owning lifetime_domain (and its reaper thread) alive for the entire
  // lifetime of every kvikio_local_ioctx, including 0-GPU host-only contexts (R01/R02).
  if (_lifetime_domain != nullptr) { _lifetime_domain->acquire_borrow(); }
}

kvikio_local_ioctx::~kvikio_local_ioctx()
{
  // Destroy fs_cache first while kx::IoContext is still alive so cache drain
  // completes cleanly before closing the KvikIO transport (R01).
  this->pre_destroy();
  shutdown();
  // Destroy kx::IoContext (joins its worker threads, then drops blocks_owner
  // which returns borrowed staging blocks and decrements staging borrows).
  _impl.reset();
  if (_lifetime_domain != nullptr) { _lifetime_domain->release_borrow(); }
}

void kvikio_local_ioctx::custom_delete(kvikio_local_ioctx* ptr) noexcept
{
  if (ptr == nullptr) { return; }
  if (io::detail::in_defer_destroy_scope() && ptr->_lifetime_domain != nullptr &&
      !ptr->_lifetime_domain->on_reaper_thread()) {
    adapter::record_deferred_destroy();
    ptr->_destroy_node.self    = ptr;
    ptr->_destroy_node.destroy = [](cucascade::memory::deferred_destroy_node* node) noexcept {
      auto* holder = static_cast<destroy_node*>(node);
      delete holder->self;
    };
    ptr->_lifetime_domain->enqueue_deferred_destroy(&ptr->_destroy_node);
    return;
  }
  delete ptr;
}

std::shared_ptr<kvikio_local_ioctx> kvikio_local_ioctx::create(
  std::size_t n_reactors,
  config const& cfg,
  cucascade::memory::fixed_size_host_memory_resource* host_mr,
  cucascade::memory::lifetime_domain* domain)
{
  adapter::forward_kvikio_logs(k_tag);
  auto* dom = domain;
  if (host_mr != nullptr) {
    if (auto* mr_domain = host_mr->get_lifetime_domain(); mr_domain != nullptr) {
      if (dom == nullptr) {
        dom = mr_domain;
      } else if (dom != mr_domain) {
        throw std::invalid_argument(
          "kvikio_local_ioctx: lifetime_domain does not match host_mr's owning "
          "memory_reservation_manager");
      }
    }
  }
  if (dom == nullptr) { dom = &cucascade::memory::lifetime_domain::fallback(); }
  dom->ensure_reaper_started();

  std::size_t const block_size = (host_mr != nullptr) ? host_mr->get_block_size() : 0;
  if (block_size != 0 && (block_size % IO_BLOCK_SIZE != 0)) {
    throw std::invalid_argument(
      "kvikio_local_ioctx: host memory resource block size must be a multiple of 4 KiB");
  }

  kx::IoContextOptions opts{};
  opts.transport                     = kx::TransportPolicy::IO_URING;
  opts.io_uring.num_reactors         = std::max<std::size_t>(1, n_reactors);
  opts.io_uring.slices_per_pass      = std::min(cfg.slices_per_pass, max_slices_per_pass);
  opts.io_uring.low_service_interval = cfg.low_service_interval;
  opts.io_uring.use_direct_io        = cfg.use_odirect;
  opts.io_uring.write_split_bytes    = cfg.write_split_bytes;
  // 0-GPU host-only context: zero budget and no external blocks -> zero CUDA calls (R09).
  opts.host_staging.budget_bytes = 0;

  std::ignore      = kx::IoContext::planned_host_staging_bytes(opts);
  auto pimpl       = std::make_unique<impl>();
  pimpl->ctx_owner = std::make_shared<kx::IoContext>(std::move(opts));

  auto* raw = new kvikio_local_ioctx(
    passkey{}, cfg, block_size, /*has_device_staging=*/false, dom, std::move(pimpl));
  return std::shared_ptr<kvikio_local_ioctx>(raw, &kvikio_local_ioctx::custom_delete);
}

std::shared_ptr<kvikio_local_ioctx> kvikio_local_ioctx::create(
  std::vector<device_group> const& groups,
  std::size_t readers_per_group,
  config const& cfg,
  cucascade::memory::lifetime_domain* domain)
{
  if (groups.empty()) {
    throw std::invalid_argument("kvikio_local_ioctx: device groups must be non-empty");
  }
  if (readers_per_group == 0) {
    throw std::invalid_argument("kvikio_local_ioctx: readers_per_group must be non-zero");
  }

  adapter::forward_kvikio_logs(k_tag);

  cucascade::memory::lifetime_domain* dom = domain;
  std::size_t block_size                  = 0;
  for (std::size_t i = 0; i < groups.size(); ++i) {
    auto const& group = groups[i];
    if (group.device < 0) {
      throw std::invalid_argument("kvikio_local_ioctx: negative CUDA device id");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (groups[j].device == group.device) {
        throw std::invalid_argument("kvikio_local_ioctx: duplicate CUDA device id in groups");
      }
    }
    if (group.staging_mr == nullptr) {
      throw std::invalid_argument("kvikio_local_ioctx: device group has null staging_mr");
    }
    auto* mr_domain = group.staging_mr->get_lifetime_domain();
    if (mr_domain == nullptr) {
      // An inferred domain from another group cannot vouch for a standalone MR.
      if (domain == nullptr) {
        throw std::invalid_argument(
          "kvikio_local_ioctx: standalone staging_mr requires an explicit lifetime_domain");
      }
    } else if (dom == nullptr) {
      dom = mr_domain;
    } else if (dom != mr_domain) {
      throw std::invalid_argument(
        "kvikio_local_ioctx: lifetime_domain does not match staging_mr's owning "
        "memory_reservation_manager");
    }
    std::size_t const bs = group.staging_mr->get_block_size();
    if (bs == 0 || (bs % IO_BLOCK_SIZE != 0)) {
      throw std::invalid_argument(
        "kvikio_local_ioctx: staging block size must be a non-zero multiple of 4 KiB");
    }
    if (block_size == 0) {
      block_size = bs;
    } else if (bs != block_size) {
      throw std::invalid_argument("kvikio_local_ioctx: device groups differ in staging block size");
    }
  }
  if (dom == &cucascade::memory::lifetime_domain::fallback()) {
    throw std::invalid_argument(
      "kvikio_local_ioctx: GPU staging cannot bind to lifetime_domain::fallback()");
  }
  dom->ensure_reaper_started();

  std::size_t const slots_per_reader =
    std::clamp<std::size_t>(STAGING_BUDGET_BYTES / block_size, std::size_t{1}, MAX_NUM_SLOTS);
  if (readers_per_group > std::numeric_limits<std::size_t>::max() / slots_per_reader) {
    throw std::overflow_error("kvikio_local_ioctx: blocks_per_group overflow");
  }
  std::size_t const blocks_per_group = readers_per_group * slots_per_reader;
  if (blocks_per_group > std::numeric_limits<std::size_t>::max() / block_size) {
    throw std::overflow_error("kvikio_local_ioctx: bytes_per_group overflow");
  }
  if (readers_per_group > std::numeric_limits<std::size_t>::max() / groups.size()) {
    throw std::overflow_error("kvikio_local_ioctx: num_reactors overflow");
  }

  std::vector<adapter::dynamic_staging_domain_binding> bindings;
  bindings.reserve(groups.size());

  kx::IoContextOptions opts{};
  opts.transport                     = kx::TransportPolicy::IO_URING;
  opts.io_uring.num_reactors         = readers_per_group * groups.size();
  opts.io_uring.slices_per_pass      = std::min(cfg.slices_per_pass, max_slices_per_pass);
  opts.io_uring.low_service_interval = cfg.low_service_interval;
  opts.io_uring.use_direct_io        = cfg.use_odirect;
  opts.io_uring.write_split_bytes    = cfg.write_split_bytes;
  opts.reactor_groups.reserve(groups.size());

  for (auto const& group : groups) {
    bindings.push_back(adapter::dynamic_staging_domain_binding{
      .transport                  = kx::HostStagingTransportKind::LOCAL,
      .device_id                  = group.device,
      .mr                         = group.staging_mr,
      .block_bytes                = block_size,
      .initial_blocks_per_reactor = slots_per_reader,
    });

    kx::ReactorGroup rg{};
    rg.device_id          = group.device;
    rg.cpus               = adapter::intersect_with_process_affinity(group.cpus, k_tag);
    rg.num_read_reactors  = readers_per_group;
    rg.num_write_reactors = 0;
    opts.reactor_groups.push_back(std::move(rg));
  }

  auto allocator = std::make_shared<adapter::dynamic_host_staging_allocator>(std::move(bindings));
  opts.host_staging_allocator = allocator;

  std::ignore = kx::IoContext::planned_host_staging_bytes(opts);

  struct scoped_domain_borrow {
    cucascade::memory::lifetime_domain* domain;
    explicit scoped_domain_borrow(cucascade::memory::lifetime_domain* d) noexcept : domain(d)
    {
      if (domain != nullptr) { domain->acquire_borrow(); }
    }
    ~scoped_domain_borrow() noexcept
    {
      if (domain != nullptr) { domain->release_borrow(); }
    }
  } const init_borrow{dom};

  auto pimpl             = std::make_unique<impl>();
  pimpl->allocator_owner = std::move(allocator);
  try {
    pimpl->ctx_owner = std::make_shared<kx::IoContext>(std::move(opts));
  } catch (kx::CudaError const& e) {
    auto const status = adapter::cu_result_to_cuda_error(e.code());
    throw cuda_status_error(status,
                            "kvikio_local_ioctx: failed to initialize KvikIO context (CUresult=" +
                              std::to_string(static_cast<int>(e.code())) + "): " + e.what());
  }

  auto* raw = new kvikio_local_ioctx(
    passkey{}, cfg, block_size, /*has_device_staging=*/true, dom, std::move(pimpl));
  return std::shared_ptr<kvikio_local_ioctx>(raw, &kvikio_local_ioctx::custom_delete);
}

void kvikio_local_ioctx::start()
{
  std::unique_lock<std::shared_mutex> lock(_lifecycle_mtx);
  if (_state == lifecycle_state::closed) {
    throw std::logic_error("kvikio_local_ioctx: cannot start() after shutdown()");
  }
  if (_state == lifecycle_state::running) { return; }
  if (_impl == nullptr || _impl->ctx_raw() == nullptr) {
    throw std::logic_error("kvikio_local_ioctx: KvikIO context is null");
  }
  // Dynamic staging may legitimately reclaim all blocks to 0 between create() and start().
  std::ignore = _impl->ctx_raw()->host_staging_bytes();
  _state      = lifecycle_state::running;
}

void kvikio_local_ioctx::shutdown() noexcept
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::unique_lock<std::shared_mutex> lock(_lifecycle_mtx);
    _state = lifecycle_state::closed;
    _closed.store(true, std::memory_order_release);
    if (_impl != nullptr) { ctx = _impl->ctx(); }
  }
  // Even a reentrant close must reject late starts of already created pure cache hits.
  if (auto c = cache_weak().lock()) { c->close_inflight_io(); }
  if (ctx == nullptr) { return; }
  if (io::detail::in_defer_destroy_scope()) {
    // Re-entrant shutdown from inside a reactor worker or inline callback:
    // hand off close() with zero heap allocations to the lifetime_domain reaper
    // thread while keeping `this` alive via `_close_node.keepalive` so neither
    // `kvikio_local_ioctx` nor `kx::IoContext` is ever destroyed on a worker.
    if (!_close_enqueued.exchange(true, std::memory_order_acq_rel)) {
      if (auto keepalive = weak_from_this().lock();
          keepalive != nullptr && _lifetime_domain != nullptr) {
        _close_node.self      = this;
        _close_node.keepalive = std::move(keepalive);
        _close_node.destroy   = [](cucascade::memory::deferred_destroy_node* node) noexcept {
          auto* holder = static_cast<close_node*>(node);
          auto pin     = std::move(holder->keepalive);
          holder->self->shutdown();
        };
        _lifetime_domain->enqueue_deferred_destroy(&_close_node);
      }
    }
    return;
  }
  // Pure cache hits never enter the transport. An asynchronous reentrant
  // close does not own the cache lifecycle: only the explicit closer (or
  // pre_destroy) drains it. The cache object remains valid until shutdown_cache.
  if (!_lifetime_domain->on_reaper_thread()) {
    if (auto c = cache_weak().lock()) { c->drain_inflight_io(); }
  }
  _impl->tracker.wait_idle();
  // Non-worker caller (including the reaper): always wait on KvikIO's idempotent
  // close() so shutdown() remains a strict drain barrier even after a prior
  // re-entrant shutdown() from a callback thread.
  try {
    std::ignore = stdexec::sync_wait(ctx->close());
  } catch (std::exception const& e) {
    CUCASCADE_LOG_WARN("kvikio_local_ioctx: shutdown close failed: {}", e.what());
  } catch (...) {
    CUCASCADE_LOG_WARN("kvikio_local_ioctx: shutdown close failed: unknown error");
  }
}

bool kvikio_local_ioctx::supports(std::string_view path) const noexcept
{
  return uring_reactor::supports(path);
}

std::size_t kvikio_local_ioctx::host_staging_bytes() const noexcept
{
  std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
  return (_impl != nullptr && _impl->ctx_raw() != nullptr) ? _impl->ctx_raw()->host_staging_bytes()
                                                           : 0;
}

host_staging_stats kvikio_local_ioctx::staging_stats() const noexcept
{
  std::shared_ptr<void> alloc_owner;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_impl != nullptr) { alloc_owner = _impl->allocator_owner; }
  }
  auto const* alloc =
    static_cast<adapter::dynamic_host_staging_allocator const*>(alloc_owner.get());
  return alloc != nullptr ? adapter::to_cucascade_staging_stats(alloc->staging_stats())
                          : host_staging_stats{};
}

bool kvikio_local_ioctx::reclaim_idle_staging() noexcept
{
  if (!_has_device_staging) { return false; }
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state == lifecycle_state::closed || _impl == nullptr) { return false; }
    ctx = _impl->ctx();
  }
  if (ctx == nullptr) { return false; }
  ctx->reclaim_idle_staging();
  return true;
}

void kvikio_local_ioctx::set_staging_pressure_threshold(double fraction) noexcept
{
  std::shared_ptr<void> alloc_owner;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_impl != nullptr) { alloc_owner = _impl->allocator_owner; }
  }
  if (auto* alloc = static_cast<adapter::dynamic_host_staging_allocator*>(alloc_owner.get())) {
    alloc->set_pressure_threshold_fraction(fraction);
  }
}

std::vector<byte_range> kvikio_local_ioctx::align_and_coalesce(
  std::span<byte_range const> ranges, std::optional<std::size_t> alignment) const noexcept
{
  return uring_reactor::align_and_coalesce(ranges, alignment);
}

std::shared_ptr<io_object> kvikio_local_ioctx::create_io_object(std::string path)
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state == lifecycle_state::closed || _impl == nullptr || _impl->ctx_raw() == nullptr) {
      throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                              "kvikio_local_ioctx: context is shut down");
    }
    ctx = _impl->ctx();
  }
  try {
    auto handle = ctx->open(path);
    return std::make_shared<adapter::kvikio_io_object>(
      std::move(path), std::move(handle), this, /*is_remote=*/false);
  } catch (...) {
    std::rethrow_exception(adapter::translate_exception(
      std::current_exception(), _closed.load(std::memory_order_acquire), k_tag));
  }
}

void kvikio_local_ioctx::validate_read_admission(io_object const& obj) const
{
  std::ignore = adapter::as_kvikio_object(obj, this, k_tag);
  if (_closed.load(std::memory_order_acquire)) {
    throw io::detail::closed_read{"kvikio_local_ioctx: context is shut down"};
  }
}

std::size_t kvikio_local_ioctx::host_read_io(io_object const& obj,
                                             std::size_t offset,
                                             std::size_t size,
                                             std::uint8_t* dst)
{
  try {
    std::ignore = adapter::as_kvikio_object(obj, this, k_tag);
  } catch (...) {
    io_attribution_commit{attribution_ledger(), attribution_role()}.commit_failure(
      std::current_exception());
    throw;
  }
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state == lifecycle_state::closed || _impl == nullptr || _impl->ctx_raw() == nullptr) {
      auto err = adapter::make_canceled_ptr("kvikio_local_ioctx: context is shut down");
      io_attribution_commit{attribution_ledger(), attribution_role()}.commit_failure_category(true);
      std::rethrow_exception(err);
    }
    ctx = _impl->ctx();
  }
  return adapter::run_host_read(*this, ctx, _closed, obj, offset, size, dst, k_tag);
}

bytes_sender kvikio_local_ioctx::mixed_readv_async_io(
  io_object const& obj, std::vector<prepared_io_slice>&& input_slices) noexcept
{
  io::detail::defer_destroy_scope const guard;
  auto keepalive = shared_from_this();

  try {
    std::ignore = adapter::as_kvikio_object(obj, this, k_tag);
  } catch (...) {
    auto err = std::current_exception();
    io_attribution_commit{attribution_ledger(), attribution_role()}.commit_failure(err);
    return adapter::reject_mixed_readv(input_slices, std::move(err));
  }

  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state == lifecycle_state::closed || _impl == nullptr || _impl->ctx_raw() == nullptr) {
      auto err = adapter::make_canceled_ptr("kvikio_local_ioctx: context is shut down");
      io_attribution_commit{attribution_ledger(), attribution_role()}.commit_failure_category(
        /*canceled=*/true);
      lock.unlock();  // A rejection callback may re-enter shutdown().
      return adapter::reject_mixed_readv(input_slices, std::move(err), /*is_canceled=*/true);
    }
  }

  adapter::lifecycle_gate gate{};
  gate.provider = this;
  gate.acquire  = [](void* provider,
                    adapter::submission_tracker::scope& out_scope,
                    bool& out_closed,
                    bool& /*out_not_started*/) noexcept -> std::shared_ptr<kx::IoContext> {
    auto* self = static_cast<kvikio_local_ioctx*>(provider);
    std::shared_lock<std::shared_mutex> lock(self->_lifecycle_mtx);
    if (self->_state == lifecycle_state::closed || self->_impl == nullptr ||
        self->_impl->ctx_raw() == nullptr) {
      out_closed = true;
      return nullptr;
    }
    self->_impl->tracker.submitting.fetch_add(1, std::memory_order_relaxed);
    out_scope = adapter::submission_tracker::scope{&self->_impl->tracker};
    return self->_impl->ctx();
  };

  return adapter::make_mixed_readv_sender(*this,
                                          gate,
                                          _closed,
                                          _staging_block_size,
                                          _has_device_staging,
                                          obj,
                                          std::move(input_slices),
                                          k_tag);
}

namespace test_hooks {

std::exception_ptr illegal_address_exception()
{
  return std::make_exception_ptr(kx::CudaError(CUDA_ERROR_ILLEGAL_ADDRESS));
}

std::exception_ptr translate_exception(std::exception_ptr error) noexcept
{
  return adapter::translate_exception(std::move(error), false, k_tag);
}

std::uint64_t kvikio_deferred_destroy_count() noexcept { return adapter::deferred_destroy_count(); }

std::uint64_t kvikio_staging_alloc_calls() noexcept { return adapter::staging_alloc_call_count(); }

std::uint64_t kvikio_staging_return_calls() noexcept
{
  return adapter::staging_return_call_count();
}

void set_kvikio_staging_idle_timeout_ms(std::int64_t ms) noexcept
{
  adapter::set_staging_idle_timeout_override_ms(ms);
}

std::int64_t kvikio_staging_idle_timeout_ms() noexcept
{
  return adapter::staging_idle_timeout_override_ms();
}

void reset_kvikio_counters() noexcept
{
  adapter::reset_deferred_destroy_count();
  adapter::reset_staging_counters();
}

}  // namespace test_hooks

}  // namespace cucascade::io::uring
