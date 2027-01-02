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

#pragma once

#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/cache/types.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/io_request.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/log/logging.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace cucascade::io {

namespace detail {

[[nodiscard]] inline int current_cuda_device()
{
  int id          = -1;
  cudaError_t err = cudaGetDevice(&id);
  if (err != cudaSuccess) {
    cudaGetLastError();
    std::rethrow_exception(make_cuda_status_error_ptr(err, [err] {
      return std::string("templated_ioctx: cudaGetDevice failed: ") + cudaGetErrorString(err);
    }));
  }
  return id;
}

/**
 * @brief Resolve default streams on the submitting thread before any slice
 *        reaches a reactor. Device ids must be resolved.
 *
 * Pin null handles to @c cudaStreamLegacy, independent of how any translation
 * unit was compiled. A PTDS caller's null stream is covered too: per-thread
 * default streams are blocking streams, so legacy work orders after them.
 * This over-orders behind the device's other blocking streams; PTDS callers
 * should pass @c cudaStreamPerThread or an explicit stream for tight ordering.
 * In a non-PTDS build this costs nothing and preserves null-stream semantics.
 *
 * Replace @c cudaStreamPerThread with a stand-in ordered after the submitting
 * thread's per-thread default stream (one per device): that handle names the
 * per-thread stream of whichever thread uses it, so a reactor worker given it
 * would order the transfer after its own (empty) stream instead of the
 * caller's.  The stand-in is a lease on a stream of a per-device pool, back in
 * the pool when the last slice holding it goes; nothing is created per call.
 */
void resolve_default_streams(std::vector<prepared_io_slice>& slices);

}  // namespace detail

/**
 * @brief Contract implemented by worker-driven reactors.
 *
 * Logical prepared slices are the only asynchronous input. A reactor owns all
 * backend chunking, alignment, staging allocation, and physical-operation
 * lifecycle after enqueue.
 */
template <class R>
concept io_reactor_c = requires(R reactor,
                                typename R::io_object_type object,
                                std::unique_ptr<grouped_io_request> request,
                                std::size_t offset,
                                std::size_t size,
                                std::uint8_t* destination,
                                std::string path,
                                std::string_view path_view) {
  typename R::io_object_type;
  typename R::reactor_config_type;

  { reactor.get_config() } -> std::same_as<typename R::reactor_config_type const&>;
  { reactor.enqueue(std::move(request)) } noexcept;
  { reactor.queued_bytes() } noexcept -> std::convertible_to<std::size_t>;
  { reactor.staging_block_size() } noexcept -> std::convertible_to<std::size_t>;
  { reactor.host_read(object, offset, size, destination) } -> std::same_as<std::size_t>;
  { reactor.start() };
  { reactor.shutdown() };
  { reactor.interrupt() };
  {
    R::create_io_object(std::move(path))
  } -> std::same_as<std::unique_ptr<typename R::io_object_type>>;
  { R::supports(path_view) } -> std::same_as<bool>;
  {
    R::align_and_coalesce(std::span<byte_range const>{}, std::optional<std::size_t>{})
  } -> std::same_as<std::vector<byte_range>>;
};

/**
 * @brief Optional write contract of a reactor.  A reactor that does not model
 *        it serves reads only, and
 *        @c templated_ioctx reports @c not_implemented_error (a
 *        @c std::system_error with @c std::errc::not_supported) for writes.
 *
 * Synchronous members (caller thread, may block, throw on error):
 *  - @c create_io_object_for_write(path, options): open @p path read+write per
 *    @c options.mode / @c permissions (best-effort @c size_hint), returning an
 *    object whose @c writable() is true and whose size is the size at open.
 *  - @c host_write(object, offset, size, src): write every byte (retrying
 *    EINTR and short writes) or throw; @c note_written(offset + size) on
 *    success; returns @p size.
 *  - @c flush(object): make every write completed before the call durable
 *    (@c fdatasync); throw on error.
 *
 * Asynchronous work arrives through the same @c enqueue as reads.  A request is
 * homogeneous: all slices @c io_op_kind::read (unchanged), all
 * @c io_op_kind::write, or exactly one @c io_op_kind::flush slice.
 *  - Write slice: @c rng.size > 0, never clamped (may lie past @c size());
 *    exactly one source, a contiguous host buffer (only read) XOR a device
 *    buffer with a resolved @c device_id; @c on_complete is null; slices of a
 *    request never overlap.  The source stays valid until the request's
 *    coordinator resolves.
 *  - Flush slice: empty range, no buffers, a coordinator of 0 bytes.
 *
 * Obligations: one credit per slice; @c add_tasks(N - 1) before publishing N
 * physical ops for a slice; every op settles exactly one credit through
 * @c io_op_request::finish_success / @c finish_error with @c kind = write and
 * @c io_rng = the exact file range written (finish_success then raises the
 * object's size); short writes are resubmitted, a 0-byte completion is EIO.
 * A device source is read in stream order after the work queued on
 * @c d_buffer.stream before the call (enqueue the D2H copy on that stream,
 * wait for an event recorded on it, or synchronize it first), with every
 * argument block / staging buffer kept alive until the stream passed it.
 * Ops of a request whose coordinator stopped (@c should_continue() false) are
 * cancelled with @c operation_canceled, and a request never resolves while one
 * of its ops can still touch the source or the file.  A flush slice is an
 * @c fdatasync of the object.  Shutdown and fatal errors are handled as for
 * reads.  A reactor may declare @c static constexpr bool supports_device_write
 * = false to accept host sources only.
 */
template <class R>
concept io_write_reactor_c = io_reactor_c<R> && requires(R reactor,
                                                         typename R::io_object_type const& object,
                                                         std::size_t offset,
                                                         std::size_t size,
                                                         std::uint8_t const* source,
                                                         std::string path,
                                                         write_open_options options) {
  {
    R::create_io_object_for_write(std::move(path), options)
  } -> std::same_as<std::unique_ptr<typename R::io_object_type>>;
  { reactor.host_write(object, offset, size, source) } -> std::same_as<std::size_t>;
  { R::flush(object) } -> std::same_as<void>;
};

template <class R>
concept reactor_declares_bulk_io_preference = requires {
  { R::prefers_bulk_io } -> std::convertible_to<bool>;
};

template <class R>
concept reactor_declares_device_write_support = requires {
  { R::supports_device_write } -> std::convertible_to<bool>;
};

/// A reactor whose @c on_worker_thread() tells whether the calling thread is its worker.  A
/// reactor with a worker thread should model it, so that @c templated_ioctx can be destroyed on
/// that thread (see @c ~templated_ioctx).
template <class R>
concept reactor_reports_worker_thread = requires(R const& reactor) {
  { reactor.on_worker_thread() } noexcept -> std::same_as<bool>;
};

/// Write capabilities of a reactor.  Kept apart from @ref reactor_traits so a
/// reactor's existing full specialization of that template stays complete.
template <class R>
struct reactor_write_traits {
  static constexpr bool supports_write        = io_write_reactor_c<R>;
  static constexpr bool supports_device_write = [] {
    if constexpr (!io_write_reactor_c<R>) {
      return false;
    } else if constexpr (reactor_declares_device_write_support<R>) {
      return static_cast<bool>(R::supports_device_write);
    } else {
      return true;
    }
  }();
};

template <class R>
struct reactor_traits {
  // Every reactor satisfying the new contract accepts mixed prepared slices.
  static constexpr bool supports_device_read         = true;
  static constexpr bool supports_host_to_device_read = true;
  static constexpr bool supports_vector_host_read    = true;
  static constexpr bool supports_device_range_read   = true;
  static constexpr bool prefers_bulk_io              = [] {
    if constexpr (reactor_declares_bulk_io_preference<R>) {
      return static_cast<bool>(R::prefers_bulk_io);
    } else {
      return false;
    }
  }();
};

template <io_reactor_c Reactor>
class templated_ioctx : public ioctx {
 public:
  using reactor_type           = Reactor;
  using io_object_type         = typename Reactor::io_object_type;
  using reactor_config_type    = typename Reactor::reactor_config_type;
  using reactor_traits_t       = reactor_traits<Reactor>;
  using reactor_write_traits_t = reactor_write_traits<Reactor>;

  enum class io_op_type {
    host,
    host_async,
    device_async,
    host_vector_async,
    host_write,
    write_vector_async,
    flush_async
  };

  explicit templated_ioctx(std::vector<std::unique_ptr<Reactor>> reactors)
    : _reactors(std::move(reactors))
  {
    if (!_reactors.empty()) _config = _reactors.front()->get_config();
  }

  template <class Factory>
    requires std::invocable<Factory&> &&
             std::convertible_to<std::invoke_result_t<Factory&>, std::unique_ptr<Reactor>>
  templated_ioctx(std::size_t n_reactors, Factory factory)
  {
    _reactors.reserve(n_reactors);
    for (std::size_t i = 0; i < n_reactors; ++i) {
      _reactors.emplace_back(factory());
    }
    if (!_reactors.empty()) _config = _reactors.front()->get_config();
  }

  /**
   * @brief Shut the reactors down and destroy them.
   *
   * A continuation running inline on one of the reactors' workers may drop the last reference
   * to the context.  That worker cannot join itself and, once the continuation returns, keeps
   * running in its reactor, so the reactors (when they model @ref reactor_reports_worker_thread)
   * are then handed to a detached thread that joins their workers and destroys them: they
   * briefly outlive the context, and whatever they borrow (e.g. a host memory resource of their
   * reactor context) must outlive them.
   */
  ~templated_ioctx() override
  {
    this->pre_destroy();
    if (destroyed_on_own_worker()) {
      std::thread([reactors = std::move(_reactors)]() mutable {
        shutdown_reactors(reactors);
      }).detach();
      return;
    }
    shutdown();
  }

  void start() override
  {
    if (_started) return;
    for (auto& reactor : _reactors) {
      reactor->start();
    }
    _started = true;
  }

  void shutdown() noexcept override
  {
    shutdown_reactors(_reactors);
    _started = false;  // so that start() starts the reactors again
  }

  [[nodiscard]] bool supports(std::string_view path) const noexcept final
  {
    return Reactor::supports(path);
  }

  [[nodiscard]] bool supports_device_read() const noexcept final
  {
    return reactor_traits_t::supports_device_read;
  }

  [[nodiscard]] bool supports_host_to_device_read() const noexcept final
  {
    return reactor_traits_t::supports_host_to_device_read;
  }

  [[nodiscard]] bool supports_vector_host_read() const noexcept final
  {
    return reactor_traits_t::supports_vector_host_read;
  }

  [[nodiscard]] bool supports_device_range_read() const noexcept final
  {
    return reactor_traits_t::supports_device_range_read;
  }

  [[nodiscard]] bool prefers_bulk_io() const noexcept final
  {
    return reactor_traits_t::prefers_bulk_io;
  }

  [[nodiscard]] std::size_t min_alignment_requirement() const noexcept final
  {
    return _config.min_alignment_requirement();
  }

  [[nodiscard]] std::size_t merge_gap_size() const noexcept final
  {
    return _config.merge_gap_size();
  }

  [[nodiscard]] std::size_t n_max_concurrent_scans() const noexcept final
  {
    return _config.n_max_concurrent_scans;
  }

  /// Every reactor in the pool shares one reactor_context, so the first one's
  /// staging block size is the pool's.
  [[nodiscard]] std::size_t staging_block_size() const noexcept final
  {
    return _reactors.empty() ? 0 : _reactors.front()->staging_block_size();
  }

  [[nodiscard]] std::vector<byte_range> align_and_coalesce(
    std::span<byte_range const> ranges,
    std::optional<std::size_t> alignment = std::nullopt) const noexcept override
  {
    return Reactor::align_and_coalesce(ranges, alignment);
  }

  /**
   * @brief Select the least-backlogged reactors a request is split across.
   *
   * At most @ref dispatch_fanout reactors: the reactor config's @c fan_out when it has one
   * (REST), else 2.  Rotation breaks load ties and keeps synchronous reads from sticking to
   * reactor zero.  queued_bytes is advisory; slot limits remain authoritative.  Demand reads
   * are kept ahead of readahead by each reactor's priority tiers (see @ref io_priority), not by
   * reserving reactors.
   */
  virtual std::vector<Reactor*> next_reactor([[maybe_unused]] io_object_type const& object,
                                             [[maybe_unused]] std::size_t n_slices,
                                             [[maybe_unused]] io_op_type type,
                                             [[maybe_unused]] int device_id = -1)
  {
    auto const count = _reactors.size();
    if (count == 0) return {};

    auto const start = _next.fetch_add(1, std::memory_order_relaxed) % count;
    std::vector<std::pair<std::size_t, std::size_t>> ranked;
    ranked.reserve(count);
    for (std::size_t distance = 0; distance < count; ++distance) {
      ranked.emplace_back(_reactors[(start + distance) % count]->queued_bytes(), distance);
    }

    auto const selected = std::min(count, dispatch_fanout());
    std::partial_sort(
      ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(selected), ranked.end());

    std::vector<Reactor*> result;
    result.reserve(selected);
    for (std::size_t i = 0; i < selected; ++i) {
      result.push_back(_reactors[(start + ranked[i].second) % count].get());
    }
    return result;
  }

  /// Reactors one read is split across: the config's @c fan_out when it has one, else 2.
  [[nodiscard]] std::size_t dispatch_fanout() const noexcept
  {
    if constexpr (requires { _config.fan_out; }) {
      return std::max<std::size_t>(1, static_cast<std::size_t>(_config.fan_out));
    } else {
      return 2;
    }
  }

  /// Most slices one queue entry of a host-only range read may hold when the
  /// backend does not prefer bulk I/O (see mixed_readv_async_io); 0 = one entry
  /// per selected reactor.  Read from the reactor config's @c range_batch_slices
  /// when it has one (uring); other backends never split.
  [[nodiscard]] std::size_t range_batch_slices() const noexcept
  {
    if constexpr (requires { _config.range_batch_slices; }) {
      return static_cast<std::size_t>(_config.range_batch_slices);
    } else {
      return 0;
    }
  }

  std::size_t host_read_io(io_object const& object,
                           std::size_t offset,
                           std::size_t size,
                           std::uint8_t* destination) override
  {
    auto const& typed = as_typed(object);
    size = std::min(size, typed.size() > offset ? typed.size() - offset : std::size_t{0});
    if (size == 0) return 0;

    auto reactors = next_reactor(typed, 1, io_op_type::host);
    if (reactors.empty()) throw std::runtime_error("host_read_io: no available reactors");
    return reactors.front()->host_read(typed, offset, size, destination);
  }

  [[nodiscard]] bytes_sender mixed_readv_async_io(
    io_object const& object, std::vector<prepared_io_slice>&& input_slices) noexcept override
  {
    if (input_slices.empty()) return detail::make_value_sender<std::size_t>(0);

    bool has_device_slice = false;
    try {
      static_cast<void>(as_typed(object));
      auto owner = object.shared_from_this();
      for (auto const& slice : input_slices) {
        if (slice.has_device_request()) {
          has_device_slice = true;
          break;
        }
      }
      auto ctx_shared        = weak_from_this().lock();
      bool const ctx_managed = (ctx_shared != nullptr);
      std::weak_ptr<ioctx> ctx_weak;
      if (ctx_managed) { ctx_weak = ctx_shared; }

      detail::source_ref<std::size_t> src(
        new lazy_native_source<std::size_t>(this,
                                            ctx_managed,
                                            std::move(ctx_weak),
                                            std::move(owner),
                                            std::move(input_slices),
                                            io_op_type::host_vector_async,
                                            io_priority::high),
        detail::adopt_ref);
      return detail::make_source_sender<std::size_t>(std::move(src));
    } catch (...) {
      auto const error = std::current_exception();
      if (has_device_slice) on_device_dispatch_failure();
      io_attribution_commit{attribution_ledger(), attribution_role()}.commit_failure(error);
      fail_unsubmitted_slices(input_slices);
      return detail::make_error_sender<std::size_t>(error);
    }
  }

  // -- Writes (only for reactors modelling io_write_reactor_c) -----------------

  /// Overridable so a derived context can gate writes at run time.
  [[nodiscard]] bool supports_write() const noexcept override
  {
    return reactor_write_traits_t::supports_write;
  }

  [[nodiscard]] bool supports_device_write() const noexcept override
  {
    return reactor_write_traits_t::supports_device_write;
  }

  /// Largest write slice dispatched as one queue entry; a larger one is cut at
  /// granule-aligned file offsets so its bytes spread over the selected reactors
  /// (see mixed_writev_async_io).  Read from the reactor config's
  /// @c write_split_bytes when it has one; 0 (or no such member) = no split.
  [[nodiscard]] std::size_t write_split_bytes() const noexcept
  {
    if constexpr (requires { _config.write_split_bytes; }) {
      return static_cast<std::size_t>(_config.write_split_bytes);
    } else {
      return 0;
    }
  }

  std::size_t host_write_io(io_object const& object,
                            std::size_t offset,
                            std::size_t size,
                            std::uint8_t const* source) override
  {
    if constexpr (!reactor_write_traits_t::supports_write) {
      return ioctx::host_write_io(object, offset, size, source);
    } else {
      auto const& typed = as_writable(object);
      if (size == 0) return 0;
      auto reactors = next_reactor(typed, 1, io_op_type::host_write);
      if (reactors.empty()) throw std::runtime_error("host_write_io: no available reactors");
      return reactors.front()->host_write(typed, offset, size, source);
    }
  }

  [[nodiscard]] bytes_sender mixed_writev_async_io(
    io_object const& object, std::vector<prepared_io_slice>&& input_slices) noexcept override
  {
    if constexpr (!reactor_write_traits_t::supports_write) {
      return ioctx::mixed_writev_async_io(object, std::move(input_slices));
    } else {
      bool has_device_slice = false;
      try {
        static_cast<void>(as_writable(object));
        auto owner = object.shared_from_this();

        std::erase_if(input_slices, [](prepared_io_slice const& slice) {
          if (!slice.is_write() || slice.size() != 0) return false;
          if (slice.on_complete) { (*slice.on_complete)(slice.h_buffer.fragments(), false); }
          return true;
        });
        if (input_slices.empty()) return detail::make_value_sender<std::size_t>(0);
        static_cast<void>(validate_write_slices(input_slices));

        for (auto const& slice : input_slices) {
          if (!slice.has_device_request()) continue;
          if constexpr (!reactor_write_traits_t::supports_device_write) {
            throw std::system_error(std::make_error_code(std::errc::not_supported),
                                    "mixed_writev_async_io: backend cannot write device memory");
          }
          has_device_slice = true;
        }

        auto ctx_shared        = weak_from_this().lock();
        bool const ctx_managed = (ctx_shared != nullptr);
        std::weak_ptr<ioctx> ctx_weak;
        if (ctx_managed) { ctx_weak = ctx_shared; }

        detail::source_ref<std::size_t> src(
          new lazy_native_source<std::size_t>(this,
                                              ctx_managed,
                                              std::move(ctx_weak),
                                              std::move(owner),
                                              std::move(input_slices),
                                              io_op_type::write_vector_async,
                                              io_priority::high),
          detail::adopt_ref);
        return detail::make_source_sender<std::size_t>(std::move(src));
      } catch (...) {
        auto const error = std::current_exception();
        if (has_device_slice) on_device_dispatch_failure();
        io_attribution_commit{attribution_ledger(), attribution_role()}.commit_failure(error);
        fail_unsubmitted_slices(input_slices);
        return detail::make_error_sender<std::size_t>(error);
      }
    }
  }

  void flush_io(io_object const& object) override
  {
    if constexpr (!reactor_write_traits_t::supports_write) {
      ioctx::flush_io(object);
    } else {
      Reactor::flush(as_writable(object));
    }
  }

  /// One flush slice, queued lazily on the least-backlogged reactor.
  [[nodiscard]] done_sender flush_async_io(io_object const& object,
                                           io_priority priority) noexcept override
  {
    if constexpr (!reactor_write_traits_t::supports_write) {
      return ioctx::flush_async_io(object, priority);
    } else {
      try {
        static_cast<void>(as_writable(object));
        auto owner             = object.shared_from_this();
        auto ctx_shared        = weak_from_this().lock();
        bool const ctx_managed = (ctx_shared != nullptr);
        std::weak_ptr<ioctx> ctx_weak;
        if (ctx_managed) { ctx_weak = ctx_shared; }

        detail::source_ref<void> src(
          new lazy_native_source<void>(this,
                                       ctx_managed,
                                       std::move(ctx_weak),
                                       std::move(owner),
                                       {},
                                       io_op_type::flush_async,
                                       resolve_priority(priority, io_priority::high)),
          detail::adopt_ref);
        return detail::make_source_sender<void>(std::move(src));
      } catch (...) {
        auto const error = std::current_exception();
        io_attribution_commit{attribution_ledger(), attribution_role()}.commit_failure(error);
        return detail::make_error_sender<void>(error);
      }
    }
  }

 protected:
  static void fail_unsubmitted_slices(std::vector<prepared_io_slice>& pending) noexcept
  {
    for (auto& slice : pending) {
      if (slice.on_complete != nullptr) {
        detail::completion_callback_scope cb_guard;
        (*slice.on_complete)(slice.h_buffer.fragments(), false);
        slice.on_complete.reset();
      }
    }
  }

  /**
   * @brief Lazy thin adapter bridging native reactor-backed grouped requests into io_sender<T>.
   *
   * No reactor is touched until start(). Unstarted drop or pre-start cancellation settles any
   * unsubmitted slice callbacks with false and leaves reactors untouched.
   */
  template <typename T>
  class lazy_native_source final : public detail::async_source<T> {
   public:
    lazy_native_source(templated_ioctx* ctx,
                       bool ctx_managed,
                       std::weak_ptr<ioctx> ctx_weak,
                       std::shared_ptr<io_object const> owner,
                       std::vector<prepared_io_slice> slices,
                       io_op_type op_type,
                       io_priority flush_priority) noexcept
      : _ctx(ctx),
        _ctx_managed(ctx_managed),
        _ctx_weak(std::move(ctx_weak)),
        _owner(std::move(owner)),
        _slices(std::move(slices)),
        _op_type(op_type),
        _flush_priority(flush_priority)
    {
    }

    ~lazy_native_source() noexcept override
    {
      _coord_stop_cb.reset();
      _coordinator.reset();
      if (!_slices.empty()) {
        detail::defer_destroy_scope defer_guard;
        fail_unsubmitted_slices(_slices);
        _slices.clear();
      }
    }

    void request_stop() noexcept override { _stop_src.request_stop(); }

    void start(detail::waiter<T>& w) noexcept override
    {
      if (_stop_src.stop_requested()) {
        fail_unsubmitted_slices(_slices);
        _slices.clear();
        w.complete_stopped();
        return;
      }

      if (_ctx_managed && _ctx_weak.expired()) {
        auto err = detail::make_error_ptr_from([] {
          return std::system_error(std::make_error_code(std::errc::operation_canceled),
                                   "templated_ioctx: context destroyed before start");
        });
        fail_unsubmitted_slices(_slices);
        _slices.clear();
        w.complete_error(std::move(err), /*is_canceled=*/true);
        return;
      }

      std::vector<prepared_io_slice> slices;
      auto rollback = [&]() noexcept {
        fail_unsubmitted_slices(_slices.empty() ? slices : _slices);
        _slices.clear();
      };
      std::shared_ptr<grouped_coordinator> coordinator;
      bool has_device_slice =
        std::any_of(_slices.begin(), _slices.end(), [](prepared_io_slice const& s) {
          return s.has_device_request();
        });
      try {
        auto const& typed       = as_typed(*_owner);
        std::size_t total_bytes = 0;
        int device_id           = -1;
        int current_device      = -1;

        if (_op_type == io_op_type::host_vector_async) {
          slices = std::move(_slices);
          std::erase_if(slices, [&](auto& slice) {
            if (slice.rng.size == 0 || slice.rng.offset >= typed.size()) {
              if (slice.is_fragmented()) {
                CUCASCADE_LOG_WARN(
                  "templated_ioctx: dropping fragmented slice [{}, +{}) outside object '{}' of {} "
                  "bytes; caller must clamp to EOF",
                  slice.rng.offset,
                  slice.rng.size,
                  typed.object_path(),
                  typed.size());
              }
              if (slice.on_complete != nullptr) {
                detail::completion_callback_scope cb_guard;
                (*slice.on_complete)(slice.h_buffer.fragments(), false);
                slice.on_complete.reset();
              }
              return true;
            }

            slice.rng.size = std::min(slice.rng.size, typed.size() - slice.rng.offset);
            if (slice.rng.size > std::numeric_limits<std::size_t>::max() - total_bytes) {
              throw std::overflow_error("mixed read byte count overflow");
            }
            total_bytes += slice.rng.size;

            if (slice.has_device_request()) {
              has_device_slice = true;
              if (slice.d_buffer.device_id < 0) {
                if (current_device < 0) current_device = detail::current_cuda_device();
                slice.d_buffer.device_id = current_device;
              }
              if (device_id < 0) device_id = slice.d_buffer.device_id;
            }
            return false;
          });

          if (slices.empty()) {
            if constexpr (std::is_void_v<T>) {
              w.complete_value();
            } else {
              w.complete_value(0);
            }
            return;
          }
        } else if (_op_type == io_op_type::write_vector_async) {
          // The owned slices have already passed overlap and overflow checks at admission.
          for (auto& slice : _slices) {
            total_bytes += slice.size();
            if (!slice.has_device_request()) continue;
            has_device_slice = true;
            if (slice.d_buffer.device_id < 0) {
              if (current_device < 0) current_device = detail::current_cuda_device();
              slice.d_buffer.device_id = current_device;
            }
            if (device_id < 0) device_id = slice.d_buffer.device_id;
          }
          // Retain logical obligations until publication. A split request may
          // have several physical copies of the same callback.
          slices = split_write_slices(std::move(_slices), _ctx->write_split_bytes());
        } else {
          slices.push_back(make_flush_slice(_flush_priority));
        }

        if (has_device_slice) { detail::resolve_default_streams(slices); }

        auto const priority = request_priority(slices);
        for (auto& slice : slices) {
          slice.priority = priority;
        }

        std::vector<std::pair<std::size_t, std::size_t>> spans;
        {
          auto const first_class = _ctx->slice_class(typed, slices.front());
          bool mixed             = false;
          for (std::size_t i = 1; i < slices.size() && !mixed; ++i) {
            mixed = _ctx->slice_class(typed, slices[i]) != first_class;
          }
          if (!mixed) {
            spans.emplace_back(0, slices.size());
          } else {
            std::vector<std::size_t> classes(slices.size());
            std::vector<std::size_t> order(slices.size());
            for (std::size_t i = 0; i < slices.size(); ++i) {
              classes[i] = _ctx->slice_class(typed, slices[i]);
              order[i]   = i;
            }
            std::stable_sort(order.begin(), order.end(), [&classes](std::size_t a, std::size_t b) {
              return classes[a] < classes[b];
            });
            std::vector<prepared_io_slice> sorted;
            sorted.reserve(slices.size());
            spans.reserve(slices.size());
            for (std::size_t i = 0; i < order.size(); ++i) {
              if (i == 0 || classes[order[i]] != classes[order[i - 1]]) spans.emplace_back(i, i);
              spans.back().second = i + 1;
            }
            for (auto const index : order) {
              sorted.push_back(std::move(slices[index]));
            }
            slices = std::move(sorted);
          }
        }

        std::vector<std::vector<Reactor*>> routes;
        routes.reserve(spans.size());
        for (auto const& [first, last] : spans) {
          std::span<prepared_io_slice const> const members{slices.data() + first, last - first};
          auto class_device = device_id;
          if (spans.size() > 1) {
            class_device = -1;
            for (auto const& slice : members) {
              if (slice.has_device_request()) {
                class_device = slice.d_buffer.device_id;
                break;
              }
            }
          }
          routes.push_back(_ctx->select_reactors(typed, members, _op_type, class_device));
        }

        // Empty route check before creating coordinator and without firing
        // on_device_dispatch_failure().
        if (std::any_of(routes.begin(), routes.end(), [](auto const& r) { return r.empty(); })) {
          auto err = detail::make_error_ptr<std::runtime_error>(
            _op_type == io_op_type::host_vector_async
              ? "mixed_readv_async_io: no available reactors"
              : (_op_type == io_op_type::write_vector_async
                   ? "mixed_writev_async_io: no available reactors"
                   : "flush_async_io: no available reactors"));
          if (!w.external_failure_attribution) {
            io_attribution_commit{_ctx->attribution_ledger(), _ctx->attribution_role()}
              .commit_failure_category(/*canceled=*/false);
          }
          rollback();
          w.complete_error(std::move(err), /*is_canceled=*/false);
          return;
        }

        coordinator = std::make_shared<grouped_coordinator>(total_bytes, slices.size());
        coordinator->set_external_failure_attribution(w.external_failure_attribution);
        {
          io_attribution_commit commit;
          commit.ledger   = _ctx->attribution_ledger();
          commit.role     = _ctx->attribution_role();
          commit.is_write = (_op_type == io_op_type::write_vector_async);
          if (commit.is_write) {
            commit.write_bytes = total_bytes;
          } else if (_op_type == io_op_type::host_vector_async) {
            for (auto const& slice : slices) {
              if (slice.is_prefetch) {
                commit.prefetch_bytes += slice.size();
              } else if (slice.has_host_request() && slice.has_device_request()) {
                commit.dual_target_bytes += slice.size();
                if (slice.is_fragmented()) {
                  auto const frags = slice.h_buffer.fragments();
                  if (frags.size() > 1) { ++commit.dual_merged_slices; }
                  auto const chunk_bytes = _ctx->staging_block_size();
                  if (chunk_bytes != 0 && !frags.empty()) {
                    std::size_t const file_sz = typed.size();
                    for (auto* chunk : frags) {
                      if (chunk == nullptr) { continue; }
                      auto const [raw_lo, raw_hi] =
                        cache::fill_span(chunk->state.load().fill(), chunk->offset, chunk_bytes);
                      std::size_t const hi = std::min(raw_hi, file_sz);
                      if (raw_lo < file_sz && hi > raw_lo && raw_lo < slice.rng.end() &&
                          hi > slice.rng.offset &&
                          (raw_lo < slice.rng.offset || hi > slice.rng.end())) {
                        ++commit.dual_strict_subrange_slices;
                        break;
                      }
                    }
                  }
                }
              } else if (slice.has_device_request()) {
                commit.demand_device_bytes += slice.size();
              } else {
                commit.demand_host_bytes += slice.size();
              }
            }
          }
          coordinator->set_attribution(std::move(commit));
        }

        auto future = coordinator->get_future();

        auto const batch = !reactor_traits_t::prefers_bulk_io && !has_device_slice
                             ? _ctx->range_batch_slices()
                             : std::size_t{0};

        std::vector<std::pair<Reactor*, std::unique_ptr<grouped_io_request>>> requests;
        for (std::size_t route = 0; route < routes.size(); ++route) {
          auto const& reactors       = routes[route];
          auto const [first, last]   = spans[route];
          auto const partition_count = std::min(reactors.size(), last - first);
          std::vector<std::vector<prepared_io_slice>> partitions(partition_count);
          std::vector<std::size_t> partition_bytes(partition_count, 0);

          for (std::size_t i = first; i < last; ++i) {
            auto const& slice   = slices[i];
            auto const smallest = static_cast<std::size_t>(
              std::min_element(partition_bytes.begin(), partition_bytes.end()) -
              partition_bytes.begin());
            partition_bytes[smallest] += slice.size();
            partitions[smallest].push_back(slice);
          }

          requests.reserve(requests.size() + partition_count);
          for (std::size_t i = 0; i < partition_count; ++i) {
            auto& partition = partitions[i];
            if (batch == 0 || partition.size() <= batch) {
              requests.emplace_back(
                reactors[i], grouped_io_request::create(_owner, std::move(partition), coordinator));
              continue;
            }
            for (std::size_t part_first = 0; part_first < partition.size(); part_first += batch) {
              auto const part_last = std::min(partition.size(), part_first + batch);
              std::vector<prepared_io_slice> part(
                std::make_move_iterator(partition.begin() +
                                        static_cast<std::ptrdiff_t>(part_first)),
                std::make_move_iterator(partition.begin() +
                                        static_cast<std::ptrdiff_t>(part_last)));
              requests.emplace_back(
                reactors[i], grouped_io_request::create(_owner, std::move(part), coordinator));
            }
          }
        }

        // Construct the exact terminal type required by semi_future::install_callback before
        // publishing so installation is move-only and non-allocating.
        using terminal_type = exec::invocable<void(exec::try_t<std::size_t>&&) &&>;
        auto* raw           = this;
        detail::source_ref<T> self_keep(this, detail::retain_ref);
        terminal_type terminal{
          [raw, self = std::move(self_keep)](exec::try_t<std::size_t>&& outcome) mutable noexcept {
            detail::defer_destroy_scope defer_guard;
            bool stopped     = false;
            bool is_canceled = false;
            if (auto c = raw->_coordinator.lock()) {
              stopped = c->settled_as_stopped();
              // The coordinator ranked the original status before formatting. A canceled
              // operation may carry bad_alloc here. A broken promise has no live coordinator.
              is_canceled = outcome.has_exception() && !c->has_error();
            }
            raw->_coord_stop_cb.reset();
            raw->_coordinator.reset();
            auto* waiter = raw->_waiter;
            self.reset();
            if (outcome.has_exception()) {
              waiter->complete_error(std::move(outcome).exception(), is_canceled);
            } else if (stopped) {
              waiter->complete_stopped();
            } else {
              if constexpr (std::is_void_v<T>) {
                waiter->complete_value();
              } else {
                waiter->complete_value(std::move(outcome).value());
              }
            }
          }};

        // Nothing below can throw. Bind stop bridging and re-check pre-stop before publishing.
        _waiter      = &w;
        _coordinator = coordinator;
        _coord_stop_cb.emplace(_stop_src.get_token(), coord_stop_fn{_coordinator});
        if (_stop_src.stop_requested()) {
          _coord_stop_cb.reset();
          _coordinator.reset();
          rollback();
          coordinator->abandon_silent();
          w.complete_stopped();
          return;
        }

        // Last step before reactor publication: install the pre-built terminal, then hand every
        // grouped_io_request to its noexcept reactor->enqueue().
        _slices.clear();
        std::move(future).install_callback(std::move(terminal));
        for (auto& [reactor, request] : requests) {
          reactor->enqueue(std::move(request));
        }
        return;
      } catch (...) {
        auto error = std::current_exception();
        if (!error) { error = detail::fallback_bad_alloc_ptr(); }
        if (has_device_slice) _ctx->on_device_dispatch_failure();
        rollback();
        if (coordinator) {
          _coord_stop_cb.reset();
          _coordinator.reset();
          coordinator->abandon_with_error(error);
        } else if (!w.external_failure_attribution) {
          io_attribution_commit{_ctx->attribution_ledger(), _ctx->attribution_role()}
            .commit_failure(error);
        }
        w.complete_error(std::move(error), /*is_canceled=*/false);
      }
    }

   private:
    struct coord_stop_fn {
      std::weak_ptr<grouped_coordinator> coord;
      void operator()() const noexcept
      {
        if (auto c = coord.lock()) { c->request_stop(); }
      }
    };

    templated_ioctx* _ctx{nullptr};
    bool _ctx_managed{false};
    std::weak_ptr<ioctx> _ctx_weak;
    std::shared_ptr<io_object const> _owner;
    std::vector<prepared_io_slice> _slices;
    io_op_type _op_type{io_op_type::host_vector_async};
    io_priority _flush_priority{io_priority::high};
    detail::waiter<T>* _waiter{nullptr};
    stdexec::inplace_stop_source _stop_src;
    // Weak reference avoids a cycle with `grouped_coordinator::_promise` (which owns `terminal`
    // holding `self_keep` to this source) so dropping an uncompleted request still fires
    // broken_promise. Declared before `_coord_stop_cb` so the callback unregisters first.
    std::weak_ptr<grouped_coordinator> _coordinator;
    std::optional<stdexec::inplace_stop_callback<coord_stop_fn>> _coord_stop_cb;
  };

  /**
   * @brief Routing class of @p slice: slices of one request with different classes are
   *        routed (@ref select_reactors) separately, under the request's one coordinator.
   *
   * The default puts every slice in class 0, so a request is routed as a whole.
   */
  [[nodiscard]] virtual std::size_t slice_class(
    [[maybe_unused]] io_object_type const& object,
    [[maybe_unused]] prepared_io_slice const& slice) const
  {
    return 0;
  }

  /// Slice-aware policy; by default preserve the existing reactor fan-out.
  virtual std::vector<Reactor*> select_reactors(io_object_type const& object,
                                                std::span<prepared_io_slice const> slices,
                                                io_op_type operation,
                                                int device_id)
  {
    return next_reactor(object, slices.size(), operation, device_id);
  }

  /// Resolve the queue tier for a request whose slices are @p slices.  An
  /// explicit priority on the first slice wins (a cache prefetch stamps
  /// @c low).  @c automatic always resolves to @c high, whatever the call
  /// shape: a caller that did not opt into the low tier is treated as demand
  /// work it may block on (a multi-range host read from a native decoder is
  /// exactly that), so only explicitly-stamped background work runs low.
  [[nodiscard]] static io_priority request_priority(
    std::vector<prepared_io_slice> const& slices) noexcept
  {
    return resolve_priority(slices.front().priority, io_priority::high);
  }

  /**
   * @brief Applies backend policy after synchronous device dispatch fails.
   *
   * Called from the exception handlers in mixed_readv_async_io() when the failed
   * request carried at least one device slice, before the exception is returned
   * through an errored future or reported to the request's coordinator.
   *
   * An S3-over-RDMA backend overrides this hook to check for a sticky CUDA
   * context error. Returning such an error as an ordinary request failure
   * could allow registered GPU memory to be reused or released before RDMA
   * writes and CUDA work are known to be quiescent. In that case the backend
   * must invoke its fatal policy instead of returning.
   *
   * The default implementation does nothing. An override must not throw or
   * re-enter this ioctx.
   */
  virtual void on_device_dispatch_failure() noexcept {}

  std::shared_ptr<io_object> create_io_object(std::string path) override
  {
    return std::shared_ptr<io_object>(Reactor::create_io_object(std::move(path)));
  }

  std::shared_ptr<io_object> create_io_object_for_write(std::string path,
                                                        write_open_options options) override
  {
    if constexpr (!reactor_write_traits_t::supports_write) {
      return ioctx::create_io_object_for_write(std::move(path), options);
    } else {
      return std::shared_ptr<io_object>(
        Reactor::create_io_object_for_write(std::move(path), options));
    }
  }

  /**
   * @brief Cut every write slice larger than @p split_bytes into sub-slices.
   *
   * Cut points are file offsets that are multiples of @p split_bytes rounded
   * down to the write granule, so an O_DIRECT-aligned slice stays aligned piece
   * by piece.  Each piece keeps the slice's source (advanced to its offset),
   * stream, device and priority.  @p split_bytes == 0 returns the input.
   */
  [[nodiscard]] static std::vector<prepared_io_slice> split_write_slices(
    std::vector<prepared_io_slice>&& slices, std::size_t split_bytes)
  {
    if (split_bytes == 0) return std::move(slices);
    auto const granule = write_granule();
    auto const piece   = std::max(granule, split_bytes - split_bytes % granule);

    std::vector<prepared_io_slice> result;
    result.reserve(slices.size());
    for (auto& slice : slices) {
      if (slice.size() <= piece) {
        result.push_back(slice);
        continue;
      }
      auto const begin = slice.offset();
      auto const end   = slice.rng.end();
      auto cursor      = begin;
      while (cursor < end) {
        auto const boundary = cursor - cursor % piece + piece;
        auto const stop     = std::min(end, boundary);
        auto part           = slice;
        part.rng            = range{cursor, stop - cursor};
        auto const delta    = cursor - begin;
        if (part.has_device_request()) {
          part.d_buffer.data += delta;
        } else {
          part.h_buffer.buffer = std::get<std::uint8_t*>(slice.h_buffer.buffer) + delta;
        }
        result.push_back(std::move(part));
        cursor = stop;
      }
    }
    return result;
  }

  reactor_config_type _config{};
  std::vector<std::unique_ptr<Reactor>> _reactors;
  std::atomic<std::size_t> _next{0};
  bool _started{false};

 private:
  /// Whether the calling thread is the worker of one of the reactors.
  [[nodiscard]] bool destroyed_on_own_worker() const noexcept
  {
    if constexpr (reactor_reports_worker_thread<Reactor>) {
      return std::any_of(_reactors.begin(), _reactors.end(), [](auto const& reactor) {
        return reactor->on_worker_thread();
      });
    } else {
      return false;
    }
  }

  static void shutdown_reactors(std::vector<std::unique_ptr<Reactor>>& reactors) noexcept
  {
    for (auto& reactor : reactors) {
      try {
        reactor->shutdown();
      } catch (std::exception const& error) {
        CUCASCADE_LOG_ERROR("templated_ioctx: reactor shutdown failed: {}", error.what());
      } catch (...) {
        CUCASCADE_LOG_ERROR("templated_ioctx: reactor shutdown failed: unknown error");
      }
    }
  }

  static io_object_type const& as_typed(io_object const& object)
  {
    auto const* typed = dynamic_cast<io_object_type const*>(&object);
    if (typed == nullptr) throw std::invalid_argument("I/O object belongs to another backend");
    return *typed;
  }

  /// @ref as_typed, plus @c bad_file_descriptor for an object opened read-only.
  static io_object_type const& as_writable(io_object const& object)
  {
    auto const& typed = as_typed(object);
    if (!typed.writable()) {
      throw std::system_error(
        std::make_error_code(std::errc::bad_file_descriptor),
        "templated_ioctx: '" + typed.object_path() + "' was not opened for writing");
    }
    return typed;
  }
};

}  // namespace cucascade::io
