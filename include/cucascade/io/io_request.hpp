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

#include <cucascade/cuda/device_copy_batch.hpp>
#include <cucascade/error.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/io_attribution.hpp>
#include <cucascade/io/io_sender.hpp>
#include <cucascade/io/types.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda_runtime.h>

#include <sys/uio.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace cucascade::io {

namespace detail {
// Failure reporting follows Sirius device health. Only terminal_cuda_status
// can establish DMA stop, regardless of the reporting priority.
[[nodiscard]] inline bool fatal_io_status(cudaError_t status) noexcept
{
  return terminal_cuda_status(status) || status == cudaErrorECCUncorrectable ||
         status == cudaErrorContextIsDestroyed || status == cudaErrorUnknown;
}
}  // namespace detail

/**
 * @brief Fan-in shared by every physical operation derived from one logical read.
 *
 * The initial task count is one credit per prepared slice. Before a reactor
 * expands a slice into N physical operations it adds N-1 credits, then every
 * success, failure, or cancellation settles exactly one credit. The first
 * error stops further dispatch immediately, but the future is not fulfilled
 * until all already-published operations have drained.
 *
 * A successful future resolves with @c bytes_requested, the bytes of the
 * slices as clamped to EOF at dispatch, so a reactor reports a slice as
 * successful only once every one of those bytes was delivered: a transfer that
 * comes up short of them (the file shrank after it was opened) settles its
 * credit with an error, never with success.
 */
class grouped_coordinator final {
 public:
  using error_type = std::variant<std::exception_ptr, cudaError_t, std::error_code>;

  grouped_coordinator(std::size_t bytes_requested, std::size_t initial_tasks)
    : _bytes_requested(bytes_requested),
      _tasks_remaining(initial_tasks),
      _stop_state(initial_tasks == 0 ? stop_state::finished : stop_state::active)
  {
  }

  grouped_coordinator(grouped_coordinator const&)            = delete;
  grouped_coordinator& operator=(grouped_coordinator const&) = delete;

  [[nodiscard]] bool should_continue() const noexcept
  {
    return _continue.load(std::memory_order_acquire);
  }

  /// Request cooperative cancellation of further dispatch without consuming any task credits or
  /// locking. Already-submitted physical operations still drain before settlement.
  void request_stop() noexcept
  {
    auto expected = stop_state::active;
    if (_stop_state.compare_exchange_strong(
          expected, stop_state::requested, std::memory_order_acq_rel)) {
      _continue.store(false, std::memory_order_release);
    }
  }

  [[nodiscard]] bool stop_requested() const noexcept
  {
    return _stop_state.load(std::memory_order_acquire) == stop_state::requested;
  }

  [[nodiscard]] bool has_error() const noexcept
  {
    return _error_rank.load(std::memory_order_acquire) >= k_rank_error;
  }

  [[nodiscard]] bool settled_as_stopped() const noexcept
  {
    return _settled_stopped.load(std::memory_order_acquire);
  }

  /// When true, the outer composite caller (e.g. fs_cache mixed read) merges errors and commits
  /// final failure attribution once; this coordinator still commits its own success bytes.
  void set_external_failure_attribution(bool external) noexcept
  {
    _external_failure_attribution = external;
  }

  [[nodiscard]] std::size_t bytes_requested() const noexcept { return _bytes_requested; }

  [[nodiscard]] std::size_t tasks_remaining() const noexcept
  {
    return _tasks_remaining.load(std::memory_order_acquire);
  }

  /// Attach non-overlapping logical byte attribution committed once on terminal settlement.
  void set_attribution(io_attribution_commit commit) noexcept { _attribution = std::move(commit); }

  /**
   * @brief Add credits for a slice expansion.
   *
   * This must happen before any derived operation can become visible to a
   * worker. The original slice credit keeps the count non-zero while it is
   * being expanded.
   */
  void add_tasks(std::size_t count) noexcept
  {
    if (count == 0) return;

    auto current = _tasks_remaining.load(std::memory_order_acquire);
    while (current != 0) {
      assert(current <= std::numeric_limits<std::size_t>::max() - count);
      if (_tasks_remaining.compare_exchange_weak(
            current, current + count, std::memory_order_acq_rel, std::memory_order_acquire)) {
        return;
      }
    }
    assert(false && "cannot expand a completed grouped I/O request");
  }

  void on_complete() noexcept { settle_one(); }

  /// Settle one credit as cooperatively stopped (no heap allocation). A later real or fatal error
  /// from an in-flight sibling still takes precedence.
  void report_stopped() noexcept
  {
    _continue.store(false, std::memory_order_release);
    if (_error_rank.load(std::memory_order_acquire) < k_rank_cancel) {
      std::lock_guard lock(_state_mutex);
      if (_error_rank.load(std::memory_order_relaxed) < k_rank_cancel) {
        _error_rank.store(k_rank_cancel, std::memory_order_release);
        _stopped_outcome = true;
      }
    }
    settle_one();
  }

  /// Settle an unsubmitted coordinator immediately with @p error (covers both before and after
  /// get_future() / callback installation without double attribution or broken_promise allocation).
  void abandon_with_error(std::exception_ptr error) noexcept
  {
    bool fulfill_promise = false;
    {
      std::lock_guard lock(_state_mutex);
      if (_fulfilled) { return; }
      _fulfilled = true;
      _continue.store(false, std::memory_order_release);
      _tasks_remaining.store(0, std::memory_order_release);
      fulfill_promise = _future_taken;
    }

    auto err = error ? std::move(error) : detail::fallback_bad_alloc_ptr();
    if (!_external_failure_attribution) { _attribution.commit_failure(err); }
    if (fulfill_promise) { _promise.set_exception(std::move(err)); }
  }

  /// Silently settle an unsubmitted coordinator on pre-start cancellation (zero heap allocation,
  /// zero attribution).
  void abandon_silent() noexcept
  {
    bool fulfill_promise = false;
    {
      std::lock_guard lock(_state_mutex);
      if (_fulfilled) { return; }
      _fulfilled = true;
      _continue.store(false, std::memory_order_release);
      _tasks_remaining.store(0, std::memory_order_release);
      fulfill_promise = _future_taken;
    }
    if (fulfill_promise) { _promise.set_value(0); }
  }

  /// The request resolves with the highest-priority outcome reported across all credits:
  /// fatal CUDA > ordinary real error > cancellation/stop > success.
  void report_error(error_type const& error,
                    std::source_location loc = std::source_location::current()) noexcept
  {
    _continue.store(false, std::memory_order_release);
    auto const rank        = classify_error_rank(error);
    bool const is_stop_ctx = (rank == k_rank_cancel) && stop_requested();

    if (rank > _error_rank.load(std::memory_order_acquire)) {
      std::exception_ptr converted;
      if (!is_stop_ctx) { converted = to_exception_ptr(error, loc); }

      std::lock_guard lock(_state_mutex);
      if (rank > _error_rank.load(std::memory_order_relaxed)) {
        if (is_stop_ctx) {
          _first_exception = nullptr;
          _stopped_outcome = true;
        } else {
          _first_exception = std::move(converted);
          _stopped_outcome = false;
        }
        _error_rank.store(rank, std::memory_order_release);
      }
    }
    settle_one();
  }
  [[nodiscard]] exec::semi_future<std::size_t> get_future()
  {
    exec::semi_future<std::size_t> future;
    {
      std::lock_guard lock(_state_mutex);
      assert(!_future_taken && "grouped coordinator future may only be retrieved once");
      future        = _promise.get_semi_future();
      _future_taken = true;
    }
    resolve_if_ready();
    return future;
  }

 private:
  enum class stop_state : std::uint8_t { active, requested, finished };

  static constexpr std::uint8_t k_rank_none   = 0;
  static constexpr std::uint8_t k_rank_cancel = 1;
  static constexpr std::uint8_t k_rank_error  = 2;
  static constexpr std::uint8_t k_rank_fatal  = 3;

  [[nodiscard]] static std::uint8_t classify_error_rank(error_type const& error) noexcept
  {
    if (auto const* status = std::get_if<cudaError_t>(&error)) {
      return detail::fatal_io_status(*status) ? k_rank_fatal : k_rank_error;
    }
    if (auto const* ec = std::get_if<std::error_code>(&error)) {
      return (*ec == std::errc::operation_canceled) ? k_rank_cancel : k_rank_error;
    }
    if (auto const* thrown = std::get_if<std::exception_ptr>(&error); thrown && *thrown) {
      try {
        std::rethrow_exception(*thrown);
      } catch (cuda_status_error const& e) {
        return detail::fatal_io_status(e.error_code()) ? k_rank_fatal : k_rank_error;
      } catch (std::system_error const& e) {
        return (e.code() == std::errc::operation_canceled) ? k_rank_cancel : k_rank_error;
      } catch (...) {
        return k_rank_error;
      }
    }
    return k_rank_error;
  }

  [[nodiscard]] static std::exception_ptr to_exception_ptr(error_type const& error,
                                                           std::source_location loc) noexcept
  {
    if (std::holds_alternative<std::exception_ptr>(error)) {
      auto ep = std::get<std::exception_ptr>(error);
      return ep ? std::move(ep) : detail::fallback_bad_alloc_ptr();
    }
    if (std::holds_alternative<cudaError_t>(error)) {
      auto const value = std::get<cudaError_t>(error);
      return detail::make_cuda_status_error_ptr(value, [value, loc] {
        return "CUDA error: " + std::string(cudaGetErrorString(value)) + " at " + loc.file_name() +
               ":" + std::to_string(loc.line());
      });
    }

    auto const value = std::get<std::error_code>(error);
    return detail::make_error_ptr_from([value, loc] {
      return std::system_error(
        value,
        "System error at " + std::string(loc.file_name()) + ":" + std::to_string(loc.line()));
    });
  }

  void settle_one() noexcept
  {
    auto current = _tasks_remaining.load(std::memory_order_acquire);
    while (current != 0) {
      if (current == 1) {
        // Only the owner of the last credit can still expand it. Close the stop window
        // before publishing zero, even if get_future() has not been called yet.
        auto expected = stop_state::active;
        _stop_state.compare_exchange_strong(
          expected, stop_state::finished, std::memory_order_acq_rel);
      }
      if (_tasks_remaining.compare_exchange_weak(
            current, current - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        if (current == 1) resolve_if_ready();
        return;
      }
    }
    assert(false && "a grouped I/O task was completed more than once");
  }

  void resolve_if_ready() noexcept
  {
    std::exception_ptr error;
    bool stopped  = false;
    bool canceled = false;
    {
      std::lock_guard lock(_state_mutex);
      if (_tasks_remaining.load(std::memory_order_acquire) != 0 || !_future_taken || _fulfilled) {
        return;
      }
      _fulfilled      = true;
      auto const rank = _error_rank.load(std::memory_order_acquire);
      if ((rank <= k_rank_cancel && stop_requested()) ||
          (rank == k_rank_cancel && _stopped_outcome)) {
        stopped = true;
      } else if (rank != k_rank_none) {
        canceled = rank == k_rank_cancel;
        error    = _first_exception ? _first_exception : detail::fallback_bad_alloc_ptr();
      }
    }

    if (stopped) {
      _settled_stopped.store(true, std::memory_order_release);
      // Deliver zero-alloc value sentinel; lazy_semi_future_source checks settled_as_stopped()
      // and completes its waiter with set_stopped(). Pure caller stop records neither success nor
      // shutdown failure attribution.
      _promise.set_value(0);
    } else if (error != nullptr) {
      if (!_external_failure_attribution) { _attribution.commit_failure_category(canceled); }
      _promise.set_exception(std::move(error));
    } else {
      _attribution.commit_success();
      _promise.set_value(_bytes_requested);
    }
  }

  std::size_t const _bytes_requested;
  std::atomic<std::size_t> _tasks_remaining;
  std::atomic<bool> _continue{true};
  std::atomic<stop_state> _stop_state;
  std::atomic<std::uint8_t> _error_rank{k_rank_none};
  std::atomic<bool> _settled_stopped{false};

  mutable std::mutex _state_mutex;
  std::exception_ptr _first_exception;
  bool _stopped_outcome{false};
  bool _future_taken{false};
  bool _fulfilled{false};
  bool _external_failure_attribution{false};
  exec::promise<std::size_t> _promise;
  io_attribution_commit _attribution;
};

/**
 * @brief A queue entry containing logical slices and their shared fan-in.
 *
 * The object and fragment-pointer arrays are owned for the full asynchronous
 * lifetime. Reactors keep an active request locally and consume its slices in
 * order; they do not explode the group into queue entries before slot capacity
 * is known.
 */
class grouped_io_request final {
 public:
  static std::unique_ptr<grouped_io_request> create(
    std::shared_ptr<const io_object> object,
    std::vector<prepared_io_slice> slices,
    std::shared_ptr<grouped_coordinator> coordinator)
  {
    if (object == nullptr || coordinator == nullptr) {
      throw std::invalid_argument("grouped_io_request requires an object and coordinator");
    }
    return std::unique_ptr<grouped_io_request>(
      new grouped_io_request(std::move(object), std::move(slices), std::move(coordinator)));
  }

  static std::unique_ptr<grouped_io_request> create(std::shared_ptr<const io_object> object,
                                                    std::vector<prepared_io_slice> slices)
  {
    std::size_t bytes = 0;
    for (auto const& slice : slices) {
      if (slice.size() > std::numeric_limits<std::size_t>::max() - bytes) {
        throw std::overflow_error("grouped I/O byte count overflow");
      }
      bytes += slice.size();
    }
    auto coordinator = std::make_shared<grouped_coordinator>(bytes, slices.size());
    return create(std::move(object), std::move(slices), std::move(coordinator));
  }

  [[nodiscard]] bool empty() const noexcept { return _next == slices.size(); }

  [[nodiscard]] std::size_t remaining_slices() const noexcept { return slices.size() - _next; }

  [[nodiscard]] std::size_t remaining_bytes() const noexcept
  {
    std::size_t bytes = 0;
    for (std::size_t i = _next; i < slices.size(); ++i) {
      bytes += slices[i].size();
    }
    return bytes;
  }

  [[nodiscard]] prepared_io_slice& front() noexcept
  {
    assert(!empty());
    return slices[_next];
  }

  [[nodiscard]] prepared_io_slice take_front() noexcept
  {
    assert(!empty());
    return std::move(slices[_next++]);
  }

  void cancel_remaining(grouped_coordinator::error_type const& error) noexcept
  {
    while (!empty()) {
      auto slice = take_front();
      if (slice.on_complete != nullptr) { (*slice.on_complete)(slice.h_buffer.fragments(), false); }
      coordinator->report_error(error);
    }
  }

  /// True until the first slice has been taken (expanded) by a reactor.
  [[nodiscard]] bool not_started() const noexcept { return _next == 0; }

  std::shared_ptr<const io_object> obj;
  std::vector<prepared_io_slice> slices;
  std::shared_ptr<grouped_coordinator> coordinator;
  /// Queue this request waits in; never @c automatic once a templated_ioctx has
  /// dispatched it (it resolves that before enqueueing).
  io_priority priority{io_priority::high};
  /// Stamped by the reactor at enqueue; diagnostic (queue-delay gauge) only.
  std::chrono::steady_clock::time_point enqueued_at{};

 private:
  grouped_io_request(std::shared_ptr<const io_object> object,
                     std::vector<prepared_io_slice> request_slices,
                     std::shared_ptr<grouped_coordinator> group)
    : obj(std::move(object)), slices(std::move(request_slices)), coordinator(std::move(group))
  {
    if (!slices.empty()) {
      priority = resolve_priority(slices.front().priority, io_priority::high);
    }
  }

  std::size_t _next{0};
};

struct device_cpy_request {
  range req_rng;
  device_buffer d_buffer;
  int device_id{-1};

  struct submit_result {
    cudaError_t status{cudaSuccess};
    std::exception_ptr host_error{};
    bool attempted{false};
  };

  /// Detailed H2D submission preserving pre-enqueue host exceptions (e.g. bad_alloc from
  /// device_copy_batch::reserve) and recording whether any CUDA copy submission was attempted.
  [[nodiscard]] submit_result copy_async_detailed(range io_rng,
                                                  std::span<iovec const> host_buf,
                                                  cudaEvent_t event = nullptr) const noexcept
  {
    submit_result out{};
    int prev_device  = -1;
    bool switched    = false;
    auto restore_dev = [&]() noexcept {
      if (switched) { std::ignore = cudaSetDevice(prev_device); }
    };
    try {
      if (d_buffer.data == nullptr) {
        out.status = cudaErrorInvalidValue;
        return out;
      }

      auto const copy_rng = intersect(req_rng, io_rng);
      if (copy_rng.empty()) {
        out.status = req_rng.empty() ? cudaSuccess : cudaErrorInvalidValue;
        return out;
      }

      int target_device = device_id >= 0 ? device_id : d_buffer.device_id;
      if (target_device < 0) {
        auto const status = cudaGetDevice(&target_device);
        if (status != cudaSuccess) {
          out.status = status;
          return out;
        }
      }
      if (auto const st = cudaGetDevice(&prev_device); st != cudaSuccess) {
        out.status = st;
        return out;
      }
      if (prev_device != target_device) {
        if (auto const st = cudaSetDevice(target_device); st != cudaSuccess) {
          out.status = st;
          return out;
        }
        switched = true;
      }

      std::size_t skip      = copy_rng.offset - io_rng.offset;
      std::size_t copied    = 0;
      auto* device_dst      = d_buffer.data + (copy_rng.offset - req_rng.offset);
      std::size_t remaining = copy_rng.size;

      cucascade::cuda::device_copy_batch batch;
      batch.reserve(host_buf.size());
      for (auto const& entry : host_buf) {
        auto const length = entry.iov_len;
        if (skip >= length) {
          skip -= length;
          continue;
        }

        auto const available = length - skip;
        auto const bytes     = std::min(available, remaining);
        auto const* source   = static_cast<std::uint8_t const*>(entry.iov_base) + skip;
        batch.add(device_dst + copied, source, bytes);
        copied += bytes;
        remaining -= bytes;
        skip = 0;
        if (remaining == 0) break;
      }

      if (remaining != 0) {
        restore_dev();
        out.status = cudaErrorInvalidValue;
        return out;
      }
      out.attempted          = true;
      auto const copy_status = batch.enqueue(d_buffer.stream);
      if (copy_status != cudaSuccess) {
        restore_dev();
        out.status = copy_status;
        return out;
      }
      out.status = event == nullptr ? cudaSuccess : cudaEventRecord(event, d_buffer.stream.get());
      restore_dev();
      return out;
    } catch (...) {
      restore_dev();
      out.host_error = std::current_exception();
      if (!out.host_error) { out.host_error = detail::fallback_bad_alloc_ptr(); }
      return out;
    }
  }

  /**
   * @brief Copy the logical request window out of physical I/O buffers.
   *
   * @p host_buf represents all bytes in @p io_rng in order. Aligned physical
   * over-read is skipped, fragmented sources are batched, and the optional
   * event is recorded after the final copy on the destination stream.
   */
  [[nodiscard]] cudaError_t copy_async(range io_rng,
                                       std::span<iovec const> host_buf,
                                       cudaEvent_t event = nullptr) const noexcept
  {
    auto const r = copy_async_detailed(io_rng, host_buf, event);
    return r.host_error ? cudaErrorUnknown : r.status;
  }

  /// Detailed D2H submission preserving pre-enqueue host exceptions and attempted flag.
  [[nodiscard]] submit_result copy_to_host_async_detailed(
    range io_rng, std::span<iovec const> host_buf, cudaEvent_t event = nullptr) const noexcept
  {
    submit_result out{};
    int prev_device  = -1;
    bool switched    = false;
    auto restore_dev = [&]() noexcept {
      if (switched) { std::ignore = cudaSetDevice(prev_device); }
    };
    try {
      if (d_buffer.data == nullptr || io_rng.empty() || io_rng.offset < req_rng.offset ||
          io_rng.end() > req_rng.end()) {
        out.status = cudaErrorInvalidValue;
        return out;
      }

      int target_device = device_id >= 0 ? device_id : d_buffer.device_id;
      if (target_device < 0) {
        auto const status = cudaGetDevice(&target_device);
        if (status != cudaSuccess) {
          out.status = status;
          return out;
        }
      }
      if (auto const st = cudaGetDevice(&prev_device); st != cudaSuccess) {
        out.status = st;
        return out;
      }
      if (prev_device != target_device) {
        if (auto const st = cudaSetDevice(target_device); st != cudaSuccess) {
          out.status = st;
          return out;
        }
        switched = true;
      }

      auto const* device_src = d_buffer.data + (io_rng.offset - req_rng.offset);
      std::size_t copied     = 0;
      std::size_t remaining  = io_rng.size;

      cucascade::cuda::device_copy_batch batch;
      batch.reserve(host_buf.size());
      for (auto const& entry : host_buf) {
        if (remaining == 0) break;
        auto const bytes = std::min(entry.iov_len, remaining);
        if (bytes == 0) continue;
        batch.add(entry.iov_base, device_src + copied, bytes);
        copied += bytes;
        remaining -= bytes;
      }

      if (remaining != 0) {
        restore_dev();
        out.status = cudaErrorInvalidValue;
        return out;
      }
      out.attempted          = true;
      auto const copy_status = batch.enqueue(d_buffer.stream);
      if (copy_status != cudaSuccess) {
        restore_dev();
        out.status = copy_status;
        return out;
      }
      out.status = event == nullptr ? cudaSuccess : cudaEventRecord(event, d_buffer.stream.get());
      restore_dev();
      return out;
    } catch (...) {
      restore_dev();
      out.host_error = std::current_exception();
      if (!out.host_error) { out.host_error = detail::fallback_bad_alloc_ptr(); }
      return out;
    }
  }

  /**
   * @brief Copy the device source bytes of @p io_rng into host staging (writes).
   *
   * The mirror of @ref copy_async: @p io_rng must lie inside @c req_rng, and
   * @p host_buf receives its bytes in order.  The copies are enqueued on
   * @c d_buffer.stream, so they read the source after all work queued there
   * before this call; the optional @p event is recorded after the last copy.
   */
  [[nodiscard]] cudaError_t copy_to_host_async(range io_rng,
                                               std::span<iovec const> host_buf,
                                               cudaEvent_t event = nullptr) const noexcept
  {
    auto const r = copy_to_host_async_detailed(io_rng, host_buf, event);
    return r.host_error ? cudaErrorUnknown : r.status;
  }
};

/**
 * @brief Validate the write slices of one request.
 *
 * Every slice must be a non-empty write with exactly one non-null source: a
 * contiguous host buffer or a device buffer (never fragmented, never both).
 * Ranges must neither overflow nor exceed the largest @c off_t, and must not
 * overlap each other (any order is accepted).
 *
 * @return Total bytes over all slices.
 * @throws std::invalid_argument when a slice breaks one of the rules above.
 * @throws std::overflow_error when the total byte count overflows.
 */
[[nodiscard]] inline std::size_t validate_write_slices(std::span<prepared_io_slice const> slices)
{
  constexpr auto max_end = static_cast<std::size_t>(std::numeric_limits<off_t>::max());
  std::vector<range> ranges;
  ranges.reserve(slices.size());
  std::size_t total = 0;
  for (auto const& slice : slices) {
    if (!slice.is_write()) throw std::invalid_argument("write request holds a non-write slice");
    if (slice.size() == 0) throw std::invalid_argument("write slice is empty");
    if (slice.is_fragmented()) {
      throw std::invalid_argument("write slice source cannot be a cache buffer");
    }
    bool const host   = slice.is_contiguous();
    bool const device = slice.has_device_request();
    if (host == device) {
      throw std::invalid_argument("write slice needs exactly one host or device source");
    }
    if (host && std::get<std::uint8_t*>(slice.h_buffer.buffer) == nullptr) {
      throw std::invalid_argument("write slice source is null");
    }
    if (slice.size() > max_end || slice.offset() > max_end - slice.size()) {
      throw std::invalid_argument("write slice range exceeds the largest file offset");
    }
    if (slice.size() > std::numeric_limits<std::size_t>::max() - total) {
      throw std::overflow_error("write byte count overflow");
    }
    total += slice.size();
    ranges.push_back(slice.rng);
  }
  std::sort(ranges.begin(), ranges.end(), [](range const& lhs, range const& rhs) {
    return lhs.offset < rhs.offset;
  });
  for (std::size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i].offset < ranges[i - 1].end()) {
      throw std::invalid_argument("write slices overlap");
    }
  }
  return total;
}

/**
 * @brief Backend-neutral physical operation produced by a reactor worker.
 *
 * Reactor-specific transfer state may be retained through @ref staging_owner.
 * Every terminal path must call exactly one of finish_success/finish_error;
 * the cache callback runs before the final coordinator decrement.
 *
 * For a write (@c kind == io_op_kind::write) @ref io_rng is the exact file
 * range the operation wrote; @ref finish_success first raises the object's
 * size to its end (@c io_object::note_written), so a reactor reports a write
 * as successful only once every byte of @ref io_rng is in the file.
 */
struct io_op_request {
  std::shared_ptr<const io_object> obj;
  io_op_kind kind{io_op_kind::read};
  range io_rng;
  std::vector<iovec> iovecs;
  std::shared_ptr<void> staging_owner;
  std::unique_ptr<device_cpy_request> device_copy;
  std::shared_ptr<grouped_coordinator> coordinator;
  std::shared_ptr<prepared_io_completion> on_complete;
  std::vector<cache::cached_chunk*> completion_chunks;

  void finish_success() noexcept
  {
    if (_terminal.exchange(true, std::memory_order_acq_rel)) return;
    if (kind == io_op_kind::write && obj != nullptr) { obj->note_written(io_rng.end()); }
    if (on_complete != nullptr) { (*on_complete)(completion_chunks, true); }
    coordinator->on_complete();
  }

  void finish_error(grouped_coordinator::error_type const& error,
                    bool host_data_valid = false) noexcept
  {
    if (_terminal.exchange(true, std::memory_order_acq_rel)) return;
    if (on_complete != nullptr) { (*on_complete)(completion_chunks, host_data_valid); }
    coordinator->report_error(error);
  }

  [[nodiscard]] bool terminal() const noexcept { return _terminal.load(std::memory_order_acquire); }

 private:
  std::atomic<bool> _terminal{false};
};

}  // namespace cucascade::io
