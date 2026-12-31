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

#pragma once

#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <system_error>

namespace cucascade::io {

/// Logical role of an @c ioctx for non-overlapping byte attribution.
enum class io_attribution_role : std::uint8_t {
  none = 0,
  scan_native,
  scan_kvikio,
  disk_spill,
};

[[nodiscard]] constexpr char const* to_string(io_attribution_role role) noexcept
{
  switch (role) {
    case io_attribution_role::none: return "none";
    case io_attribution_role::scan_native: return "scan_native";
    case io_attribution_role::scan_kvikio: return "scan_kvikio";
    case io_attribution_role::disk_spill: return "disk_spill";
  }
  return "none";
}

/// Point-in-time snapshot of non-overlapping logical I/O attribution counters.
///
/// Conservation invariant for each scan provider (@c scan_native / @c scan_kvikio):
///   @c scan_backend_bytes() == demand_host_bytes + prefetch_bytes
///                            + demand_device_bytes + dual_target_bytes
///
/// @c cache_hit_bytes, @c disk_spill_read_bytes and @c disk_spill_write_bytes are
/// independent of @c scan_backend_bytes() and never folded into the scan denominator.
struct io_attribution_snapshot {
  std::uint64_t demand_host_bytes{0};
  std::uint64_t prefetch_bytes{0};
  std::uint64_t demand_device_bytes{0};
  std::uint64_t dual_target_bytes{0};
  std::uint64_t cache_hit_bytes{0};
  std::uint64_t disk_spill_read_bytes{0};
  std::uint64_t disk_spill_write_bytes{0};
  std::uint64_t error_count{0};
  std::uint64_t canceled_count{0};
  std::uint64_t host_read_io_calls{0};
  std::uint64_t host_read_io_bytes{0};
  std::uint64_t host_read_io_ns{0};
  std::uint64_t dual_target_merged_slices{0};
  std::uint64_t dual_target_strict_subrange_slices{0};

  [[nodiscard]] constexpr std::uint64_t scan_backend_bytes() const noexcept
  {
    return demand_host_bytes + prefetch_bytes + demand_device_bytes + dual_target_bytes;
  }

  [[nodiscard]] constexpr io_attribution_snapshot operator-(
    io_attribution_snapshot const& rhs) const noexcept
  {
    return io_attribution_snapshot{
      .demand_host_bytes         = demand_host_bytes - rhs.demand_host_bytes,
      .prefetch_bytes            = prefetch_bytes - rhs.prefetch_bytes,
      .demand_device_bytes       = demand_device_bytes - rhs.demand_device_bytes,
      .dual_target_bytes         = dual_target_bytes - rhs.dual_target_bytes,
      .cache_hit_bytes           = cache_hit_bytes - rhs.cache_hit_bytes,
      .disk_spill_read_bytes     = disk_spill_read_bytes - rhs.disk_spill_read_bytes,
      .disk_spill_write_bytes    = disk_spill_write_bytes - rhs.disk_spill_write_bytes,
      .error_count               = error_count - rhs.error_count,
      .canceled_count            = canceled_count - rhs.canceled_count,
      .host_read_io_calls        = host_read_io_calls - rhs.host_read_io_calls,
      .host_read_io_bytes        = host_read_io_bytes - rhs.host_read_io_bytes,
      .host_read_io_ns           = host_read_io_ns - rhs.host_read_io_ns,
      .dual_target_merged_slices = dual_target_merged_slices - rhs.dual_target_merged_slices,
      .dual_target_strict_subrange_slices =
        dual_target_strict_subrange_slices - rhs.dual_target_strict_subrange_slices,
    };
  }
};

/// Lock-free atomic attribution ledger owned by each @c ioctx and aggregated per role.
class io_attribution_ledger {
 public:
  void record_scan_success(std::uint64_t demand_host,
                           std::uint64_t prefetch,
                           std::uint64_t demand_device,
                           std::uint64_t dual_target,
                           std::uint64_t dual_merged          = 0,
                           std::uint64_t dual_strict_subrange = 0) noexcept
  {
    if (demand_host != 0) _demand_host_bytes.fetch_add(demand_host, std::memory_order_relaxed);
    if (prefetch != 0) _prefetch_bytes.fetch_add(prefetch, std::memory_order_relaxed);
    if (demand_device != 0) {
      _demand_device_bytes.fetch_add(demand_device, std::memory_order_relaxed);
    }
    if (dual_target != 0) _dual_target_bytes.fetch_add(dual_target, std::memory_order_relaxed);
    if (dual_merged != 0) {
      _dual_target_merged_slices.fetch_add(dual_merged, std::memory_order_relaxed);
    }
    if (dual_strict_subrange != 0) {
      _dual_target_strict_subrange_slices.fetch_add(dual_strict_subrange,
                                                    std::memory_order_relaxed);
    }
  }

  void record_cache_hit(std::uint64_t bytes) noexcept
  {
    if (bytes != 0) _cache_hit_bytes.fetch_add(bytes, std::memory_order_relaxed);
  }

  void record_disk_spill_read(std::uint64_t bytes) noexcept
  {
    if (bytes != 0) _disk_spill_read_bytes.fetch_add(bytes, std::memory_order_relaxed);
  }

  void record_disk_spill_write(std::uint64_t bytes) noexcept
  {
    if (bytes != 0) _disk_spill_write_bytes.fetch_add(bytes, std::memory_order_relaxed);
  }

  void record_host_read_io(std::uint64_t bytes, std::uint64_t elapsed_ns) noexcept
  {
    _host_read_io_calls.fetch_add(1, std::memory_order_relaxed);
    if (bytes != 0) _host_read_io_bytes.fetch_add(bytes, std::memory_order_relaxed);
    if (elapsed_ns != 0) _host_read_io_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
  }

  void record_error() noexcept { _error_count.fetch_add(1, std::memory_order_relaxed); }

  void record_canceled() noexcept { _canceled_count.fetch_add(1, std::memory_order_relaxed); }

  [[nodiscard]] io_attribution_snapshot snapshot() const noexcept
  {
    return io_attribution_snapshot{
      .demand_host_bytes         = _demand_host_bytes.load(std::memory_order_relaxed),
      .prefetch_bytes            = _prefetch_bytes.load(std::memory_order_relaxed),
      .demand_device_bytes       = _demand_device_bytes.load(std::memory_order_relaxed),
      .dual_target_bytes         = _dual_target_bytes.load(std::memory_order_relaxed),
      .cache_hit_bytes           = _cache_hit_bytes.load(std::memory_order_relaxed),
      .disk_spill_read_bytes     = _disk_spill_read_bytes.load(std::memory_order_relaxed),
      .disk_spill_write_bytes    = _disk_spill_write_bytes.load(std::memory_order_relaxed),
      .error_count               = _error_count.load(std::memory_order_relaxed),
      .canceled_count            = _canceled_count.load(std::memory_order_relaxed),
      .host_read_io_calls        = _host_read_io_calls.load(std::memory_order_relaxed),
      .host_read_io_bytes        = _host_read_io_bytes.load(std::memory_order_relaxed),
      .host_read_io_ns           = _host_read_io_ns.load(std::memory_order_relaxed),
      .dual_target_merged_slices = _dual_target_merged_slices.load(std::memory_order_relaxed),
      .dual_target_strict_subrange_slices =
        _dual_target_strict_subrange_slices.load(std::memory_order_relaxed),
    };
  }

  void reset() noexcept
  {
    _demand_host_bytes.store(0, std::memory_order_relaxed);
    _prefetch_bytes.store(0, std::memory_order_relaxed);
    _demand_device_bytes.store(0, std::memory_order_relaxed);
    _dual_target_bytes.store(0, std::memory_order_relaxed);
    _cache_hit_bytes.store(0, std::memory_order_relaxed);
    _disk_spill_read_bytes.store(0, std::memory_order_relaxed);
    _disk_spill_write_bytes.store(0, std::memory_order_relaxed);
    _error_count.store(0, std::memory_order_relaxed);
    _canceled_count.store(0, std::memory_order_relaxed);
    _host_read_io_calls.store(0, std::memory_order_relaxed);
    _host_read_io_bytes.store(0, std::memory_order_relaxed);
    _host_read_io_ns.store(0, std::memory_order_relaxed);
    _dual_target_merged_slices.store(0, std::memory_order_relaxed);
    _dual_target_strict_subrange_slices.store(0, std::memory_order_relaxed);
  }

 private:
  std::atomic<std::uint64_t> _demand_host_bytes{0};
  std::atomic<std::uint64_t> _prefetch_bytes{0};
  std::atomic<std::uint64_t> _demand_device_bytes{0};
  std::atomic<std::uint64_t> _dual_target_bytes{0};
  std::atomic<std::uint64_t> _cache_hit_bytes{0};
  std::atomic<std::uint64_t> _disk_spill_read_bytes{0};
  std::atomic<std::uint64_t> _disk_spill_write_bytes{0};
  std::atomic<std::uint64_t> _error_count{0};
  std::atomic<std::uint64_t> _canceled_count{0};
  std::atomic<std::uint64_t> _host_read_io_calls{0};
  std::atomic<std::uint64_t> _host_read_io_bytes{0};
  std::atomic<std::uint64_t> _host_read_io_ns{0};
  std::atomic<std::uint64_t> _dual_target_merged_slices{0};
  std::atomic<std::uint64_t> _dual_target_strict_subrange_slices{0};
};

/// Process-wide attribution ledger per role (defined in io_context.cpp so a single
/// instance is shared across static/shared library boundaries).
[[nodiscard]] io_attribution_ledger& global_attribution_ledger(io_attribution_role role) noexcept;

/// Snapshot of the process-wide ledger for @p role.
[[nodiscard]] io_attribution_snapshot global_attribution_snapshot(
  io_attribution_role role) noexcept;

/// Deferred terminal attribution record committed once when an async I/O request settles.
struct io_attribution_commit {
  std::shared_ptr<io_attribution_ledger> ledger;
  io_attribution_role role{io_attribution_role::none};
  bool is_write{false};
  std::uint64_t demand_host_bytes{0};
  std::uint64_t prefetch_bytes{0};
  std::uint64_t demand_device_bytes{0};
  std::uint64_t dual_target_bytes{0};
  std::uint64_t dual_merged_slices{0};
  std::uint64_t dual_strict_subrange_slices{0};
  std::uint64_t write_bytes{0};

  [[nodiscard]] bool active() const noexcept { return ledger != nullptr; }

  void commit_success() const noexcept
  {
    if (!active()) { return; }
    auto apply = [&](io_attribution_ledger& target) noexcept {
      if (role == io_attribution_role::disk_spill) {
        if (is_write) {
          target.record_disk_spill_write(write_bytes);
        } else {
          target.record_disk_spill_read(demand_host_bytes + prefetch_bytes + demand_device_bytes +
                                        dual_target_bytes);
        }
      } else if (!is_write) {
        target.record_scan_success(demand_host_bytes,
                                   prefetch_bytes,
                                   demand_device_bytes,
                                   dual_target_bytes,
                                   dual_merged_slices,
                                   dual_strict_subrange_slices);
      }
    };
    apply(*ledger);
    if (role != io_attribution_role::none) { apply(global_attribution_ledger(role)); }
  }

  void commit_failure_category(bool canceled) const noexcept
  {
    if (!active()) { return; }
    auto apply = [&](io_attribution_ledger& target) noexcept {
      if (canceled) {
        target.record_canceled();
      } else {
        target.record_error();
      }
    };
    apply(*ledger);
    if (role != io_attribution_role::none) { apply(global_attribution_ledger(role)); }
  }

  void commit_failure(std::exception_ptr const& error) const noexcept
  {
    if (!active()) { return; }
    bool canceled = false;
    if (error != nullptr) {
      try {
        std::rethrow_exception(error);
      } catch (std::system_error const& e) {
        canceled = (e.code() == std::errc::operation_canceled);
      } catch (...) {
      }
    }
    commit_failure_category(canceled);
  }
};

}  // namespace cucascade::io
