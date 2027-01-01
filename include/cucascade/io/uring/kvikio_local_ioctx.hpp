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

#include <cucascade/io/io_context.hpp>
#include <cucascade/io/uring/config.hpp>
#include <cucascade/memory/lifetime_domain.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <vector>

namespace cucascade::memory {
class fixed_size_host_memory_resource;
}  // namespace cucascade::memory

namespace cucascade::io::uring {

/**
 * @brief Standalone read-only local file @c ioctx backed by KvikIO's private
 *        @c experimental::IoContext (`io_uring` transport).
 *
 * Serves host, pure-device, and dual-target (`HOST + DEVICE` cache-fill) reads
 * through KvikIO directly without allocating native @c uring_reactor instances.
 * Writes and flushes are explicitly unsupported (@ref supports_write is false).
 *
 * Preconditions:
 *  - Device reads target the GPU's primary CUDA context (`CUstream` must belong
 *    to that primary context; default streams are resolved to pooled named streams).
 *  - Dual-target (`HOST + DEVICE`) slices require CUDA page-locked host buffers
 *    (`PORTABLE` for cross-GPU access). Pageable host buffers on dual-target
 *    slices fail the device transfer with @c std::invalid_argument while keeping
 *    any already-read host bytes valid.
 *
 * Lifecycle:
 *  - Construct via @ref create so the custom deleter is always installed:
 *    dropping the last @c std::shared_ptr inside a KvikIO worker or synchronous
 *    inline completion callback defers teardown to the @ref memory::lifetime_domain
 *    joinable reaper thread (no self-join deadlock, no detached threads, zero
 *    heap allocations in the deleter).
 *  - Single-lifecycle: @ref shutdown permanently closes admission and drains
 *    in-flight I/O; calling @ref start afterwards throws @c std::logic_error.
 */
class kvikio_local_ioctx final : public ioctx {
 public:
  /// One GPU's reactor placement and pinned HOST staging source.
  struct device_group {
    int device{-1};  ///< CUDA device ordinal (>= 0)
    /// Candidate NUMA CPUs; intersected with the process affinity mask before
    /// being passed to KvikIO (empty intersection leaves workers unpinned).
    std::vector<int> cpus;
    /// Pinned portable HOST memory resource for this GPU's staging blocks.
    cucascade::memory::fixed_size_host_memory_resource* staging_mr{nullptr};
  };

  /// Create a 0-GPU host-only context (no CUDA calls, no external staging blocks).
  /// @p host_mr may be null for pure host-only operation; when non-null, its block
  /// size is reported by @ref staging_block_size so @c fs_cache may attach.
  [[nodiscard]] static std::shared_ptr<kvikio_local_ioctx> create(
    std::size_t n_reactors,
    config const& cfg,
    cucascade::memory::fixed_size_host_memory_resource* host_mr = nullptr,
    cucascade::memory::lifetime_domain* domain                  = nullptr);

  /// Create a per-GPU NUMA-local context borrowing external portable HOST blocks
  /// from each group's @c staging_mr (0 write reactors, @p readers_per_group read
  /// reactors per group).
  ///
  /// Lifetime domain invariant:
  ///  - All managed resources must belong to the same manager. Its lifetime domain
  ///    is inferred only when every resource is managed. An explicit @p domain
  ///    must match the manager's domain.
  ///  - Any standalone @c staging_mr requires an explicit @p domain, even in a
  ///    mixed group list. Drain it before destroying the standalone resource.
  ///  - Violations and @c &memory::lifetime_domain::fallback() throw
  ///    @c std::invalid_argument before any blocks are borrowed.
  [[nodiscard]] static std::shared_ptr<kvikio_local_ioctx> create(
    std::vector<device_group> const& groups,
    std::size_t readers_per_group,
    config const& cfg,
    cucascade::memory::lifetime_domain* domain = nullptr);

  ~kvikio_local_ioctx() override;

  kvikio_local_ioctx(kvikio_local_ioctx const&)            = delete;
  kvikio_local_ioctx& operator=(kvikio_local_ioctx const&) = delete;

  [[nodiscard]] io_context_type type() const noexcept override { return io_context_type::uring; }

  void start() override;
  void shutdown() noexcept override;

  [[nodiscard]] bool supports(std::string_view path) const noexcept override;
  [[nodiscard]] bool supports_device_read() const noexcept override { return _has_device_staging; }
  [[nodiscard]] bool supports_host_to_device_read() const noexcept override
  {
    return _has_device_staging;
  }
  [[nodiscard]] bool supports_vector_host_read() const noexcept override { return true; }
  [[nodiscard]] bool supports_device_range_read() const noexcept override
  {
    return _has_device_staging;
  }
  [[nodiscard]] bool supports_write() const noexcept override { return false; }
  [[nodiscard]] bool supports_device_write() const noexcept override { return false; }
  [[nodiscard]] bool prefers_bulk_io() const noexcept override { return false; }

  [[nodiscard]] std::size_t min_alignment_requirement() const noexcept override
  {
    return _config.min_alignment_requirement();
  }
  [[nodiscard]] std::size_t merge_gap_size() const noexcept override
  {
    return _config.merge_gap_size();
  }
  [[nodiscard]] std::size_t n_max_concurrent_scans() const noexcept override
  {
    return _config.n_max_concurrent_scans;
  }
  [[nodiscard]] std::size_t staging_block_size() const noexcept override
  {
    return _staging_block_size;
  }

  /// Total pinned host staging bytes currently held by the underlying KvikIO context
  /// (0 for a 0-GPU host-only context).
  [[nodiscard]] std::size_t host_staging_bytes() const noexcept override;

  [[nodiscard]] host_staging_stats staging_stats() const noexcept override;
  bool reclaim_idle_staging() noexcept override;
  void set_staging_pressure_threshold(double fraction) noexcept override;

  [[nodiscard]] std::vector<byte_range> align_and_coalesce(
    std::span<byte_range const> ranges,
    std::optional<std::size_t> alignment = std::nullopt) const noexcept override;

  std::size_t host_read_io(io_object const& obj,
                           std::size_t offset,
                           std::size_t size,
                           std::uint8_t* dst) override;

  [[nodiscard]] bytes_sender mixed_readv_async_io(
    io_object const& obj, std::vector<prepared_io_slice>&& slices) noexcept override;

 protected:
  [[nodiscard]] bool supports_deferred_destroy() const noexcept override { return true; }
  std::shared_ptr<io_object> create_io_object(std::string path) override;
  void validate_read_admission(io_object const& obj) const override;
  [[nodiscard]] bool host_read_io_records_failure() const noexcept override { return true; }

 private:
  struct impl;

  struct destroy_node : cucascade::memory::deferred_destroy_node {
    kvikio_local_ioctx* self{nullptr};
  };

  struct close_node : cucascade::memory::deferred_destroy_node {
    kvikio_local_ioctx* self{nullptr};
    std::shared_ptr<ioctx> keepalive;
  };

  struct passkey {
    explicit passkey() = default;
  };

  kvikio_local_ioctx(passkey,
                     config const& cfg,
                     std::size_t staging_block_size,
                     bool has_device_staging,
                     cucascade::memory::lifetime_domain* domain,
                     std::unique_ptr<impl> pimpl);

  static void custom_delete(kvikio_local_ioctx* ptr) noexcept;

  enum class lifecycle_state : std::uint8_t { constructed, running, closed };

  config _config{};
  std::size_t _staging_block_size{0};
  bool _has_device_staging{false};
  cucascade::memory::lifetime_domain* _lifetime_domain{nullptr};
  destroy_node _destroy_node{};
  close_node _close_node{};
  std::atomic<bool> _close_enqueued{false};

  mutable std::shared_mutex _lifecycle_mtx;
  lifecycle_state _state{lifecycle_state::constructed};
  std::atomic<bool> _closed{false};
  std::unique_ptr<impl> _impl;
};

}  // namespace cucascade::io::uring
