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

#include <cucascade/exec/invocable.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/object_store_config.hpp>
#include <cucascade/io/rest/config.hpp>
#include <cucascade/io/rest/footer_types.hpp>
#include <cucascade/io/rest/rest_reactor.hpp>
#include <cucascade/io/rest/s3/list_parser.hpp>
#include <cucascade/memory/lifetime_domain.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace cucascade::memory {
class fixed_size_host_memory_resource;
}  // namespace cucascade::memory

namespace cucascade::io::rest {

/**
 * @brief Read-only HTTP/1.1 + S3 io_uring @c ioctx backed by KvikIO's
 *        @c kvikio::experimental::IoContext.
 *
 * Public header is intentionally KvikIO-free; KvikIO's headers are isolated
 * inside @c src/io/rest/kvikio_rest_ioctx.cpp (compiled with the private
 * @c cucascade_kvikio namespace).
 *
 * Lazy dynamic staging & thread startup: @ref create validates configuration and
 * credentials without borrowing pinned host staging blocks or starting reactor
 * threads (@ref host_staging_bytes returns 0 until @ref start).  Calling
 * @ref start injects a per-context dynamic staging allocator backed by @p host_mr
 * (initial borrow of @c staging_budget_bytes / block_size blocks per reactor,
 * default 64 MiB/reactor when @p host_mr is non-null) and launches KvikIO's HTTP
 * reactor pool.  Pure host reads and dual-target (@c fs_cache) reads consume zero
 * staging; pure-device reads recycle per-reactor caches, borrow net deficits
 * across peers or from @p host_mr on demand, and return all idle blocks back to
 * @p host_mr after per-reactor idle timeout while retaining connections.
 *
 * The KvikIO backend applies kTLS receive placement to all phases and remembers a
 * low-MTU fallback per origin for 60 s, clearing it on a successful jumbo probe.
 */
class kvikio_rest_ioctx final : public ioctx {
  struct passkey {
    explicit passkey() = default;
  };

 public:
  /// Create a read-only KvikIO HTTP/S3 @c ioctx (parked until @ref start).
  ///
  /// @param n_reactors   Total HTTP reactor count (0 = auto-size from egress NIC IRQs).
  /// @param cfg          REST reactor / TLS / staging configuration.
  /// @param object_store S3 endpoint/region/credentials (all empty for direct http(s):// only).
  /// @param host_mr      Optional portable CUDA-pinned HOST resource with 4 KiB-aligned blocks
  ///                     of a multiple of 4 KiB. Use set_host_portability(true) even with one GPU
  ///                     (nullptr = 0-GPU host-only context with zero CUDA calls).
  /// @param domain       Lifetime domain owning @p host_mr's memory manager (inferred from
  ///                     @p host_mr when null; required for standalone @p host_mr). The resource
  ///                     and domain must outlive the context and deferred cleanup.
  [[nodiscard]] static std::shared_ptr<kvikio_rest_ioctx> create(
    std::size_t n_reactors,
    config const& cfg,
    object_store_config const& object_store,
    cucascade::memory::fixed_size_host_memory_resource* host_mr = nullptr,
    cucascade::memory::lifetime_domain* domain                  = nullptr);

  /// Initial pinned host staging bytes that @ref start plans to borrow for a
  /// context constructed with (@p n_reactors, @p cfg, @p host_mr).  Returns 0
  /// when @p host_mr is null.  Dynamic staging may grow above or reclaim below
  /// this initial amount down to 0 after start.  Does not borrow blocks or start threads.
  [[nodiscard]] static std::size_t planned_host_staging_bytes(
    std::size_t n_reactors,
    config const& cfg,
    cucascade::memory::fixed_size_host_memory_resource const* host_mr);

  /// Read the same HOST staging count after the context leaves a routing table,
  /// including while deferred destruction is pending. Does not own the context
  /// or its allocator. Empty, non-KvikIO and host-only contexts read as zero.
  class staging_usage {
   public:
    staging_usage() noexcept = default;
    explicit staging_usage(ioctx const& context) noexcept;
    [[nodiscard]] std::size_t bytes() const noexcept;

   private:
    std::weak_ptr<void const> _allocator;
  };

  /// Register once before start on a KvikIO REST context with external HOST staging.
  /// A failed start leaves the registration intact for a retry. After a successful start,
  /// notify once when the context finishes tearing down and all blocks have been returned,
  /// including deferred teardown (not fired on runtime idle reclaim to 0 while the context
  /// stays alive).  The observer must not re-enter the context or hold a reference to it.
  /// Throws for an incompatible context, a disabled backend or duplicate/late registration.
  static void on_staging_release(ioctx& context, exec::invocable<void() noexcept> observer);

  kvikio_rest_ioctx(passkey,
                    std::size_t n_reactors,
                    config const& cfg,
                    object_store_config const& object_store,
                    cucascade::memory::fixed_size_host_memory_resource* host_mr,
                    std::size_t staging_block_size,
                    cucascade::memory::lifetime_domain* domain,
                    bool has_authorizer);

  ~kvikio_rest_ioctx() override;

  kvikio_rest_ioctx(kvikio_rest_ioctx const&)            = delete;
  kvikio_rest_ioctx& operator=(kvikio_rest_ioctx const&) = delete;

  void start() override;
  void shutdown() noexcept override;

  [[nodiscard]] io_context_type type() const noexcept override { return io_context_type::restful; }

  [[nodiscard]] bool supports(std::string_view path) const noexcept override;

  [[nodiscard]] bool supports_device_read() const noexcept override { return _host_mr != nullptr; }
  [[nodiscard]] bool supports_host_to_device_read() const noexcept override
  {
    return _host_mr != nullptr;
  }
  [[nodiscard]] bool supports_vector_host_read() const noexcept override { return true; }
  [[nodiscard]] bool supports_device_range_read() const noexcept override
  {
    return _host_mr != nullptr;
  }
  [[nodiscard]] bool supports_write() const noexcept override { return false; }
  [[nodiscard]] bool supports_device_write() const noexcept override { return false; }
  [[nodiscard]] bool prefers_bulk_io() const noexcept override { return true; }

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

  /// Total pinned host staging bytes currently held by this context (0 until @ref start).
  [[nodiscard]] std::size_t host_staging_bytes() const noexcept override;

  [[nodiscard]] host_staging_stats staging_stats() const noexcept override;
  bool reclaim_idle_staging() noexcept override;
  void set_staging_pressure_threshold(double fraction) noexcept override;

  /// Cumulative transport counters aggregated across all KvikIO HTTP reactors.
  [[nodiscard]] transport_stats stats() const noexcept;

  [[nodiscard]] std::vector<byte_range> align_and_coalesce(
    std::span<byte_range const> ranges,
    std::optional<std::size_t> alignment = std::nullopt) const noexcept override;

  /// Warm idle slots, refreshing aging connections at half the idle cutoff. The same
  /// bucket is throttled for half the cutoff, or 60 s when aging is disabled.
  void warmup(std::string_view bucket_url) noexcept override;

  void list_objects_paged(std::string_view bucket,
                          std::string_view prefix,
                          std::size_t page_size,
                          std::function<bool(s3::list_objects_v2_page const&)> const& sink,
                          std::optional<std::size_t> max_scanned = std::nullopt) override;

  [[nodiscard]] std::vector<s3::list_entry> list_objects(
    std::string_view bucket,
    std::string_view prefix,
    std::size_t page_size               = 1000,
    std::optional<std::size_t> max_keys = std::nullopt) override;

  [[nodiscard]] std::size_t list_max_matches() const override;

  void resolve_footer_objects(std::span<std::string const> paths,
                              std::function<void(footer_resolve_result)> const& on_result,
                              std::stop_token stop = {}) override;

  [[nodiscard]] std::size_t footer_stash_reserved_bytes() const noexcept override;
  [[nodiscard]] std::size_t footer_stash_reserved_peak_bytes() const noexcept override;

  std::size_t host_read_io(io_object const& obj,
                           std::size_t offset,
                           std::size_t size,
                           std::uint8_t* dst) override;

  [[nodiscard]] bytes_sender mixed_readv_async_io(
    io_object const& obj, std::vector<prepared_io_slice>&& slices) noexcept override;

 protected:
  [[nodiscard]] bool supports_deferred_destroy() const noexcept override { return true; }
  std::shared_ptr<io_object> create_io_object(std::string path) override;
  std::shared_ptr<io_object> create_io_object(std::string path, open_hint hint) override;
  std::shared_ptr<io_object> create_io_object(std::string path, std::uint64_t known_size) override;
  void validate_read_admission(io_object const& obj) const override;
  [[nodiscard]] bool host_read_io_records_failure() const noexcept override { return true; }

 private:
  struct impl;

  enum class lifecycle_state : std::uint8_t { constructed, running, closed };

  struct destroy_node : cucascade::memory::deferred_destroy_node {
    kvikio_rest_ioctx* self{nullptr};
  };

  struct close_node : cucascade::memory::deferred_destroy_node {
    kvikio_rest_ioctx* self{nullptr};
    std::shared_ptr<ioctx> keepalive;
  };

  static void custom_delete(kvikio_rest_ioctx* ptr) noexcept;

  std::size_t _n_reactors{0};
  config _config;
  object_store_config _object_store;
  cucascade::memory::fixed_size_host_memory_resource* _host_mr{nullptr};
  std::size_t _staging_block_size{0};
  cucascade::memory::lifetime_domain* _lifetime_domain{nullptr};
  bool _has_authorizer{false};

  mutable std::shared_mutex _lifecycle_mtx;
  lifecycle_state _state{lifecycle_state::constructed};
  std::atomic<bool> _closed{false};
  std::atomic<bool> _close_enqueued{false};
  std::atomic<std::size_t> _effective_reactors{0};
  mutable std::atomic<std::uint64_t> _pure_device_batches{0};
  mutable std::atomic<bool> _staging_wait_warned{false};

  destroy_node _destroy_node;
  close_node _close_node;
  std::unique_ptr<impl> _impl;
};

}  // namespace cucascade::io::rest
