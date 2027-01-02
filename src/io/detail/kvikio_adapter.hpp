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

// Internal header included ONLY by translation units compiled with
// -Dkvikio=cucascade_kvikio (src/io/detail/kvikio_adapter.cpp,
// src/io/uring/kvikio_local_ioctx.cpp, src/io/rest/kvikio_rest_ioctx.cpp).
// Hidden visibility keeps every private KvikIO symbol out of libcucascade_io.so.

#include <cucascade/io/io_context.hpp>
#include <cucascade/io/io_sender.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/lifetime_domain.hpp>

#include <kvikio/shim/utils.hpp>
#undef KVIKIO_EXPORT
#define KVIKIO_EXPORT KVIKIO_HIDDEN
#include <kvikio/experimental/io_context.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cucascade::io::detail::kvikio_adapter {

/// Submission-scope tracker so @c shutdown() waits for in-flight synchronous
/// validation / sender-start intervals before invoking @c kx::IoContext::close().
/// Pure STL with inline-only methods; declared at default visibility so public
/// pimpl structs can embed it without `-Wattributes` diagnostics.
struct submission_tracker {
  std::atomic<std::size_t> submitting{0};

  struct scope {
    submission_tracker* owner{nullptr};

    scope() noexcept = default;
    explicit scope(submission_tracker* tracker) noexcept : owner(tracker) {}
    scope(scope const&)            = delete;
    scope& operator=(scope const&) = delete;
    scope(scope&& other) noexcept : owner(other.owner) { other.owner = nullptr; }
    scope& operator=(scope&& other) noexcept
    {
      if (this != &other) {
        release();
        owner       = other.owner;
        other.owner = nullptr;
      }
      return *this;
    }

    ~scope() noexcept { release(); }

    void release() noexcept
    {
      if (owner != nullptr) {
        auto* t = owner;
        owner   = nullptr;
        if (t->submitting.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          t->submitting.notify_all();
        }
      }
    }
  };

  void wait_idle() const noexcept
  {
    for (auto n = submitting.load(std::memory_order_acquire); n != 0;
         n      = submitting.load(std::memory_order_acquire)) {
      submitting.wait(n, std::memory_order_acquire);
    }
  }
};

}  // namespace cucascade::io::detail::kvikio_adapter

#pragma GCC visibility push(hidden)

namespace cucascade::io::detail::kvikio_adapter {

namespace kx = kvikio::experimental;

/// Install the one-time bridge from KvikIO's private logger to CUCASCADE_LOG_*.
void forward_kvikio_logs(char const* caller_tag) noexcept;

/// Build a `std::system_error(operation_canceled)` exception_ptr without throwing.
[[nodiscard]] std::exception_ptr make_canceled_ptr(char const* what) noexcept;

/// Convert a CUDA driver CUresult into the corresponding CUDA runtime cudaError_t.
[[nodiscard]] cudaError_t cu_result_to_cuda_error(CUresult code) noexcept;

/// Translate KvikIO exceptions (NotImplementedError, ObjectChangedError,
/// CredentialError, CudaError, closed-context std::logic_error) into cuCascade
/// exception types.
[[nodiscard]] std::exception_ptr translate_exception(std::exception_ptr ep,
                                                     bool context_closed,
                                                     char const* caller_tag,
                                                     bool* closed_rejection = nullptr) noexcept;

/// Intersect a candidate CPU list with the calling process's affinity mask.
[[nodiscard]] std::vector<int> intersect_with_process_affinity(std::vector<int> const& requested,
                                                               char const* caller_tag);

[[nodiscard]] kx::IoPriority to_kvikio_priority(io_priority priority) noexcept;

[[nodiscard]] int current_cuda_device(char const* caller_tag);

/// Domain binding for @c dynamic_host_staging_allocator mapping one KvikIO
/// (transport, device_id) staging domain to its backing cuCascade HOST pool.
struct dynamic_staging_domain_binding {
  kx::HostStagingTransportKind transport{kx::HostStagingTransportKind::LOCAL};
  int device_id{-1};
  cucascade::memory::fixed_size_host_memory_resource* mr{nullptr};
  std::size_t block_bytes{0};
  std::size_t initial_blocks_per_reactor{0};
};

/// Per-IoContext dynamic pinned HOST staging allocator backed directly by
/// cuCascade's @c fixed_size_host_memory_resource.
///
/// The destructor is intentionally trivial and never invokes callbacks or touches
/// external resources, so non-owning weak readers (e.g. Sirius routing accounting)
/// can safely read @c held_bytes() under external locks without risk of teardown
/// deadlocks or use-after-free. Source-pool lifetime and terminal notifications
/// are owned by the enclosing ioctx / @c lifetime_domain borrow.
class dynamic_host_staging_allocator final : public kx::HostStagingAllocator {
 public:
  explicit dynamic_host_staging_allocator(std::vector<dynamic_staging_domain_binding> bindings);
  ~dynamic_host_staging_allocator() noexcept override = default;

  [[nodiscard]] kx::HostStagingDomainPlan plan_domain(
    kx::HostStagingDomainSpec const& domain) const override;

  [[nodiscard]] kx::HostStagingAllocResult allocate_blocks(
    kx::HostStagingDomainSpec const& domain, std::span<void*> out_blocks) noexcept override;

  void return_blocks(kx::HostStagingDomainSpec const& domain,
                     std::span<void* const> blocks) noexcept override;

  [[nodiscard]] std::chrono::milliseconds idle_reclaim_timeout() const noexcept override;

  [[nodiscard]] bool should_reclaim_idle(
    kx::HostStagingDomainSpec const& domain) const noexcept override;

  [[nodiscard]] std::chrono::milliseconds pressure_idle_reclaim_timeout() const noexcept override;

  void set_pressure_threshold_fraction(double fraction) noexcept;

 private:
  [[nodiscard]] dynamic_staging_domain_binding const* find_binding(
    kx::HostStagingDomainSpec const& domain) const noexcept;

  std::vector<dynamic_staging_domain_binding> _bindings;
  std::atomic<double> _pressure_threshold_fraction{0.75};
};

[[nodiscard]] host_staging_stats to_cucascade_staging_stats(
  kx::HostStagingStats const& src) noexcept;

/// Internal test-hook controls for dynamic staging counters and idle timeout.
void set_staging_idle_timeout_override_ms(std::int64_t ms) noexcept;
[[nodiscard]] std::int64_t staging_idle_timeout_override_ms() noexcept;
[[nodiscard]] std::uint64_t staging_alloc_call_count() noexcept;
[[nodiscard]] std::uint64_t staging_return_call_count() noexcept;
void reset_staging_counters() noexcept;

/// Read-only local or remote io_object backed directly by @c kx::IoObject.
class kvikio_io_object final : public io_object {
 public:
  kvikio_io_object(std::string path, kx::IoObject handle, ioctx const* owner, bool is_remote);

  [[nodiscard]] std::string const& raw_file_cache_id() const noexcept override { return _cache_id; }
  [[nodiscard]] std::string const& object_path() const noexcept override { return _path; }
  [[nodiscard]] std::size_t size() const noexcept override { return _size; }
  [[nodiscard]] bool writable() const noexcept override { return false; }

  [[nodiscard]] std::string_view validation_tag() const noexcept override
  {
    if (_is_remote) { return _etag; }
    return _has_strong_identity ? std::string_view{_identity.version} : std::string_view{};
  }
  [[nodiscard]] bool validation_tag_is_strong() const noexcept override
  {
    return _has_strong_identity;
  }

  [[nodiscard]] object_identity identity() const override
  {
    if (!_is_remote && _has_strong_identity) { return _identity; }
    return io_object::identity();
  }

  [[nodiscard]] bool host_read_is_local(std::size_t offset,
                                        std::size_t size) const noexcept override
  {
    return _handle.host_read_is_local(offset, size);
  }

  [[nodiscard]] std::size_t retained_bytes() const noexcept override
  {
    return _handle.retained_bytes();
  }

  [[nodiscard]] kx::IoObject const& handle() const noexcept { return _handle; }

  [[nodiscard]] bool owned_by(ioctx const& ctx) const noexcept
  {
    auto const owner = ctx.weak_from_this();
    return !owner.owner_before(_owner) && !_owner.owner_before(owner);
  }

 private:
  std::string _path;
  std::string _cache_id;
  kx::IoObject _handle;
  std::size_t _size{0};
  std::weak_ptr<ioctx const> _owner;
  bool _is_remote{false};
  std::string _etag;
  object_identity _identity{};
  bool _has_strong_identity{false};
};

/// Verify @p object is a @c kvikio_io_object opened by @p expected_owner.
[[nodiscard]] kvikio_io_object const& as_kvikio_object(io_object const& object,
                                                       ioctx const* expected_owner,
                                                       char const* caller_tag);

/// Provider lifecycle admission gate evaluated lazily inside @c batch_job::start().
struct lifecycle_gate {
  void* provider{nullptr};
  /// Acquires a @c submission_tracker::scope and returns the active @c kx::IoContext
  /// under the provider's lifecycle lock. Returns nullptr when rejected, setting
  /// either @p out_closed or @p out_not_started.
  std::shared_ptr<kx::IoContext> (*acquire)(void* provider,
                                            submission_tracker::scope& out_scope,
                                            bool& out_closed,
                                            bool& out_not_started) noexcept {nullptr};
  /// Optional post-acquire hook (e.g. REST staging contention telemetry).
  void (*on_started)(void* provider, kx::IoContext const& ctx, bool has_pure_device) noexcept {
    nullptr};
};

/// Prepare the failed inline error sender (0 heap allocations) and roll back
/// every unsubmitted slice's completion callback.
[[nodiscard]] bytes_sender reject_mixed_readv(std::vector<prepared_io_slice>& pending,
                                              std::exception_ptr error,
                                              bool is_canceled = false) noexcept;

/// Shared synchronous host read through @p kx_ctx.
/// Caller has already verified lifecycle state and obtained a live @p kx_ctx.
[[nodiscard]] std::size_t run_host_read(ioctx const& owner,
                                        std::shared_ptr<kx::IoContext> const& kx_ctx,
                                        std::atomic<bool> const& closed,
                                        io_object const& obj,
                                        std::size_t offset,
                                        std::size_t size,
                                        std::uint8_t* dst,
                                        char const* caller_tag);

/// Construct a lazy asynchronous mixed host/device/cache-chunk read sender.
/// Performs no KvikIO submission and acquires no @c submission_tracker::scope
/// until @c start() is invoked.
[[nodiscard]] bytes_sender make_mixed_readv_sender(ioctx& owner,
                                                   lifecycle_gate gate,
                                                   std::atomic<bool> const& closed,
                                                   std::size_t staging_block_size,
                                                   bool has_device_staging,
                                                   io_object const& obj,
                                                   std::vector<prepared_io_slice>&& input_slices,
                                                   char const* caller_tag) noexcept;

/// Shared counter for deferred destruction telemetry (used by test_hooks).
void record_deferred_destroy() noexcept;
[[nodiscard]] std::uint64_t deferred_destroy_count() noexcept;
void reset_deferred_destroy_count() noexcept;

}  // namespace cucascade::io::detail::kvikio_adapter

#pragma GCC visibility pop
