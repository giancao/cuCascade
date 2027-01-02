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

#include <cstdint>
#include <exception>

namespace cucascade::io::uring::test_hooks {

// Build the upstream diagnostic before arming allocation faults.
[[nodiscard]] std::exception_ptr illegal_address_exception();
[[nodiscard]] std::exception_ptr translate_exception(std::exception_ptr error) noexcept;

/// Number of times @c kvikio_local_ioctx deferred destruction to its
/// @c lifetime_domain reaper thread because the final reference dropped inside
/// a worker, submission, or cache-waiter callback frame.
[[nodiscard]] std::uint64_t kvikio_deferred_destroy_count() noexcept;

/// Number of dynamic staging batch allocation calls forwarded to cuCascade's HOST pool.
[[nodiscard]] std::uint64_t kvikio_staging_alloc_calls() noexcept;

/// Number of dynamic staging batch return calls forwarded to cuCascade's HOST pool.
[[nodiscard]] std::uint64_t kvikio_staging_return_calls() noexcept;

/// Override the dynamic staging per-reactor idle reclaim timeout in milliseconds
/// (0 restores the production 10 s default).
void set_kvikio_staging_idle_timeout_ms(std::int64_t ms) noexcept;
[[nodiscard]] std::int64_t kvikio_staging_idle_timeout_ms() noexcept;

struct scoped_kvikio_staging_idle_timeout {
  std::int64_t prev{0};

  explicit scoped_kvikio_staging_idle_timeout(std::int64_t ms) noexcept
    : prev(kvikio_staging_idle_timeout_ms())
  {
    set_kvikio_staging_idle_timeout_ms(ms);
  }

  ~scoped_kvikio_staging_idle_timeout() noexcept { set_kvikio_staging_idle_timeout_ms(prev); }

  scoped_kvikio_staging_idle_timeout(scoped_kvikio_staging_idle_timeout const&)            = delete;
  scoped_kvikio_staging_idle_timeout& operator=(scoped_kvikio_staging_idle_timeout const&) = delete;
};

/// Reset the deferred-destroy and dynamic staging telemetry counters (for unit tests).
void reset_kvikio_counters() noexcept;

}  // namespace cucascade::io::uring::test_hooks
