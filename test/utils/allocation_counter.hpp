/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace cucascade::test {

namespace detail {
struct allocation_scope_record;
}

/**
 * @brief Counts global host heap allocations (`operator new`, including array, nothrow, and
 * over-aligned `std::align_val_t` overloads) on the constructing thread and tracks live/peak
 * requested bytes across frees on any thread while in scope.
 *
 * Also supports deterministic fault injection (`fail_at` / `fail_from`) for testing OOM paths.
 * Requires `allocation_counter.cpp` to be linked into the test binary (one replacement set per
 * binary).
 */
class scoped_allocation_counter {
 public:
  scoped_allocation_counter() noexcept;
  ~scoped_allocation_counter() noexcept;

  scoped_allocation_counter(scoped_allocation_counter const&)            = delete;
  scoped_allocation_counter& operator=(scoped_allocation_counter const&) = delete;

  /// Total allocation attempts (unaligned + aligned) observed on this thread while active.
  [[nodiscard]] std::size_t count() const noexcept;
  [[nodiscard]] std::size_t attempts() const noexcept { return count(); }

  /// Allocation attempts that succeeded vs failed (injected or underlying allocator failure).
  [[nodiscard]] std::size_t succeeded() const noexcept;
  [[nodiscard]] std::size_t failed() const noexcept;

  /// Over-aligned (`std::align_val_t`) allocation attempts, successes, and failures.
  [[nodiscard]] std::size_t aligned_attempts() const noexcept;
  [[nodiscard]] std::size_t aligned_succeeded() const noexcept;
  [[nodiscard]] std::size_t aligned_failed() const noexcept;

  /// Frees (on any thread) matched back to allocations recorded by this scope.
  [[nodiscard]] std::size_t deallocations() const noexcept;

  /// Currently live requested bytes and simultaneous peak live requested bytes for this scope.
  [[nodiscard]] std::size_t live_bytes() const noexcept;
  [[nodiscard]] std::size_t peak_live_bytes() const noexcept;
  [[nodiscard]] std::size_t total_requested_bytes() const noexcept;

  /// Metadata about the most recent succeeded and failed allocation in this scope.
  [[nodiscard]] std::uintptr_t last_succeeded_addr() const noexcept;
  [[nodiscard]] std::size_t last_succeeded_size() const noexcept;
  [[nodiscard]] std::size_t last_succeeded_align() const noexcept;
  [[nodiscard]] std::size_t last_failed_seq() const noexcept;
  [[nodiscard]] std::size_t last_failed_size() const noexcept;
  [[nodiscard]] std::size_t last_failed_align() const noexcept;

  /// Whether internal zero-alloc tracking succeeded without table overflow or accounting errors.
  [[nodiscard]] bool table_overflowed() const noexcept;
  [[nodiscard]] bool accounting_error() const noexcept;
  [[nodiscard]] bool accounting_ok() const noexcept
  {
    return !table_overflowed() && !accounting_error();
  }

  /// Make the n-th (1-based) allocation attempt on this thread fail with std::bad_alloc (or
  /// nullptr for nothrow overloads). Pass 0 to disable.
  void fail_at(std::size_t n) noexcept;

  /// Make up to `count` consecutive allocation attempts starting from the n-th (1-based) fail.
  /// Pass n == 0 or count == 0 to disable.
  void fail_from(std::size_t n,
                 std::size_t count = std::numeric_limits<std::size_t>::max()) noexcept;

 private:
  scoped_allocation_counter* _prev{nullptr};
  detail::allocation_scope_record* _record{nullptr};
  std::uint64_t _scope_id{0};
};

}  // namespace cucascade::test
