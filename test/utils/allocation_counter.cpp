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

#include "allocation_counter.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

namespace cucascade::test {

namespace detail {
struct allocation_scope_record {
  std::uint64_t scope_id{0};
  bool in_use{false};
  std::size_t live_allocs{0};

  std::size_t attempts{0};
  std::size_t succeeded{0};
  std::size_t failed{0};
  std::size_t aligned_attempts{0};
  std::size_t aligned_succeeded{0};
  std::size_t aligned_failed{0};
  std::size_t deallocations{0};

  std::size_t live_bytes{0};
  std::size_t peak_live_bytes{0};
  std::size_t total_requested_bytes{0};

  std::uintptr_t last_succeeded_addr{0};
  std::size_t last_succeeded_size{0};
  std::size_t last_succeeded_align{0};
  std::size_t last_failed_seq{0};
  std::size_t last_failed_size{0};
  std::size_t last_failed_align{0};

  bool table_overflowed{false};
  bool accounting_error{false};

  std::size_t fault_at{0};
  std::size_t fault_end{0};

  void reset(std::uint64_t id) noexcept
  {
    scope_id              = id;
    in_use                = true;
    live_allocs           = 0;
    attempts              = 0;
    succeeded             = 0;
    failed                = 0;
    aligned_attempts      = 0;
    aligned_succeeded     = 0;
    aligned_failed        = 0;
    deallocations         = 0;
    live_bytes            = 0;
    peak_live_bytes       = 0;
    total_requested_bytes = 0;
    last_succeeded_addr   = 0;
    last_succeeded_size   = 0;
    last_succeeded_align  = 0;
    last_failed_seq       = 0;
    last_failed_size      = 0;
    last_failed_align     = 0;
    table_overflowed      = false;
    accounting_error      = false;
    fault_at              = 0;
    fault_end             = 0;
  }
};
}  // namespace detail

namespace {

using scope_record_t = detail::allocation_scope_record;

constexpr std::size_t k_max_scopes = 256;
constexpr std::size_t k_table_cap  = 65536;  // power of two
constexpr std::size_t k_table_mask = k_table_cap - 1;

enum class slot_state : std::uint8_t { empty = 0, occupied = 1, tombstone = 2 };

struct alloc_entry {
  void* ptr{nullptr};
  std::size_t size{0};
  std::uint64_t scope_id{0};
  std::uint16_t scope_idx{0};
  slot_state state{slot_state::empty};
};

class spin_lock {
 public:
  void lock() noexcept
  {
    while (_flag.test_and_set(std::memory_order_acquire)) {
      while (_flag.test(std::memory_order_relaxed)) {}
    }
  }

  void unlock() noexcept { _flag.clear(std::memory_order_release); }

 private:
  std::atomic_flag _flag = ATOMIC_FLAG_INIT;
};

struct lock_guard {
  spin_lock& lk;
  explicit lock_guard(spin_lock& l) noexcept : lk(l) { lk.lock(); }
  ~lock_guard() noexcept { lk.unlock(); }
};

spin_lock g_lock;
std::atomic<std::size_t> g_tracked_live{0};
std::uint64_t g_next_scope_id = 1;
scope_record_t g_scopes[k_max_scopes];
alloc_entry g_table[k_table_cap];
std::size_t g_tombstones = 0;

thread_local scoped_allocation_counter* t_current_counter = nullptr;
thread_local scope_record_t* t_current_record             = nullptr;
thread_local std::uint16_t t_current_scope_idx            = 0;
thread_local bool t_in_probe                              = false;

[[nodiscard]] std::size_t hash_ptr(void* p) noexcept
{
  auto x = reinterpret_cast<std::uintptr_t>(p);
  x >>= 4;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return static_cast<std::size_t>(x) & k_table_mask;
}

void compact_table_locked() noexcept
{
  // Rehash in place via a static scratch-free shift? Instead, only purge tombstones by relocating
  // occupied entries into a static secondary buffer? Even simpler: keep a second static array for
  // rare tombstone compaction (only when tombstones > k_table_cap / 2) — zero heap allocations!
  static alloc_entry scratch[k_table_cap];
  for (std::size_t i = 0; i < k_table_cap; ++i) {
    scratch[i].state = slot_state::empty;
  }
  for (std::size_t i = 0; i < k_table_cap; ++i) {
    if (g_table[i].state != slot_state::occupied) { continue; }
    std::size_t idx = hash_ptr(g_table[i].ptr);
    while (scratch[idx].state == slot_state::occupied) {
      idx = (idx + 1) & k_table_mask;
    }
    scratch[idx] = g_table[i];
  }
  for (std::size_t i = 0; i < k_table_cap; ++i) {
    g_table[i] = scratch[i];
  }
  g_tombstones = 0;
}

[[nodiscard]] bool table_insert_locked(void* ptr,
                                       std::size_t size,
                                       std::uint64_t scope_id,
                                       std::uint16_t scope_idx) noexcept
{
  if (g_tombstones > (k_table_cap / 2)) { compact_table_locked(); }
  std::size_t idx        = hash_ptr(ptr);
  std::size_t first_tomb = k_table_cap;
  for (std::size_t probe = 0; probe < k_table_cap; ++probe) {
    auto& e = g_table[idx];
    if (e.state == slot_state::empty) {
      std::size_t const target = (first_tomb != k_table_cap) ? first_tomb : idx;
      if (first_tomb != k_table_cap) { --g_tombstones; }
      g_table[target] = alloc_entry{ptr, size, scope_id, scope_idx, slot_state::occupied};
      return true;
    }
    if (e.state == slot_state::tombstone && first_tomb == k_table_cap) { first_tomb = idx; }
    idx = (idx + 1) & k_table_mask;
  }
  if (first_tomb != k_table_cap) {
    --g_tombstones;
    g_table[first_tomb] = alloc_entry{ptr, size, scope_id, scope_idx, slot_state::occupied};
    return true;
  }
  return false;
}

void table_erase_if_present(void* ptr) noexcept
{
  if (ptr == nullptr || g_tracked_live.load(std::memory_order_acquire) == 0) { return; }
  lock_guard guard(g_lock);
  std::size_t idx = hash_ptr(ptr);
  for (std::size_t probe = 0; probe < k_table_cap; ++probe) {
    auto& e = g_table[idx];
    if (e.state == slot_state::empty) { return; }
    if (e.state == slot_state::occupied && e.ptr == ptr) {
      auto const size      = e.size;
      auto const scope_id  = e.scope_id;
      auto const scope_idx = e.scope_idx;
      e.state              = slot_state::tombstone;
      e.ptr                = nullptr;
      ++g_tombstones;
      g_tracked_live.fetch_sub(1, std::memory_order_release);

      if (scope_idx < k_max_scopes && g_scopes[scope_idx].scope_id == scope_id) {
        auto& rec = g_scopes[scope_idx];
        ++rec.deallocations;
        if (rec.live_allocs > 0) {
          --rec.live_allocs;
        } else {
          rec.accounting_error = true;
        }
        if (rec.live_bytes >= size) {
          rec.live_bytes -= size;
        } else {
          rec.live_bytes       = 0;
          rec.accounting_error = true;
        }
      }
      return;
    }
    idx = (idx + 1) & k_table_mask;
  }
}

[[nodiscard]] void* raw_alloc(std::size_t size, std::size_t align, bool is_aligned) noexcept
{
  std::size_t const alloc_size = (size == 0) ? 1 : size;
  if (!is_aligned) { return std::malloc(alloc_size); }
  std::size_t const eff_align = std::max(align, sizeof(void*));
  void* ptr                   = nullptr;
  if (::posix_memalign(&ptr, eff_align, alloc_size) != 0) { return nullptr; }
  return ptr;
}

[[nodiscard]] void* tracked_alloc(std::size_t size,
                                  std::size_t align,
                                  bool is_aligned,
                                  bool allow_throw)
{
  if (t_in_probe || t_current_record == nullptr) {
    void* ptr = raw_alloc(size, align, is_aligned);
    if (ptr == nullptr && allow_throw) { throw std::bad_alloc{}; }
    return ptr;
  }

  t_in_probe               = true;
  auto* const rec          = t_current_record;
  std::uint16_t const sidx = t_current_scope_idx;
  std::size_t seq          = 0;
  bool inject_fail         = false;
  std::uint64_t scope_id   = 0;

  {
    lock_guard guard(g_lock);
    scope_id = rec->scope_id;
    ++rec->attempts;
    if (is_aligned) { ++rec->aligned_attempts; }
    seq         = rec->attempts;
    inject_fail = (rec->fault_at != 0 && seq >= rec->fault_at && seq < rec->fault_end);
    if (inject_fail) {
      ++rec->failed;
      if (is_aligned) { ++rec->aligned_failed; }
      rec->last_failed_seq   = seq;
      rec->last_failed_size  = size;
      rec->last_failed_align = align;
    }
  }

  if (inject_fail) {
    t_in_probe = false;
    if (allow_throw) { throw std::bad_alloc{}; }
    return nullptr;
  }

  void* ptr = raw_alloc(size, align, is_aligned);
  if (ptr == nullptr) {
    {
      lock_guard guard(g_lock);
      ++rec->failed;
      if (is_aligned) { ++rec->aligned_failed; }
      rec->last_failed_seq   = seq;
      rec->last_failed_size  = size;
      rec->last_failed_align = align;
    }
    t_in_probe = false;
    if (allow_throw) { throw std::bad_alloc{}; }
    return nullptr;
  }

  {
    lock_guard guard(g_lock);
    ++rec->succeeded;
    if (is_aligned) { ++rec->aligned_succeeded; }
    rec->total_requested_bytes += size;
    rec->last_succeeded_addr  = reinterpret_cast<std::uintptr_t>(ptr);
    rec->last_succeeded_size  = size;
    rec->last_succeeded_align = align;
    if (table_insert_locked(ptr, size, scope_id, sidx)) {
      g_tracked_live.fetch_add(1, std::memory_order_release);
      ++rec->live_allocs;
      rec->live_bytes += size;
      if (rec->live_bytes > rec->peak_live_bytes) { rec->peak_live_bytes = rec->live_bytes; }
    } else {
      rec->table_overflowed = true;
    }
  }

  t_in_probe = false;
  return ptr;
}

void tracked_free(void* ptr) noexcept
{
  if (ptr == nullptr) { return; }
  if (!t_in_probe) {
    t_in_probe = true;
    table_erase_if_present(ptr);
    t_in_probe = false;
  }
  std::free(ptr);
}

}  // namespace

scoped_allocation_counter::scoped_allocation_counter() noexcept : _prev(t_current_counter)
{
  lock_guard guard(g_lock);
  std::uint64_t const id = g_next_scope_id++;

  // Prefer an unused slot with zero outstanding live allocations; otherwise reuse an inactive slot
  // (never stealing an active slot).
  std::size_t chosen = k_max_scopes;
  for (std::size_t i = 0; i < k_max_scopes; ++i) {
    if (!g_scopes[i].in_use && g_scopes[i].live_allocs == 0) {
      chosen = i;
      break;
    }
  }
  if (chosen == k_max_scopes) {
    for (std::size_t i = 0; i < k_max_scopes; ++i) {
      if (!g_scopes[i].in_use) {
        chosen = i;
        break;
      }
    }
  }

  if (chosen < k_max_scopes) {
    g_scopes[chosen].reset(id);
    _record             = &g_scopes[chosen];
    _scope_id           = id;
    t_current_counter   = this;
    t_current_record    = _record;
    t_current_scope_idx = static_cast<std::uint16_t>(chosen);
  } else {
    _record             = nullptr;
    _scope_id           = 0;
    t_current_counter   = this;
    t_current_record    = nullptr;
    t_current_scope_idx = 0;
  }
}

scoped_allocation_counter::~scoped_allocation_counter() noexcept
{
  lock_guard guard(g_lock);
  if (_record != nullptr && _record->scope_id == _scope_id) { _record->in_use = false; }
  t_current_counter = _prev;
  if (_prev != nullptr && _prev->_record != nullptr) {
    t_current_record    = _prev->_record;
    t_current_scope_idx = static_cast<std::uint16_t>(_prev->_record - g_scopes);
  } else {
    t_current_record    = nullptr;
    t_current_scope_idx = 0;
  }
}

std::size_t scoped_allocation_counter::count() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->attempts;
}

std::size_t scoped_allocation_counter::succeeded() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->succeeded;
}

std::size_t scoped_allocation_counter::failed() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->failed;
}

std::size_t scoped_allocation_counter::aligned_attempts() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->aligned_attempts;
}

std::size_t scoped_allocation_counter::aligned_succeeded() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->aligned_succeeded;
}

std::size_t scoped_allocation_counter::aligned_failed() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->aligned_failed;
}

std::size_t scoped_allocation_counter::deallocations() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->deallocations;
}

std::size_t scoped_allocation_counter::live_bytes() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->live_bytes;
}

std::size_t scoped_allocation_counter::peak_live_bytes() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->peak_live_bytes;
}

std::size_t scoped_allocation_counter::total_requested_bytes() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->total_requested_bytes;
}

std::uintptr_t scoped_allocation_counter::last_succeeded_addr() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->last_succeeded_addr;
}

std::size_t scoped_allocation_counter::last_succeeded_size() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->last_succeeded_size;
}

std::size_t scoped_allocation_counter::last_succeeded_align() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->last_succeeded_align;
}

std::size_t scoped_allocation_counter::last_failed_seq() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->last_failed_seq;
}

std::size_t scoped_allocation_counter::last_failed_size() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->last_failed_size;
}

std::size_t scoped_allocation_counter::last_failed_align() const noexcept
{
  if (_record == nullptr) { return 0; }
  lock_guard guard(g_lock);
  return _record->last_failed_align;
}

bool scoped_allocation_counter::table_overflowed() const noexcept
{
  if (_record == nullptr) { return true; }
  lock_guard guard(g_lock);
  return _record->table_overflowed;
}

bool scoped_allocation_counter::accounting_error() const noexcept
{
  if (_record == nullptr) { return true; }
  lock_guard guard(g_lock);
  return _record->accounting_error;
}

void scoped_allocation_counter::fail_at(std::size_t n) noexcept
{
  if (_record == nullptr) { return; }
  lock_guard guard(g_lock);
  _record->fault_at  = n;
  _record->fault_end = (n == 0) ? 0 : (n + 1);
}

void scoped_allocation_counter::fail_from(std::size_t n, std::size_t count) noexcept
{
  if (_record == nullptr) { return; }
  lock_guard guard(g_lock);
  if (n == 0 || count == 0) {
    _record->fault_at  = 0;
    _record->fault_end = 0;
    return;
  }
  _record->fault_at    = n;
  constexpr auto k_max = std::numeric_limits<std::size_t>::max();
  _record->fault_end   = (count > k_max - n) ? k_max : (n + count);
}

}  // namespace cucascade::test

// Global operator new/delete replacements (paired unaligned + aligned, scalar + array, nothrow +
// sized delete).

void* operator new(std::size_t size)
{
  return cucascade::test::tracked_alloc(size, alignof(std::max_align_t), false, true);
}

void* operator new(std::size_t size, std::nothrow_t const&) noexcept
{
  return cucascade::test::tracked_alloc(size, alignof(std::max_align_t), false, false);
}

void* operator new[](std::size_t size)
{
  return cucascade::test::tracked_alloc(size, alignof(std::max_align_t), false, true);
}

void* operator new[](std::size_t size, std::nothrow_t const&) noexcept
{
  return cucascade::test::tracked_alloc(size, alignof(std::max_align_t), false, false);
}

void* operator new(std::size_t size, std::align_val_t align)
{
  return cucascade::test::tracked_alloc(size, static_cast<std::size_t>(align), true, true);
}

void* operator new(std::size_t size, std::align_val_t align, std::nothrow_t const&) noexcept
{
  return cucascade::test::tracked_alloc(size, static_cast<std::size_t>(align), true, false);
}

void* operator new[](std::size_t size, std::align_val_t align)
{
  return cucascade::test::tracked_alloc(size, static_cast<std::size_t>(align), true, true);
}

void* operator new[](std::size_t size, std::align_val_t align, std::nothrow_t const&) noexcept
{
  return cucascade::test::tracked_alloc(size, static_cast<std::size_t>(align), true, false);
}

void operator delete(void* ptr) noexcept { cucascade::test::tracked_free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { cucascade::test::tracked_free(ptr); }
void operator delete(void* ptr, std::nothrow_t const&) noexcept
{
  cucascade::test::tracked_free(ptr);
}
void operator delete[](void* ptr) noexcept { cucascade::test::tracked_free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { cucascade::test::tracked_free(ptr); }
void operator delete[](void* ptr, std::nothrow_t const&) noexcept
{
  cucascade::test::tracked_free(ptr);
}
void operator delete(void* ptr, std::align_val_t) noexcept { cucascade::test::tracked_free(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept
{
  cucascade::test::tracked_free(ptr);
}
void operator delete(void* ptr, std::align_val_t, std::nothrow_t const&) noexcept
{
  cucascade::test::tracked_free(ptr);
}
void operator delete[](void* ptr, std::align_val_t) noexcept { cucascade::test::tracked_free(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept
{
  cucascade::test::tracked_free(ptr);
}
void operator delete[](void* ptr, std::align_val_t, std::nothrow_t const&) noexcept
{
  cucascade::test::tracked_free(ptr);
}
