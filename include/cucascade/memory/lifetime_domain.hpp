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
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>

namespace cucascade::memory {

/// Intrusive node for noexcept, allocation-free deferred teardown on a
/// @ref lifetime_domain reaper thread.
struct deferred_destroy_node {
  deferred_destroy_node* next{nullptr};
  void (*destroy)(deferred_destroy_node*) noexcept {nullptr};
};

/**
 * @brief Coordinates deferred I/O context teardown and HOST memory-resource borrows
 *        against the owning @ref memory_reservation_manager's destruction.
 *
 * Backends whose completion callbacks may drop the last @c std::shared_ptr to their
 * @c ioctx on an internal worker or inline submission frame cannot join their own
 * worker threads synchronously.  Instead, they enqueue a pre-allocated
 * @ref deferred_destroy_node here (noexcept, zero heap allocation) so a single
 * joinable non-worker reaper thread tears down the context in order.
 *
 * Any borrower of HOST staging blocks from a manager's
 * @c fixed_size_host_memory_resource calls @ref acquire_borrow before publishing
 * blocks and @ref release_borrow only after all blocks have been returned.
 * @ref memory_reservation_manager::~memory_reservation_manager calls
 * @ref drain_and_stop before destroying its HOST memory spaces, guaranteeing that
 * no deferred teardown or borrowed staging block can outlive its resource.
 */
class lifetime_domain {
 public:
  lifetime_domain() = default;
  ~lifetime_domain() { drain_and_stop(); }

  lifetime_domain(lifetime_domain const&)            = delete;
  lifetime_domain& operator=(lifetime_domain const&) = delete;
  lifetime_domain(lifetime_domain&&)                 = delete;
  lifetime_domain& operator=(lifetime_domain&&)      = delete;

  /// Register an active HOST memory-resource borrower before publishing blocks.
  void acquire_borrow() noexcept { _active_borrows.fetch_add(1, std::memory_order_acq_rel); }

  /// Release a borrower AFTER all borrowed blocks have been returned to the resource.
  void release_borrow() noexcept
  {
    // Once drain_and_stop sees zero it may destroy the domain. Publish zero
    // and finish all access to the condition variable under its lock.
    std::lock_guard<std::mutex> lock(_mtx);
    if (_active_borrows.fetch_sub(1, std::memory_order_acq_rel) == 1) { _cv.notify_all(); }
  }

  [[nodiscard]] std::size_t active_borrows() const noexcept
  {
    return _active_borrows.load(std::memory_order_acquire);
  }

  /// Lazily start the single joinable reaper thread.  Must be called from a normal
  /// construction path before any noexcept deleter may enqueue deferred work.
  void ensure_reaper_started()
  {
    std::lock_guard<std::mutex> lock(_mtx);
    if (_started) { return; }
    _stop       = false;
    _reaper     = std::thread([this]() noexcept { reaper_loop(); });
    _reaper_tid = _reaper.get_id();
    _started    = true;
  }

  /// Enqueue @p node for execution on the reaper thread.  Never allocates and never throws.
  void enqueue_deferred_destroy(deferred_destroy_node* node) noexcept
  {
    if (node == nullptr || node->destroy == nullptr) { return; }
    node->next = nullptr;
    bool run_inline{false};
    {
      std::lock_guard<std::mutex> lock(_mtx);
      if (!_started) {
        run_inline = true;
      } else {
        if (_tail != nullptr) {
          _tail->next = node;
        } else {
          _head = node;
        }
        _tail = node;
        _cv.notify_all();
      }
    }
    if (run_inline) { node->destroy(node); }
  }

  [[nodiscard]] bool on_reaper_thread() const noexcept
  {
    std::lock_guard<std::mutex> lock(_mtx);
    return _started && std::this_thread::get_id() == _reaper_tid;
  }

  /// Wait for all queued deferred destroys and active borrows to drain, then stop
  /// and join the reaper thread.  Idempotent.
  void drain_and_stop() noexcept
  {
    std::thread to_join;
    {
      std::unique_lock<std::mutex> lock(_mtx);
      if (_started && std::this_thread::get_id() == _reaper_tid) { return; }
      _cv.wait(lock, [this]() noexcept {
        return _head == nullptr && !_reaping &&
               _active_borrows.load(std::memory_order_acquire) == 0;
      });
      if (_started) {
        _stop = true;
        if (_reaper.joinable()) { to_join = std::move(_reaper); }
        _started    = false;
        _reaper_tid = std::thread::id{};
      }
    }
    _cv.notify_all();
    if (to_join.joinable()) { to_join.join(); }
  }

  /// Process-wide fallback domain for standalone contexts built without a
  /// @ref memory_reservation_manager.  Joined cleanly at process exit.
  [[nodiscard]] static lifetime_domain& fallback() noexcept
  {
    static lifetime_domain instance;
    return instance;
  }

 private:
  void reaper_loop() noexcept
  {
    for (;;) {
      deferred_destroy_node* node = nullptr;
      {
        std::unique_lock<std::mutex> lock(_mtx);
        _cv.wait(lock, [this]() noexcept { return _head != nullptr || _stop; });
        if (_head != nullptr) {
          node  = _head;
          _head = node->next;
          if (_head == nullptr) { _tail = nullptr; }
          node->next = nullptr;
          _reaping   = true;
        } else if (_stop) {
          return;
        }
      }
      if (node != nullptr && node->destroy != nullptr) { node->destroy(node); }
      {
        std::lock_guard<std::mutex> lock(_mtx);
        _reaping = false;
        _cv.notify_all();
      }
    }
  }

  std::atomic<std::size_t> _active_borrows{0};
  mutable std::mutex _mtx;
  std::condition_variable _cv;
  deferred_destroy_node* _head{nullptr};
  deferred_destroy_node* _tail{nullptr};
  bool _reaping{false};
  bool _stop{false};
  bool _started{false};
  std::thread _reaper;
  std::thread::id _reaper_tid{};
};

}  // namespace cucascade::memory
