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

#include <cucascade/io/io_sender.hpp>

#include <stdexec/execution.hpp>

#include <atomic>
#include <cstddef>
#include <exception>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace cucascade::bench {

// One fixed slot per read. The submitter owns a credit until the last launch
// (or an exception). A terminal callback never allocates or throws.
class concurrent_sender_batch {
  struct slot;
  struct receiver {
    using receiver_concept = stdexec::receiver_t;
    concurrent_sender_batch* batch;
    slot* result;
    void set_value(std::size_t n) && noexcept
    {
      result->short_read = n != result->expected;
      batch->complete();
    }
    void set_error(std::exception_ptr e) && noexcept
    {
      result->error = std::move(e);
      batch->complete();
    }
    void set_stopped() && noexcept
    {
      result->stopped = true;
      batch->complete();
    }
  };
  struct slot {
    std::exception_ptr error;
    std::size_t expected{};
    bool short_read{false};
    bool stopped{false};
    std::optional<stdexec::connect_result_t<io::bytes_sender, receiver>> op;
  };

  std::vector<slot> reads;
  stdexec::run_loop loop;
  std::atomic<std::size_t> pending{1};
  bool drained{false};

  void complete() noexcept
  {
    if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) { loop.finish(); }
  }
  void drain() noexcept
  {
    if (drained) return;
    complete();
    loop.run();
    drained = true;
  }

 public:
  explicit concurrent_sender_batch(std::size_t capacity) : reads(capacity) {}
  ~concurrent_sender_batch() noexcept { drain(); }

  void start(std::size_t i, std::size_t expected, io::bytes_sender sender)
  {
    auto& read    = reads[i];
    read.expected = expected;
    read.op.emplace(io::detail::in_place_from{
      [&] { return stdexec::connect(std::move(sender), receiver{this, &read}); }});
    pending.fetch_add(1, std::memory_order_relaxed);
    stdexec::start(*read.op);
  }
  void wait()
  {
    drain();
    bool stopped = false;
    for (auto const& read : reads) {
      if (read.error) std::rethrow_exception(read.error);
      if (read.short_read) throw std::runtime_error("short benchmark read");
      stopped |= read.stopped;
    }
    if (stopped) throw std::runtime_error("benchmark read stopped");
  }
};

// Keep the original number of workers and join on both launch and read errors.
template <typename Fn>
void read_in_parallel(std::size_t count, std::size_t threads, Fn&& read)
{
  if (count && !threads) throw std::invalid_argument("n_threads must be positive");
  struct worker {
    std::thread thread;
    std::exception_ptr error;
    ~worker()
    {
      if (thread.joinable()) thread.join();
    }
  };
  std::vector<worker> workers(threads);
  std::size_t lo = 0;
  for (std::size_t i = 0; i < threads; ++i) {
    auto const hi     = lo + count / threads + (i < count % threads ? 1 : 0);
    workers[i].thread = std::thread([&, i, lo, hi] {
      try {
        read(lo, hi);
      } catch (...) {
        workers[i].error = std::current_exception();
      }
    });
    lo                = hi;
  }
  for (auto& w : workers)
    w.thread.join();
  for (auto& w : workers) {
    if (w.error) std::rethrow_exception(w.error);
  }
}

}  // namespace cucascade::bench
