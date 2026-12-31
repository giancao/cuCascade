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

#include "utils/allocation_counter.hpp"
#include "utils/sender_test_helpers.hpp"

#include <cucascade/io/cache/types.hpp>
#include <cucascade/io/templated_ioctx.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <stdexec/execution.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <future>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono_literals;

struct fake_config {
  [[nodiscard]] std::size_t min_alignment_requirement() const noexcept { return 1; }
  [[nodiscard]] std::size_t merge_gap_size() const noexcept { return 0; }

  std::size_t n_max_concurrent_scans{0};
  std::size_t range_batch_slices{0};
};

class fake_object final : public cucascade::io::io_object {
 public:
  fake_object(std::string path, std::size_t size) : _path(std::move(path)), _size(size) {}

  [[nodiscard]] std::string const& raw_file_cache_id() const noexcept override { return _path; }
  [[nodiscard]] std::string const& object_path() const noexcept override { return _path; }
  [[nodiscard]] std::size_t size() const noexcept override { return _size; }

 private:
  std::string _path;
  std::size_t _size;
};

class fake_reactor {
 public:
  using io_object_type                  = fake_object;
  using reactor_config_type             = fake_config;
  static constexpr bool prefers_bulk_io = false;

  explicit fake_reactor(std::size_t backlog = 0) : backlog(backlog) {}

  [[nodiscard]] fake_config const& get_config() const noexcept { return config; }

  void enqueue(std::unique_ptr<cucascade::io::grouped_io_request> request) noexcept
  {
    requests.push_back(std::move(request));
  }

  [[nodiscard]] std::size_t queued_bytes() const noexcept { return backlog; }

  [[nodiscard]] std::size_t staging_block_size() const noexcept { return 0; }

  std::size_t host_read(fake_object const&, std::size_t, std::size_t size, std::uint8_t*) const
  {
    return size;
  }

  void start() {}
  void shutdown() {}
  void interrupt() {}

  [[nodiscard]] static std::unique_ptr<fake_object> create_io_object(std::string path)
  {
    return std::make_unique<fake_object>(std::move(path), 4096);
  }

  [[nodiscard]] static bool supports(std::string_view) { return true; }

  [[nodiscard]] static std::vector<cucascade::io::byte_range> align_and_coalesce(
    std::span<cucascade::io::byte_range const> ranges, std::optional<std::size_t>)
  {
    return {ranges.begin(), ranges.end()};
  }

  fake_config config;
  std::size_t backlog;
  std::vector<std::unique_ptr<cucascade::io::grouped_io_request>> requests;
};

static_assert(cucascade::io::io_reactor_c<fake_reactor>);

class fake_context final : public cucascade::io::templated_ioctx<fake_reactor> {
 public:
  using templated_ioctx::templated_ioctx;

  [[nodiscard]] cucascade::io::io_context_type type() const noexcept override
  {
    return cucascade::io::io_context_type::uring;
  }
};

void complete_request(cucascade::io::grouped_io_request& request)
{
  while (!request.empty()) {
    static_cast<void>(request.take_front());
    request.coordinator->on_complete();
  }
}

}  // namespace

TEST_CASE("mixed dispatch selects two least-busy reactors and shares one coordinator",
          "[io][templated_ioctx]")
{
  std::vector<std::unique_ptr<fake_reactor>> reactors;
  std::vector<fake_reactor*> raw;
  for (auto const backlog : {1000U, 10U, 20U, 500U}) {
    reactors.push_back(std::make_unique<fake_reactor>(backlog));
    raw.push_back(reactors.back().get());
  }
  fake_context context{std::move(reactors)};
  auto object = std::make_shared<fake_object>("fake", 4096);

  std::uint8_t byte{};
  std::vector<cucascade::io::prepared_io_slice> slices;
  slices.emplace_back(cucascade::io::range{0, 60}, cucascade::io::host_buffer{&byte});
  slices.emplace_back(cucascade::io::range{100, 40}, cucascade::io::host_buffer{&byte});
  slices.emplace_back(cucascade::io::range{200, 20}, cucascade::io::host_buffer{&byte});

  auto op = cucascade::test::start_sender(context.mixed_readv_async_io(*object, std::move(slices)));

  CHECK(raw[0]->requests.empty());
  REQUIRE(raw[1]->requests.size() == 1);
  REQUIRE(raw[2]->requests.size() == 1);
  CHECK(raw[3]->requests.empty());

  auto& first  = *raw[1]->requests.front();
  auto& second = *raw[2]->requests.front();
  CHECK(first.coordinator == second.coordinator);
  CHECK(first.remaining_bytes() == 60);
  CHECK(second.remaining_bytes() == 60);
  CHECK_FALSE(op.is_done());

  complete_request(first);
  CHECK_FALSE(op.is_done());
  complete_request(second);

  CHECK(op.is_done());
  CHECK(op.wait_get(5s) == 120);
}

TEST_CASE("mixed dispatch with no reactors fails and releases prepared cache slices",
          "[io][templated_ioctx]")
{
  fake_context context{std::vector<std::unique_ptr<fake_reactor>>{}};
  auto object = std::make_shared<fake_object>("fake", 4096);
  std::atomic<bool> callback_success{true};

  auto completion = std::make_shared<cucascade::io::prepared_io_completion>(
    [&callback_success](std::span<cucascade::io::cache::cached_chunk* const>,
                        bool success) noexcept {
      callback_success.store(success, std::memory_order_release);
    });

  std::uint8_t byte{};
  cucascade::io::prepared_io_slice slice{cucascade::io::range{0, 64},
                                         cucascade::io::host_buffer{&byte}};
  slice.on_complete = completion;
  std::vector<cucascade::io::prepared_io_slice> slices;
  slices.push_back(std::move(slice));

  auto op = cucascade::test::start_sender(context.mixed_readv_async_io(*object, std::move(slices)));

  CHECK_FALSE(callback_success.load(std::memory_order_acquire));
  CHECK(op.is_done());
  CHECK_THROWS_WITH(op.wait_get(5s), "mixed_readv_async_io: no available reactors");
}

TEST_CASE("mixed dispatch reports failure for a dropped fragmented slice past EOF",
          "[io][templated_ioctx]")
{
  std::vector<std::unique_ptr<fake_reactor>> reactors;
  reactors.push_back(std::make_unique<fake_reactor>());
  fake_context context{std::move(reactors)};
  auto object = std::make_shared<fake_object>("fake", 4096);

  std::atomic<bool> callback_success{true};
  std::atomic<int> callback_count{0};
  auto completion = std::make_shared<cucascade::io::prepared_io_completion>(
    [&](std::span<cucascade::io::cache::cached_chunk* const>, bool success) noexcept {
      callback_success.store(success, std::memory_order_release);
      callback_count.fetch_add(1, std::memory_order_acq_rel);
    });

  cucascade::io::cache::cached_chunk chunk{object->size()};
  cucascade::io::prepared_io_slice slice{
    cucascade::io::range{object->size(), 64},
    cucascade::io::host_buffer{std::vector<cucascade::io::cache::cached_chunk*>{&chunk}}};
  slice.on_complete = completion;
  std::vector<cucascade::io::prepared_io_slice> slices;
  slices.push_back(std::move(slice));

  auto op = cucascade::test::start_sender(context.mixed_readv_async_io(*object, std::move(slices)));

  CHECK_FALSE(callback_success.load(std::memory_order_acquire));
  CHECK(callback_count.load(std::memory_order_acquire) == 1);
  REQUIRE(op.is_done());
  CHECK(op.wait_get(5s) == 0);
}

namespace {

/// A pool of fake reactors with the given backlogs; the pool reads
/// range_batch_slices from the first reactor's config, as uring_ioctx does.
struct reactor_pool {
  explicit reactor_pool(std::initializer_list<std::size_t> backlogs,
                        std::size_t range_batch_slices = 0)
  {
    std::vector<std::unique_ptr<fake_reactor>> reactors;
    for (auto const backlog : backlogs) {
      reactors.push_back(std::make_unique<fake_reactor>(backlog));
      reactors.back()->config.range_batch_slices = range_batch_slices;
      raw.push_back(reactors.back().get());
    }
    context = std::make_unique<fake_context>(std::move(reactors));
  }

  /// Submit one read of @p n_slices host slices stamped @p priority, plus one
  /// device slice after them when @p device_slice is set; return its started sender.
  /// The fake reactors never touch the buffers, so no GPU is needed.
  [[nodiscard]] cucascade::test::started_sender<std::size_t> submit(
    std::size_t n_slices,
    cucascade::io::io_priority priority = cucascade::io::io_priority::automatic,
    bool device_slice                   = false)
  {
    std::vector<cucascade::io::prepared_io_slice> slices;
    for (std::size_t i = 0; i < n_slices; ++i) {
      slices.emplace_back(cucascade::io::range{i * 100, 40}, cucascade::io::host_buffer{&byte});
      slices.back().priority = priority;
    }
    if (device_slice) {
      // An explicit device id keeps dispatch from querying the current CUDA device.
      slices.emplace_back(
        cucascade::io::range{n_slices * 100, 40},
        cucascade::io::device_buffer{&byte, ::cuda::stream_ref{cudaStream_t{nullptr}}, 0});
      slices.back().priority = priority;
    }
    return cucascade::test::start_sender(context->mixed_readv_async_io(*object, std::move(slices)));
  }

  void start_uncompleted(cucascade::io::bytes_sender sender)
  {
    pending_ops.push_back(cucascade::test::start_sender(std::move(sender)));
  }

  /// Dispatch one request of @p n_slices slices stamped @p priority (plus one
  /// device slice when @p device_slice is set); return how many requests each
  /// reactor received from it.
  std::vector<std::size_t> dispatch(
    std::size_t n_slices                = 3,
    cucascade::io::io_priority priority = cucascade::io::io_priority::automatic,
    bool device_slice                   = false)
  {
    std::vector<std::size_t> before;
    for (auto* reactor : raw) {
      before.push_back(reactor->requests.size());
    }
    pending_ops.push_back(submit(n_slices, priority, device_slice));
    std::vector<std::size_t> received;
    for (std::size_t i = 0; i < raw.size(); ++i) {
      received.push_back(raw[i]->requests.size() - before[i]);
    }
    return received;
  }

  // Declared before `context` so `~fake_context()` destroys fake_reactor's uncompleted
  // grouped_io_requests first (delivering broken_promise to every pending_op before ~pending_ops).
  std::vector<cucascade::test::started_sender<std::size_t>> pending_ops;
  std::vector<fake_reactor*> raw;
  std::unique_ptr<fake_context> context;
  std::shared_ptr<fake_object> object = std::make_shared<fake_object>("fake", 4096);
  std::uint8_t byte{};
};

// Fake reactors are driven by the test thread. Capture the native classification separately
// from the diagnostic exception, just as a cache receiver does.
struct native_result {
  int terminals{};
  std::size_t bytes{};
  std::exception_ptr error;
  bool canceled{};
  bool stopped{};
};

struct native_receiver {
  using receiver_concept = stdexec::receiver_t;
  native_result& result;

  void set_value(std::size_t bytes = 0) && noexcept
  {
    ++result.terminals;
    result.bytes = bytes;
  }

  void set_error(std::exception_ptr error) && noexcept
  {
    std::move(*this).set_error_classified(std::move(error), false);
  }

  void set_error_classified(std::exception_ptr error, bool canceled) && noexcept
  {
    ++result.terminals;
    result.error    = std::move(error);
    result.canceled = canceled;
  }

  void set_stopped() && noexcept
  {
    ++result.terminals;
    result.stopped = true;
  }
};

}  // namespace

TEST_CASE("native stop before the final successful credit waits for drain (CE-3)",
          "[io][templated_ioctx][io_sender]")
{
  reactor_pool pool{0};
  auto op = pool.submit(2);
  REQUIRE(pool.raw.front()->requests.size() == 1);
  auto& request = *pool.raw.front()->requests.front();
  std::ignore   = request.take_front();
  request.coordinator->on_complete();
  op.request_stop();
  CHECK_FALSE(request.coordinator->should_continue());
  CHECK_FALSE(op.is_done());
  complete_request(request);
  CHECK(op.outcome_for(2s).is_stopped());
  auto const snapshot = pool.context->attribution_snapshot();
  CHECK(snapshot.demand_host_bytes == 0);
  CHECK(snapshot.canceled_count == 0);
  CHECK(snapshot.error_count == 0);
}

TEST_CASE("native backend cancellation keeps its classification under OOM (CE-1)",
          "[io][templated_ioctx][io_sender]")
{
  using namespace cucascade::io;
  reactor_pool pool{0};
  auto const role = io_attribution_role::scan_native;
  pool.context->set_attribution_role(role);
  auto const before = global_attribution_snapshot(role);
  std::vector<prepared_io_slice> slices;
  slices.emplace_back(range{0, 1}, host_buffer{&pool.byte});
  native_result result;
  auto op = stdexec::connect(pool.context->mixed_readv_async_io(*pool.object, std::move(slices)),
                             native_receiver{result});
  stdexec::start(op);
  auto& requests = pool.raw.front()->requests;
  REQUIRE(requests.size() == 1);
  auto const canceled = std::make_error_code(std::errc::operation_canceled);
  std::size_t failures{};
  {
    cucascade::test::scoped_allocation_counter alloc;
    alloc.fail_from(1);
    requests.front()->cancel_remaining(canceled);
    failures = alloc.failed();
  }
  REQUIRE(failures != 0);
  CHECK(result.terminals == 1);
  CHECK(result.canceled);
  REQUIRE(result.error);
  CHECK_THROWS_AS(std::rethrow_exception(result.error), std::bad_alloc);
  for (auto const& snap :
       {pool.context->attribution_snapshot(), global_attribution_snapshot(role) - before}) {
    CHECK(snap.canceled_count == 1);
    CHECK(snap.error_count == 0);
  }
}

TEST_CASE("per-thread default streams resolve to recycled stand-in streams",
          "[io][templated_ioctx][gpu]")
{
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::ignore = cudaGetLastError();
    SKIP("requires a CUDA device");
  }
  std::uint8_t byte{};  // named, never touched
  auto const resolve = [&](std::size_t count) {
    std::vector<cucascade::io::prepared_io_slice> slices;
    for (std::size_t i = 0; i < count; ++i) {
      slices.emplace_back(
        cucascade::io::range{i, 1},
        cucascade::io::device_buffer{&byte, ::cuda::stream_ref{cudaStreamPerThread}, 0});
    }
    cucascade::io::detail::resolve_default_streams(slices);
    return slices;
  };

  // The slices of one call share one stand-in ...
  auto const pair = resolve(2);
  CHECK(pair[0].d_buffer.stream.get() != cudaStreamPerThread);
  CHECK(pair[0].d_buffer.stream == pair[1].d_buffer.stream);
  CHECK(pair[0].d_buffer.stream_owner != nullptr);
  // ... and a call made while they hold it gets another.
  auto const other = resolve(1);
  CHECK(other[0].d_buffer.stream != pair[0].d_buffer.stream);

  // A stand-in is back in its device's pool with its last slice: the calls
  // that follow reuse the pool's streams instead of creating one each.
  std::set<cudaStream_t> seen;
  for (int call = 0; call < 200; ++call) {
    seen.insert(resolve(1)[0].d_buffer.stream.get());
  }
  CHECK(seen.size() <= 16);

  // CE-1 (D4-B-09): PTDS stand-in borrow/return under OOM must never abort,
  // must preserve stream usability, and subsequent borrows still succeed.
  {
    // Prebuild the descriptor so the injected failures reach the shared lease and then
    // the per-call vector insertion after borrowing a stream.
    for (std::size_t n : {1U, 2U}) {
      std::vector<cucascade::io::prepared_io_slice> slices;
      slices.emplace_back(
        cucascade::io::range{0, 1},
        cucascade::io::device_buffer{&byte, ::cuda::stream_ref{cudaStreamPerThread}, 0});
      bool threw = false;
      std::size_t failures{};
      {
        cucascade::test::scoped_allocation_counter alloc;
        alloc.fail_from(n);
        try {
          cucascade::io::detail::resolve_default_streams(slices);
        } catch (std::bad_alloc const&) {
          threw = true;
        }
        failures = alloc.failed();
      }
      CHECK(threw);
      CHECK(failures >= 1);
      CHECK_FALSE(slices.front().d_buffer.stream_owner);
    }

    // Rotate the FIFO through a deque block boundary. Only the return runs under OOM.
    std::size_t failures{};
    for (int i = 0; i < 128 && failures == 0; ++i) {
      auto held = resolve(1);
      cucascade::test::scoped_allocation_counter alloc;
      alloc.fail_from(1);
      held.clear();
      failures = alloc.failed();
    }
    CHECK(failures >= 1);
    auto after = resolve(1);
    CHECK(after[0].d_buffer.stream.get() != cudaStreamPerThread);
    CHECK(after[0].d_buffer.stream_owner != nullptr);
  }
}

TEST_CASE("next_reactor sends a read to the two least-backlogged reactors",
          "[io][templated_ioctx][next_reactor]")
{
  reactor_pool pool{{1000, 10, 20, 500}};
  for (int round = 0; round < 4; ++round) {
    CHECK(pool.dispatch() == std::vector<std::size_t>{0, 1, 1, 0});
    // A single-slice request goes to the least busy reactor.
    CHECK(pool.dispatch(1) == std::vector<std::size_t>{0, 1, 0, 0});
  }
}

TEST_CASE("automatic priority always resolves high; only an explicit low is low",
          "[io][templated_ioctx][priority]")
{
  using cucascade::io::io_priority;
  reactor_pool pool{{0}};
  auto& requests = pool.raw[0]->requests;
  std::uint8_t buffer[64]{};
  std::array<cucascade::io::slice, 2> const ranges{cucascade::io::slice{0, 16, buffer},
                                                   cucascade::io::slice{100, 16, buffer + 16}};

  pool.start_uncompleted(pool.context->host_read_async_io(*pool.object, 0, 16, buffer));
  CHECK(requests.back()->priority == io_priority::high);

  // A multi-range host read is demand work too (a native decoder blocks on it).
  pool.start_uncompleted(pool.context->host_readv_async_io(*pool.object, ranges));
  CHECK(requests.back()->priority == io_priority::high);

  pool.start_uncompleted(pool.context->host_readv_async_io(*pool.object, ranges, io_priority::low));
  CHECK(requests.back()->priority == io_priority::low);

  pool.start_uncompleted(
    pool.context->host_readv_async_io(*pool.object, ranges, io_priority::high));
  CHECK(requests.back()->priority == io_priority::high);

  pool.start_uncompleted(
    pool.context->host_read_async_io(*pool.object, 0, 16, buffer, io_priority::low));
  CHECK(requests.back()->priority == io_priority::low);

  // Slices handed straight to mixed_readv_async_io resolve the same way,
  // whatever the call shape.
  static_cast<void>(pool.dispatch(1));
  CHECK(requests.back()->priority == io_priority::high);
  static_cast<void>(pool.dispatch(3));
  CHECK(requests.back()->priority == io_priority::high);
  // A cache prefetch stamps its slices low explicitly, and that wins.
  static_cast<void>(pool.dispatch(1, io_priority::low));
  CHECK(requests.back()->priority == io_priority::low);
  static_cast<void>(pool.dispatch(3, io_priority::low));
  CHECK(requests.back()->priority == io_priority::low);
}

TEST_CASE("a host-only range read is split into range_batch_slices-sized requests",
          "[io][templated_ioctx][range_batch_slices]")
{
  auto slice_counts = [](fake_reactor const& reactor) {
    std::vector<std::size_t> counts;
    for (auto const& request : reactor.requests) {
      counts.push_back(request->remaining_slices());
    }
    return counts;
  };

  SECTION("batch 3: each reactor's 5-slice partition becomes a 3 + 2 pair")
  {
    reactor_pool pool{{0, 0}, 3};
    CHECK(pool.context->range_batch_slices() == 3);
    CHECK(pool.dispatch(10) == std::vector<std::size_t>{2, 2});
    CHECK(slice_counts(*pool.raw[0]) == std::vector<std::size_t>{3, 2});
    CHECK(slice_counts(*pool.raw[1]) == std::vector<std::size_t>{3, 2});
  }

  SECTION("batch 3: a split read still settles as one future with the full byte count")
  {
    reactor_pool pool{{0, 0}, 3};
    auto op = pool.submit(10);
    std::vector<cucascade::io::grouped_io_request*> requests;
    for (auto* reactor : pool.raw) {
      for (auto& request : reactor->requests) {
        requests.push_back(request.get());
      }
    }
    REQUIRE(requests.size() == 4);
    for (auto* request : requests) {
      CHECK(request->coordinator == requests.front()->coordinator);
    }
    for (std::size_t i = 0; i < requests.size(); ++i) {
      CAPTURE(i);
      CHECK_FALSE(op.is_done());
      complete_request(*requests[i]);
    }
    REQUIRE(op.is_done());
    CHECK(op.wait_get(5s) == 10 * 40);
  }

  SECTION("batch 3: a read carrying a device slice is never split")
  {
    reactor_pool pool{{0, 0}, 3};
    // Nine host slices and one device slice: each reactor's 5-slice partition
    // would split at batch 3 if the read were host-only.
    CHECK(pool.dispatch(9, cucascade::io::io_priority::automatic, true) ==
          std::vector<std::size_t>{1, 1});
    CHECK(slice_counts(*pool.raw[0]) == std::vector<std::size_t>{5});
    CHECK(slice_counts(*pool.raw[1]) == std::vector<std::size_t>{5});
  }

  SECTION("batch 0 keeps one request per selected reactor")
  {
    reactor_pool pool{{0, 0}};
    CHECK(pool.context->range_batch_slices() == 0);
    CHECK(pool.dispatch(10) == std::vector<std::size_t>{1, 1});
  }
}

// ===========================================================================
// Writes
// ===========================================================================

namespace {

class fake_writable_object final : public cucascade::io::io_object {
 public:
  fake_writable_object(std::string path, std::size_t size, bool writable)
    : _path(std::move(path)), _size(size), _writable(writable)
  {
  }

  [[nodiscard]] std::string const& raw_file_cache_id() const noexcept override { return _path; }
  [[nodiscard]] std::string const& object_path() const noexcept override { return _path; }
  [[nodiscard]] std::size_t size() const noexcept override
  {
    return _size.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool writable() const noexcept override { return _writable; }
  void note_written(std::size_t end) const noexcept override
  {
    if (_writable) cucascade::io::atomic_store_max(_size, end);
  }

 private:
  std::string _path;
  mutable std::atomic<std::size_t> _size;
  bool _writable;
};

struct fake_write_config {
  [[nodiscard]] std::size_t min_alignment_requirement() const noexcept { return 1; }
  [[nodiscard]] std::size_t merge_gap_size() const noexcept { return 0; }

  std::size_t n_max_concurrent_scans{0};
  std::size_t range_batch_slices{0};
  std::size_t write_split_bytes{0};
};

/** A reactor modelling io_write_reactor_c that only records what it is given. */
class fake_write_reactor {
 public:
  using io_object_type      = fake_writable_object;
  using reactor_config_type = fake_write_config;

  explicit fake_write_reactor(fake_write_config config = {}, std::size_t backlog = 0)
    : config(config), backlog(backlog)
  {
  }

  [[nodiscard]] fake_write_config const& get_config() const noexcept { return config; }

  void enqueue(std::unique_ptr<cucascade::io::grouped_io_request> request) noexcept
  {
    requests.push_back(std::move(request));
  }

  [[nodiscard]] std::size_t queued_bytes() const noexcept { return backlog; }
  [[nodiscard]] std::size_t staging_block_size() const noexcept { return 0; }

  std::size_t host_read(fake_writable_object const&, std::size_t, std::size_t size, std::uint8_t*)
  {
    return size;
  }

  std::size_t host_write(fake_writable_object const& object,
                         std::size_t offset,
                         std::size_t size,
                         std::uint8_t const*)
  {
    object.note_written(offset + size);
    return size;
  }

  static void flush(fake_writable_object const&) { ++flushes; }

  void start() {}
  void shutdown() {}
  void interrupt() {}

  [[nodiscard]] static std::unique_ptr<fake_writable_object> create_io_object(std::string path)
  {
    return std::make_unique<fake_writable_object>(std::move(path), 4096, false);
  }

  [[nodiscard]] static std::unique_ptr<fake_writable_object> create_io_object_for_write(
    std::string path, cucascade::io::write_open_options)
  {
    return std::make_unique<fake_writable_object>(std::move(path), 0, true);
  }

  [[nodiscard]] static bool supports(std::string_view) { return true; }

  [[nodiscard]] static std::vector<cucascade::io::byte_range> align_and_coalesce(
    std::span<cucascade::io::byte_range const> ranges, std::optional<std::size_t>)
  {
    return {ranges.begin(), ranges.end()};
  }

  static inline std::atomic<int> flushes{0};

  fake_write_config config;
  std::size_t backlog;
  std::vector<std::unique_ptr<cucascade::io::grouped_io_request>> requests;
};

static_assert(cucascade::io::io_reactor_c<fake_write_reactor>);
static_assert(cucascade::io::io_write_reactor_c<fake_write_reactor>);
static_assert(!cucascade::io::io_write_reactor_c<fake_reactor>);
static_assert(cucascade::io::reactor_write_traits<fake_write_reactor>::supports_device_write);
static_assert(!cucascade::io::reactor_write_traits<fake_reactor>::supports_device_write);

class fake_write_context final : public cucascade::io::templated_ioctx<fake_write_reactor> {
 public:
  using templated_ioctx::_reactors;
  using templated_ioctx::templated_ioctx;

  [[nodiscard]] cucascade::io::io_context_type type() const noexcept override
  {
    return cucascade::io::io_context_type::uring;
  }
};

[[nodiscard]] std::unique_ptr<fake_write_context> make_write_context(
  std::vector<std::size_t> const& backlogs, fake_write_config config = {})
{
  std::vector<std::unique_ptr<fake_write_reactor>> reactors;
  for (auto const backlog : backlogs) {
    reactors.push_back(std::make_unique<fake_write_reactor>(config, backlog));
  }
  return std::make_unique<fake_write_context>(std::move(reactors));
}

template <class Sender>
[[nodiscard]] std::errc error_code_of(Sender&& sender)
{
  try {
    if constexpr (std::is_void_v<decltype(cucascade::io::sync_wait(
                    std::forward<Sender>(sender)))>) {
      cucascade::io::sync_wait(std::forward<Sender>(sender));
    } else {
      std::ignore = cucascade::io::sync_wait(std::forward<Sender>(sender));
    }
  } catch (std::system_error const& error) {
    return static_cast<std::errc>(error.code().value());
  } catch (...) {
  }
  return std::errc{};
}

}  // namespace

TEST_CASE("a reactor without writes reports not_supported for every write API",
          "[io][templated_ioctx][write]")
{
  std::vector<std::unique_ptr<fake_reactor>> reactors;
  reactors.push_back(std::make_unique<fake_reactor>());
  fake_context context{std::move(reactors)};
  CHECK_FALSE(context.supports_write());
  CHECK_FALSE(context.supports_device_write());

  try {
    std::ignore = context.open_io_object_for_write("file:/tmp/x");
    FAIL("opened for writing without write support");
  } catch (std::system_error const& error) {
    CHECK(error.code() == std::errc::not_supported);
  }

  fake_object object{"fake", 4096};
  std::uint8_t byte{};
  CHECK_THROWS_AS(context.host_write(object, 0, 1, &byte), std::system_error);
  CHECK(error_code_of(context.host_write_async(object, 0, 1, &byte)) == std::errc::not_supported);
  CHECK(error_code_of(context.flush_async(object)) == std::errc::not_supported);
  std::vector<cucascade::io::prepared_io_slice> slices;
  slices.push_back(cucascade::io::make_host_write_slice(cucascade::io::range{0, 1}, &byte));
  CHECK(error_code_of(context.mixed_writev_async_io(object, std::move(slices))) ==
        std::errc::not_supported);
}

TEST_CASE("native admission rejects foreign reads and releases zero and overlapping writes",
          "[io][templated_ioctx][io_sender][write]")
{
  using namespace cucascade::io;
  auto context = make_write_context({0});
  std::uint8_t byte{};
  int rejected = 0;
  auto cb      = std::make_shared<prepared_io_completion>([&](auto, bool ok) noexcept {
    if (!ok) ++rejected;
  });
  std::vector<prepared_io_slice> slices;
  SECTION("foreign read")
  {
    auto object = std::make_shared<fake_object>("other", 1);
    slices.emplace_back(range{0, 1}, host_buffer{&byte}).on_complete = cb;
    auto sender = context->mixed_readv_async_io(*object, std::move(slices));
    CHECK(rejected == 1);
    CHECK_THROWS_AS(cucascade::test::sync_wait_for(std::move(sender), 2s), std::invalid_argument);
    CHECK(context->attribution_snapshot().error_count == 1);
  }
  SECTION("empty write")
  {
    auto object = context->open_io_object_for_write("fake");
    slices.push_back(make_host_write_slice(range{0, 0}, &byte));
    slices.back().on_complete = cb;
    auto sender               = context->mixed_writev_async_io(*object, std::move(slices));
    CHECK(rejected == 1);
    CHECK(cucascade::test::sync_wait_for(std::move(sender), 2s) == 0);
    CHECK(context->attribution_snapshot().error_count == 0);
  }
  SECTION("zero slice followed by two overlapping writes")
  {
    auto object = context->open_io_object_for_write("fake");
    for (std::size_t size : {0U, 1U, 1U}) {
      slices.push_back(make_host_write_slice(range{0, size}, &byte));
      slices.back().on_complete = cb;
    }
    auto sender = context->mixed_writev_async_io(*object, std::move(slices));
    CHECK(rejected == 3);
    CHECK_THROWS_AS(cucascade::test::sync_wait_for(std::move(sender), 2s), std::invalid_argument);
    CHECK(context->attribution_snapshot().error_count == 1);
  }
  CHECK(context->_reactors.front()->requests.empty());
}

TEST_CASE("native public write setup failures are charged exactly once (CE-1)",
          "[io][templated_ioctx][io_sender]")
{
  using namespace cucascade::io;
  auto context = make_write_context({0});
  context->set_attribution_role(io_attribution_role::disk_spill);
  auto& global = global_attribution_ledger(context->attribution_role());
  auto object  = context->open_io_object_for_write("long-path-for-invalidation-allocation");
  std::uint8_t byte{};
  auto write = [&] { return context->host_write_async(*object, 0, 1, &byte); };
  std::size_t attempts;
  {
    cucascade::test::scoped_allocation_counter control;
    auto unstarted = write();
    attempts       = control.attempts();
  }
  REQUIRE(attempts > 1);
  for (std::size_t k = 1; k <= attempts; ++k) {
    CAPTURE(k);
    auto before        = context->attribution_snapshot();
    auto global_before = global.snapshot();
    native_result result;
    std::size_t failed;
    {
      cucascade::test::scoped_allocation_counter alloc;
      alloc.fail_from(k);
      auto sender = write();
      failed      = alloc.failed();
      alloc.fail_from(0);
      if (detail::is_inline_error(sender)) {
        auto op = stdexec::connect(std::move(sender), native_receiver{result});
        stdexec::start(op);
      }
    }
    REQUIRE(failed > 0);
    CHECK(context->_reactors.front()->requests.empty());
    CHECK(result.terminals == 1);
    CHECK(result.error);
    for (auto delta :
         {context->attribution_snapshot() - before, global.snapshot() - global_before}) {
      CHECK(delta.error_count == 1);
      CHECK(delta.canceled_count == 0);
    }
  }
}

TEST_CASE("native request admission and start settle once at each allocation failure (CE-1)",
          "[io][templated_ioctx][io_sender]")
{
  using namespace cucascade::io;
  auto const kind = GENERATE(io_op_kind::read, io_op_kind::write, io_op_kind::flush);
  fake_write_config config;
  config.write_split_bytes = write_granule();
  auto context             = make_write_context({0}, config);
  auto object              = std::make_shared<fake_writable_object>("fake", 1, true);
  auto& requests           = context->_reactors.front()->requests;
  requests.reserve(1);  // no test allocations in noexcept enqueue
  std::uint8_t byte{};
  std::vector<std::uint8_t> bulk(write_granule() + 1);

  auto run = [&](std::size_t n, bool sustained) {
    CAPTURE(static_cast<unsigned>(kind), n, sustained);
    requests.clear();
    auto const before = context->attribution_snapshot();
    std::vector<prepared_io_slice> slices;
    int callbacks    = 0;
    bool callback_ok = false;
    if (kind != io_op_kind::flush) {
      slices.push_back(kind == io_op_kind::write
                         ? make_host_write_slice(range{0, 1}, &byte)
                         : prepared_io_slice{range{0, 1}, host_buffer{&byte}});
      slices.back().on_complete =
        std::make_shared<prepared_io_completion>([&](auto, bool ok) noexcept {
          ++callbacks;
          callback_ok = ok;
        });
      if (kind == io_op_kind::write) {
        auto cb = slices.front().on_complete;
        slices.push_back(make_host_write_slice(range{write_granule(), bulk.size()}, bulk.data()));
        slices.back().on_complete = std::move(cb);
      }
    }

    native_result result;
    std::size_t attempts{};
    std::size_t failures{};
    bool accounting_ok{};
    {
      cucascade::test::scoped_allocation_counter alloc;
      if (sustained) {
        alloc.fail_from(n);
      } else {
        alloc.fail_at(n);
      }
      auto start = [&](auto sender) {
        auto op = stdexec::connect(std::move(sender), native_receiver{result});
        stdexec::start(op);
        if (!requests.empty()) {
          auto& request = *requests.front();
          auto parts    = request.slices.size();
          while (parts-- != 0) {
            auto slice = request.take_front();
            if (slice.on_complete) { (*slice.on_complete)({}, true); }
            request.coordinator->on_complete();
          }
        }
      };
      if (kind == io_op_kind::read) {
        start(context->mixed_readv_async_io(*object, std::move(slices)));
      } else if (kind == io_op_kind::write) {
        start(context->mixed_writev_async_io(*object, std::move(slices)));
      } else {
        start(context->flush_async_io(*object, io_priority::high));
      }
      attempts      = alloc.attempts();
      failures      = alloc.failed();
      accounting_ok = alloc.accounting_ok();
    }
    CHECK(accounting_ok);
    CHECK(result.terminals == 1);
    CHECK_FALSE(result.stopped);
    CHECK_FALSE(result.canceled);
    CHECK(callbacks == (kind == io_op_kind::flush   ? 0
                        : kind == io_op_kind::write ? (n == 0 ? 3 : 2)
                                                    : 1));
    auto const delta = context->attribution_snapshot() - before;
    CHECK(delta.canceled_count == 0);
    if (n != 0) {
      CHECK(failures >= 1);
      REQUIRE(result.error);
      CHECK_THROWS_AS(std::rethrow_exception(result.error), std::bad_alloc);
      CHECK(requests.empty());
      CHECK_FALSE(callback_ok);
      CHECK(delta.error_count == 1);
    } else {
      CHECK(failures == 0);
      CHECK_FALSE(result.error);
      CHECK(result.bytes == (kind == io_op_kind::flush   ? 0U
                             : kind == io_op_kind::write ? 1 + bulk.size()
                                                         : 1U));
      CHECK(requests.size() == 1);
      CHECK(callback_ok == (kind != io_op_kind::flush));
      CHECK(delta.error_count == 0);
    }
    return attempts;
  };

  auto const attempts = run(0, false);
  REQUIRE(attempts > 0);
  for (std::size_t n = 1; n <= attempts; ++n) {
    run(n, true);
    run(n, false);
  }
}

TEST_CASE("write dispatch spreads unclamped write slices over two reactors",
          "[io][templated_ioctx][write]")
{
  auto context = make_write_context({1000, 10, 20, 500});
  CHECK(context->supports_write());
  CHECK(context->supports_device_write());
  auto object = context->open_io_object_for_write("fake");
  REQUIRE(object->writable());

  std::array<std::uint8_t, 64> host{};
  // A device pointer the fake reactor never dereferences.
  auto* device = reinterpret_cast<std::uint8_t const*>(std::uintptr_t{0x10000});
  std::vector<cucascade::io::write_slice> host_slices{{10000, 64, host.data()}};
  std::vector<cucascade::io::write_slice> device_slices{{20000, 300, device}, {50, 0, nullptr}};
  auto op = cucascade::test::start_sender(context->mixed_writev_async(
    *object, host_slices, device_slices, ::cuda::stream_ref{cudaStream_t{nullptr}}));

  auto& raw = context->_reactors;
  CHECK(raw[0]->requests.empty());
  REQUIRE(raw[1]->requests.size() == 1);
  REQUIRE(raw[2]->requests.size() == 1);
  CHECK(raw[3]->requests.empty());

  for (auto* reactor : {raw[1].get(), raw[2].get()}) {
    auto& request = *reactor->requests.front();
    CHECK(request.priority == cucascade::io::io_priority::high);
    for (auto const& slice : request.slices) {
      CHECK(slice.is_write());
      CHECK(slice.on_complete == nullptr);
      if (slice.has_device_request()) {
        CHECK(slice.rng.offset == 20000);
        CHECK(slice.rng.size == 300);
        CHECK(slice.d_buffer.device_id >= 0);
      } else {
        // Past the object's size, and still not clamped.
        CHECK(slice.rng.offset == 10000);
        CHECK(slice.rng.size == 64);
      }
    }
  }
  CHECK_FALSE(op.is_done());
  complete_request(*raw[1]->requests.front());
  complete_request(*raw[2]->requests.front());
  CHECK(op.wait_get(5s) == 364);
}

TEST_CASE("write_split_bytes cuts large write slices at aligned boundaries",
          "[io][templated_ioctx][write]")
{
  auto const granule = cucascade::io::write_granule();
  fake_write_config config;
  config.write_split_bytes = 2 * granule + 100;  // rounded down to 2 granules
  auto context             = make_write_context({0, 0}, config);
  CHECK(context->write_split_bytes() == 2 * granule + 100);
  auto object = context->open_io_object_for_write("fake");

  std::vector<std::uint8_t> source(5 * granule);
  auto op = cucascade::test::start_sender(
    context->host_write_async(*object, 100, 5 * granule, source.data()));

  std::vector<cucascade::io::prepared_io_slice> pieces;
  for (auto& reactor : context->_reactors) {
    for (auto& request : reactor->requests) {
      for (auto const& slice : request->slices) {
        pieces.push_back(slice);
      }
    }
  }
  std::sort(pieces.begin(), pieces.end(), [](auto const& lhs, auto const& rhs) {
    return lhs.offset() < rhs.offset();
  });
  REQUIRE(pieces.size() == 3);
  CHECK(pieces[0].rng.offset == 100);
  CHECK(pieces[0].rng.end() == 2 * granule);
  CHECK(pieces[1].rng.offset == 2 * granule);
  CHECK(pieces[1].rng.size == 2 * granule);
  CHECK(pieces[2].rng.offset == 4 * granule);
  CHECK(pieces[2].rng.end() == 5 * granule + 100);
  for (auto const& piece : pieces) {
    CHECK(std::get<std::uint8_t*>(piece.h_buffer.buffer) == source.data() + (piece.offset() - 100));
  }

  for (auto& reactor : context->_reactors) {
    for (auto& request : reactor->requests) {
      complete_request(*request);
    }
  }
  CHECK(op.wait_get(5s) == 5 * granule);
}

TEST_CASE("flush_async queues one flush slice on one reactor", "[io][templated_ioctx][write]")
{
  auto context = make_write_context({50, 5, 7});
  auto object  = context->open_io_object_for_write("fake");
  auto op =
    cucascade::test::start_sender(context->flush_async(*object, cucascade::io::io_priority::low));

  std::size_t requests = 0;
  for (auto& reactor : context->_reactors) {
    for (auto& request : reactor->requests) {
      ++requests;
      REQUIRE(request->slices.size() == 1);
      CHECK(request->slices.front().is_flush());
      CHECK(request->slices.front().rng.empty());
      CHECK(request->priority == cucascade::io::io_priority::low);
      CHECK(request->coordinator->bytes_requested() == 0);
      complete_request(*request);
    }
  }
  CHECK(requests == 1);
  CHECK_NOTHROW(op.wait_get(5s));

  auto const before = fake_write_reactor::flushes.load();
  context->flush(*object);
  CHECK(fake_write_reactor::flushes.load() == before + 1);
}

TEST_CASE("synchronous writes run on the caller and grow the size", "[io][templated_ioctx][write]")
{
  auto context = make_write_context({0});
  auto object  = context->open_io_object_for_write("fake");
  std::array<std::uint8_t, 16> bytes{};
  CHECK(context->host_write(*object, 1000, bytes.size(), bytes.data()) == bytes.size());
  CHECK(object->size() == 1016);
  CHECK(context->_reactors.front()->requests.empty());
}

TEST_CASE("writes to a read-only object are bad_file_descriptor", "[io][templated_ioctx][write]")
{
  auto context = make_write_context({0});
  auto object  = context->open_io_object("fake");
  REQUIRE_FALSE(object->writable());
  std::array<std::uint8_t, 4> bytes{};
  CHECK(error_code_of(context->host_write_async(*object, 0, bytes.size(), bytes.data())) ==
        std::errc::bad_file_descriptor);
  std::vector<cucascade::io::prepared_io_slice> slices;
  slices.push_back(cucascade::io::make_host_write_slice(cucascade::io::range{0, 4}, bytes.data()));
  CHECK(error_code_of(context->mixed_writev_async_io(*object, std::move(slices))) ==
        std::errc::bad_file_descriptor);
  CHECK(error_code_of(context->flush_async(*object)) == std::errc::bad_file_descriptor);
  CHECK(context->_reactors.front()->requests.empty());
}

TEST_CASE("validate_write_slices enforces the write slice invariants",
          "[io][templated_ioctx][write]")
{
  using cucascade::io::make_device_write_slice;
  using cucascade::io::make_host_write_slice;
  using cucascade::io::prepared_io_slice;
  using cucascade::io::range;
  using cucascade::io::validate_write_slices;

  std::array<std::uint8_t, 64> host{};
  auto* device      = reinterpret_cast<std::uint8_t const*>(std::uintptr_t{0x10000});
  auto const stream = ::cuda::stream_ref{cudaStream_t{nullptr}};

  std::vector<prepared_io_slice> good{make_host_write_slice(range{100, 10}, host.data()),
                                      make_device_write_slice(range{0, 100}, device, stream)};
  CHECK(validate_write_slices(good) == 110);

  auto rejects = [](std::vector<prepared_io_slice> const& slices) {
    CHECK_THROWS_AS(validate_write_slices(slices), std::invalid_argument);
  };
  rejects({make_host_write_slice(range{0, 10}, host.data()),
           make_host_write_slice(range{9, 10}, host.data())});
  rejects({make_host_write_slice(range{0, 0}, host.data())});
  rejects({prepared_io_slice{range{0, 10}, cucascade::io::host_buffer{host.data()}}});
  rejects({cucascade::io::make_flush_slice()});
  auto both     = make_host_write_slice(range{0, 10}, host.data());
  both.d_buffer = cucascade::io::device_buffer{host.data(), stream};
  rejects({both});
  rejects(
    {make_host_write_slice(range{std::numeric_limits<std::size_t>::max() - 4, 10}, host.data())});
}

TEST_CASE("io_op_request raises the object size for writes only", "[io][templated_ioctx][write]")
{
  auto object      = std::make_shared<fake_writable_object>("fake", 100, true);
  auto coordinator = std::make_shared<cucascade::io::grouped_coordinator>(0, 2);

  cucascade::io::io_op_request read;
  read.obj         = object;
  read.coordinator = coordinator;
  read.io_rng      = cucascade::io::range{0, 5000};
  read.finish_success();
  CHECK(object->size() == 100);

  cucascade::io::io_op_request write;
  write.obj         = object;
  write.coordinator = coordinator;
  write.kind        = cucascade::io::io_op_kind::write;
  write.io_rng      = cucascade::io::range{4000, 1000};
  write.finish_success();
  CHECK(object->size() == 5000);
}

namespace {

using namespace std::chrono_literals;

/// What the threaded reactors of one test saw; shared with the test, so it outlives them.
struct threaded_record {
  /// Opened by the test once it is ready for the reactors to serve their requests.
  std::promise<void> open;
  std::shared_future<void> opened{open.get_future().share()};
  std::atomic<int> destroyed{0};
  /// Destroyed on the reactor's own worker, or before that worker had exited.
  std::atomic<int> destroyed_on_worker{0};
  std::atomic<int> destroyed_while_running{0};
  /// Requests served (counted by each worker after it settled the request).
  std::atomic<int> served{0};
};

/// A reactor whose worker thread settles each request and then, like the real reactors, goes on
/// using its own state.
class threaded_reactor {
 public:
  using io_object_type      = fake_object;
  using reactor_config_type = fake_config;

  explicit threaded_reactor(std::shared_ptr<threaded_record> record) : _record(std::move(record)) {}

  ~threaded_reactor()
  {
    if (on_worker_thread()) _record->destroyed_on_worker.fetch_add(1);
    if (_worker.joinable() && !_exited.load()) _record->destroyed_while_running.fetch_add(1);
    shutdown();
    _record->served.fetch_add(_served);
    _record->destroyed.fetch_add(1);
  }

  threaded_reactor(threaded_reactor const&)            = delete;
  threaded_reactor& operator=(threaded_reactor const&) = delete;

  [[nodiscard]] fake_config const& get_config() const noexcept { return _config; }

  void enqueue(std::unique_ptr<cucascade::io::grouped_io_request> request) noexcept
  {
    {
      std::lock_guard lock(_mutex);
      _queue.push_back(std::move(request));
    }
    _ready.notify_one();
  }

  [[nodiscard]] std::size_t queued_bytes() const noexcept { return 0; }

  [[nodiscard]] std::size_t staging_block_size() const noexcept { return 0; }

  std::size_t host_read(fake_object const&, std::size_t, std::size_t size, std::uint8_t*) const
  {
    return size;
  }

  void start()
  {
    _worker = std::jthread([this](std::stop_token const& stop) { run(stop); });
  }

  /// Joins the worker: throws std::system_error when called on it.
  void shutdown()
  {
    if (_worker.joinable()) {
      _worker.request_stop();
      _worker.join();
    }
  }

  void interrupt() {}

  [[nodiscard]] bool on_worker_thread() const noexcept
  {
    return _worker.get_id() == std::this_thread::get_id();
  }

  [[nodiscard]] static std::unique_ptr<fake_object> create_io_object(std::string path)
  {
    return std::make_unique<fake_object>(std::move(path), 4096);
  }

  [[nodiscard]] static bool supports(std::string_view) { return true; }

  [[nodiscard]] static std::vector<cucascade::io::byte_range> align_and_coalesce(
    std::span<cucascade::io::byte_range const> ranges, std::optional<std::size_t>)
  {
    return {ranges.begin(), ranges.end()};
  }

 private:
  void run(std::stop_token const& stop)
  {
    std::ignore = _record->opened.wait_for(30s);
    std::unique_lock lock(_mutex);
    while (_ready.wait(lock, stop, [this] { return !_queue.empty(); })) {
      auto request = std::move(_queue.front());
      _queue.pop_front();
      lock.unlock();
      complete_request(*request);  // an inline continuation runs here
      request.reset();
      ++_served;
      lock.lock();
    }
    _exited.store(true);
  }

  std::shared_ptr<threaded_record> _record;
  fake_config _config;
  std::mutex _mutex;
  std::condition_variable_any _ready;
  std::deque<std::unique_ptr<cucascade::io::grouped_io_request>> _queue;
  int _served{0};
  std::atomic<bool> _exited{false};
  std::jthread _worker;
};

static_assert(cucascade::io::io_reactor_c<threaded_reactor>);

class threaded_context final : public cucascade::io::templated_ioctx<threaded_reactor> {
 public:
  using templated_ioctx::templated_ioctx;

  [[nodiscard]] cucascade::io::io_context_type type() const noexcept override
  {
    return cucascade::io::io_context_type::uring;
  }
};

}  // namespace

TEST_CASE("an ioctx dropped by a continuation on its own worker hands its reactors off",
          "[io][templated_ioctx]")
{
  constexpr int n_reactors = 2;
  auto record              = std::make_shared<threaded_record>();
  std::vector<std::unique_ptr<threaded_reactor>> reactors;
  for (int i = 0; i < n_reactors; ++i) {
    reactors.push_back(std::make_unique<threaded_reactor>(record));
  }
  auto context = std::make_shared<threaded_context>(std::move(reactors));
  context->start();
  auto object = std::make_shared<fake_object>("fake", 4096);

  std::uint8_t byte{};
  std::vector<cucascade::io::prepared_io_slice> slices;
  slices.emplace_back(cucascade::io::range{0, 64}, cucascade::io::host_buffer{&byte});
  auto read = context->mixed_readv_async_io(*object, std::move(slices));

  // The continuation holds the only reference and drops it on the worker that settles the read.
  std::thread::id settled_on;
  auto done = cucascade::test::start_sender(
    std::move(read) |
    stdexec::then([context = std::move(context), &settled_on](std::size_t bytes) mutable {
      settled_on = std::this_thread::get_id();
      context.reset();
      return bytes;
    }));
  record->open.set_value();
  REQUIRE(done.wait_get(10s) == 64);
  CHECK(settled_on != std::this_thread::get_id());

  // The reactors are destroyed elsewhere, once their workers (the settling one included, which
  // went on to count the request) have exited.
  auto const deadline = std::chrono::steady_clock::now() + 10s;
  while (record->destroyed.load() < n_reactors && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  REQUIRE(record->destroyed.load() == n_reactors);
  CHECK(record->destroyed_on_worker.load() == 0);
  CHECK(record->destroyed_while_running.load() == 0);
  CHECK(record->served.load() == 1);
}
