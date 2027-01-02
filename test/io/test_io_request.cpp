/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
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

#include <cucascade/error.hpp>
#include <cucascade/exec/cuda_event_completion_poll.hpp>
#include <cucascade/io/io_request.hpp>

#include <catch2/catch_all.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

using cucascade::io::grouped_coordinator;
using cucascade::io::io_op_request;
using cucascade::io::prepared_io_completion;
using namespace std::chrono_literals;

TEST_CASE("an empty grouped coordinator is ready with zero bytes", "[io][coordinator]")
{
  grouped_coordinator coordinator{0, 0};
  auto future = coordinator.get_future();
  CHECK(future.is_ready());
  CHECK(std::move(future).get(2s) == 0);
}

TEST_CASE("slice expansion adds credits before children complete", "[io][coordinator]")
{
  grouped_coordinator coordinator{4096, 1};
  auto future = coordinator.get_future();
  coordinator.add_tasks(3);
  CHECK(coordinator.tasks_remaining() == 4);
  std::vector<std::jthread> completions;
  completions.reserve(4);
  for (int i = 0; i < 4; ++i) {
    completions.emplace_back([&] { coordinator.on_complete(); });
  }
  for (auto& completion : completions) {
    completion.join();
  }
  CHECK(future.is_ready());
  CHECK(std::move(future).get(2s) == 4096);
}

TEST_CASE("the last native credit closes the stop window before future retrieval (CE-3)",
          "[io][coordinator][io_sender]")
{
  grouped_coordinator coordinator{64, 1};
  coordinator.on_complete();
  coordinator.request_stop();
  CHECK(coordinator.tasks_remaining() == 0);
  CHECK_FALSE(coordinator.stop_requested());
  CHECK(coordinator.get_future().get(2s) == 64);
  CHECK_FALSE(coordinator.settled_as_stopped());
}

TEST_CASE("stop before drain wins over an earlier backend cancellation (CE-3)",
          "[io][coordinator][io_sender]")
{
  grouped_coordinator coordinator{64, 2};
  auto future = coordinator.get_future();
  coordinator.report_error(std::make_error_code(std::errc::operation_canceled));
  coordinator.request_stop();
  CHECK_FALSE(future.is_ready());
  coordinator.on_complete();
  CHECK(std::move(future).get(2s) == 0);
  CHECK(coordinator.settled_as_stopped());
}

TEST_CASE("draining native credits can upgrade a stop to a real failure (CE-3)",
          "[io][coordinator][io_sender]")
{
  grouped_coordinator coordinator{64, 2};
  auto future = coordinator.get_future();
  coordinator.request_stop();
  CHECK_FALSE(coordinator.should_continue());
  coordinator.report_stopped();
  CHECK_FALSE(future.is_ready());

  SECTION("ordinary error")
  {
    coordinator.report_error(std::make_exception_ptr(std::runtime_error("late failure")));
    CHECK_THROWS_WITH(std::move(future).get(2s), "late failure");
  }
  SECTION("fatal CUDA status")
  {
    coordinator.report_error(cudaErrorECCUncorrectable);
    CHECK_THROWS_AS(std::move(future).get(2s), cucascade::cuda_status_error);
  }
  CHECK(coordinator.has_error());
  CHECK_FALSE(coordinator.settled_as_stopped());
}

TEST_CASE("the first error stops dispatch but fulfillment waits for drain", "[io][coordinator]")
{
  grouped_coordinator coordinator{128, 2};
  auto future = coordinator.get_future();
  auto error  = std::make_exception_ptr(std::runtime_error("first physical read failed"));
  coordinator.report_error(error);
  CHECK_FALSE(coordinator.should_continue());
  CHECK(coordinator.has_error());
  CHECK(coordinator.tasks_remaining() == 1);
  CHECK_FALSE(future.is_ready());
  coordinator.on_complete();
  CHECK(future.is_ready());
  CHECK_THROWS_WITH(std::move(future).get(2s), "first physical read failed");
}

TEST_CASE("a fatal CUDA failure is not masked by an ordinary first error", "[io][coordinator]")
{
  auto const status = GENERATE(cudaErrorIllegalAddress,
                               cudaErrorECCUncorrectable,
                               cudaErrorContextIsDestroyed,
                               cudaErrorUnknown);
  // Either order: an ordinary error first, or the terminal one first and an ordinary one after.
  auto const terminal_first = GENERATE(false, true);
  CAPTURE(terminal_first);
  grouped_coordinator coordinator{128, 3};
  auto future         = coordinator.get_future();
  auto const ordinary = std::make_exception_ptr(std::runtime_error("ordinary read failure"));
  if (terminal_first) {
    coordinator.report_error(status);
    coordinator.report_error(ordinary);
  } else {
    coordinator.report_error(ordinary);
    coordinator.report_error(
      std::make_exception_ptr(cucascade::cuda_status_error(status, "device error")));
  }
  // A later non-terminal CUDA error does not replace it either.
  coordinator.report_error(cudaErrorMemoryAllocation);
  REQUIRE(future.is_ready());
  try {
    std::ignore = std::move(future).get(2s);
    FAIL("the request resolved despite its errors");
  } catch (cucascade::cuda_status_error const& error) {
    CHECK(error.error_code() == status);
  }
}

TEST_CASE("the CUDA statuses documented as terminal are the ones classified so",
          "[io][coordinator]")
{
  for (auto status : {cudaErrorIllegalAddress,
                      cudaErrorLaunchTimeout,
                      cudaErrorAssert,
                      cudaErrorHardwareStackError,
                      cudaErrorIllegalInstruction,
                      cudaErrorMisalignedAddress,
                      cudaErrorInvalidAddressSpace,
                      cudaErrorInvalidPc,
                      cudaErrorLaunchFailure,
                      cudaErrorMpsClientTerminated,
                      static_cast<cudaError_t>(226),
                      static_cast<cudaError_t>(721)}) {
    CAPTURE(static_cast<int>(status));
    CHECK(cucascade::terminal_cuda_status(status));
  }
  // Not terminal, or not in every form: cudaErrorExternalDevice (911) is terminal only when
  // reported asynchronously, which the status alone does not say.
  for (auto status : {cudaSuccess,
                      cudaErrorNotReady,
                      cudaErrorMemoryAllocation,
                      cudaErrorInvalidValue,
                      cudaErrorECCUncorrectable,
                      cudaErrorUnknown,
                      static_cast<cudaError_t>(911)}) {
    CAPTURE(static_cast<int>(status));
    CHECK_FALSE(cucascade::terminal_cuda_status(status));
  }
}

TEST_CASE("physical completion publishes cache state before the future", "[io][coordinator]")
{
  auto coordinator = std::make_shared<grouped_coordinator>(64, 1);
  auto future      = coordinator->get_future();
  std::atomic<bool> callback_ran{false};
  io_op_request operation;
  operation.coordinator = coordinator;
  operation.on_complete = std::make_shared<prepared_io_completion>(
    [&](std::span<cucascade::io::cache::cached_chunk* const>, bool success) noexcept {
      // Sampled inside the callback: the future must still be pending here.
      callback_ran.store(success && !future.is_ready(), std::memory_order_release);
    });
  operation.finish_success();
  CHECK(callback_ran.load(std::memory_order_acquire));
  CHECK(future.is_ready());
  CHECK(std::move(future).get(2s) == 64);
  CHECK(operation.terminal());
}

TEST_CASE("host-valid data is publishable even when its device copy fails", "[io][coordinator]")
{
  auto coordinator = std::make_shared<grouped_coordinator>(64, 1);
  auto future      = coordinator->get_future();
  std::atomic<bool> host_data_valid{false};
  io_op_request operation;
  operation.coordinator = coordinator;
  operation.on_complete = std::make_shared<prepared_io_completion>(
    [&](std::span<cucascade::io::cache::cached_chunk* const>, bool success) noexcept {
      host_data_valid.store(success, std::memory_order_release);
    });
  operation.finish_error(std::make_exception_ptr(std::runtime_error("H2D event failed")), true);
  CHECK(host_data_valid.load(std::memory_order_acquire));
  CHECK(future.is_ready());
  CHECK_THROWS_WITH(std::move(future).get(2s), "H2D event failed");
}

TEST_CASE("cached copy lanes keep device identity and wait for installed callbacks",
          "[io][coordinator][cache]")
{
  using namespace cucascade::exec;
  struct pending_callback {
    cudaStreamCallback_t fn{};
    void* data{};
  } pending;
  auto const stream = reinterpret_cast<cudaStream_t>(&pending);
  detail::completion_cuda_api api;
  api.add_callback = [](cudaStream_t s, cudaStreamCallback_t fn, void* data, unsigned) {
    auto& first = *reinterpret_cast<pending_callback*>(s);
    if (first.fn) { return cudaErrorInvalidValue; }
    first = {fn, data};
    return cudaSuccess;
  };
  api.synchronize = [](cudaStream_t) { return cudaErrorIllegalAddress; };
  cuda_event_completion_poll poll(api);
  auto& lane = detail::device_lanes::get(poll, stream, 0);
  CHECK(&lane != &detail::device_lanes::get(poll, stream, 1));
  CHECK(&lane == &detail::device_lanes::get(poll, stream, 0));
  int retired = 0;
  for (auto status : {cudaSuccess, cudaErrorIllegalAddress}) {
    auto sub = lane.begin();
    sub.on_retire([&](cudaError_t) noexcept { ++retired; });
    CHECK(sub.commit() == status);
    if (status != cudaSuccess) { detail::device_lanes::publish_failure(lane, status); }
  }
  CHECK(detail::device_lanes::drain(poll) == 0);
  pending.fn(stream, cudaErrorIllegalAddress, pending.data);
  CHECK(detail::device_lanes::drain(poll) == 2);
  CHECK(detail::device_lanes::drain(poll) == 0);
  CHECK(retired == 2);
}

TEST_CASE("lane commit reports sync failure and keeps the original installation error",
          "[io][coordinator][cache]")
{
  using namespace cucascade::exec;
  auto const cached       = GENERATE(false, true);
  cudaError_t sync_status = cudaErrorECCUncorrectable;
  auto const stream       = reinterpret_cast<cudaStream_t>(&sync_status);
  detail::completion_cuda_api api;
  api.add_callback = [](cudaStream_t, cudaStreamCallback_t, void*, unsigned) {
    return cudaErrorMemoryAllocation;
  };
  api.synchronize = [](cudaStream_t s) { return *reinterpret_cast<cudaError_t*>(s); };

  cuda_event_completion_poll poll(api);
  auto& lane  = cached ? detail::device_lanes::get(poll, stream, 0) : poll.lane_for(stream);
  int retired = 0;
  cudaError_t observed = cudaSuccess;
  {
    auto sub = lane.begin();
    sub.on_retire([&](cudaError_t status) noexcept {
      ++retired;
      observed = status;
    });
    auto const rc = sub.commit();
    CHECK(rc == cudaErrorECCUncorrectable);
    CHECK(sub.commit() == rc);
    if (cached) { detail::device_lanes::publish_failure(lane, rc); }
  }
  CHECK(lane.enqueue_error() == cudaErrorMemoryAllocation);
  CHECK(lane.fault_error() == cudaErrorECCUncorrectable);
  CHECK(lane.drain() == 0);
  CHECK(retired == 0);
  sync_status = cudaSuccess;
  CHECK(lane.quiesce() == cudaSuccess);
  CHECK(retired == 1);
  CHECK(observed == (cached ? cudaErrorECCUncorrectable : cudaErrorMemoryAllocation));
  CHECK(lane.enqueue_error() == cudaErrorMemoryAllocation);
  CHECK(lane.fault_error() == cudaErrorECCUncorrectable);
  CHECK(lane.drain() == 0);
}

TEST_CASE("cached copy lane waits for proven DMA stop on non-terminal commit failure (B01)",
          "[io][coordinator][cache]")
{
  using namespace cucascade::exec;
  struct mock_stream_state {
    std::atomic<cudaError_t> query_status{cudaErrorNotReady};
  };

  SECTION("non-terminal failure retires only once stream query observes cudaSuccess")
  {
    mock_stream_state state{};
    auto const stream = reinterpret_cast<cudaStream_t>(&state);
    detail::completion_cuda_api api;
    api.add_callback = [](cudaStream_t, cudaStreamCallback_t, void*, unsigned) {
      return cudaErrorMemoryAllocation;
    };
    api.synchronize = [](cudaStream_t) { return cudaErrorUnknown; };
    api.query       = [](cudaStream_t s) {
      return reinterpret_cast<mock_stream_state*>(s)->query_status.load(std::memory_order_acquire);
    };

    cuda_event_completion_poll poll(api);
    auto& lane                  = detail::device_lanes::get(poll, stream, 0);
    cudaError_t observed_status = cudaSuccess;
    int retired                 = 0;
    {
      auto sub = lane.begin();
      sub.on_retire([&](cudaError_t st) noexcept {
        observed_status = st;
        ++retired;
      });
      auto const rc = sub.commit();
      REQUIRE(rc == cudaErrorUnknown);
      detail::device_lanes::publish_failure(lane, rc);
    }

    // DMA stop not yet proven: cudaErrorNotReady and non-terminal query errors
    // must keep the ticket pending so neither pins nor caller destinations drop.
    CHECK(detail::device_lanes::drain(poll) == 0);
    CHECK(retired == 0);

    state.query_status.store(cudaErrorInvalidValue, std::memory_order_release);
    CHECK(detail::device_lanes::drain(poll) == 0);
    CHECK(retired == 0);

    // Once stream query observes cudaSuccess, DMA is proven finished; retire with
    // the original failure status rather than masking it as success.
    state.query_status.store(cudaSuccess, std::memory_order_release);
    CHECK(detail::device_lanes::drain(poll) == 1);
    CHECK(retired == 1);
    CHECK(observed_status == cudaErrorUnknown);
    CHECK(detail::device_lanes::drain(poll) == 0);
  }

  SECTION("non-terminal failure also retires once stream query observes a terminal CUDA error")
  {
    mock_stream_state state{};
    auto const stream = reinterpret_cast<cudaStream_t>(&state);
    detail::completion_cuda_api api;
    api.add_callback = [](cudaStream_t, cudaStreamCallback_t, void*, unsigned) {
      return cudaErrorMemoryAllocation;
    };
    api.synchronize = [](cudaStream_t) { return cudaErrorUnknown; };
    api.query       = [](cudaStream_t s) {
      return reinterpret_cast<mock_stream_state*>(s)->query_status.load(std::memory_order_acquire);
    };

    cuda_event_completion_poll poll(api);
    auto& lane                  = detail::device_lanes::get(poll, stream, 0);
    cudaError_t observed_status = cudaSuccess;
    int retired                 = 0;
    {
      auto sub = lane.begin();
      sub.on_retire([&](cudaError_t st) noexcept {
        observed_status = st;
        ++retired;
      });
      auto const rc = sub.commit();
      REQUIRE(rc == cudaErrorUnknown);
      detail::device_lanes::publish_failure(lane, rc);
    }

    CHECK(detail::device_lanes::drain(poll) == 0);
    state.query_status.store(cudaErrorIllegalAddress, std::memory_order_release);
    CHECK(detail::device_lanes::drain(poll) == 1);
    CHECK(retired == 1);
    CHECK(observed_status == cudaErrorIllegalAddress);
  }

  SECTION(
    "ECCUncorrectable on tail query defers retirement until DMA stop then delivers ECC (CE-5)")
  {
    mock_stream_state state{};
    auto const stream = reinterpret_cast<cudaStream_t>(&state);
    detail::completion_cuda_api api;
    api.add_callback = [](cudaStream_t, cudaStreamCallback_t, void*, unsigned) {
      return cudaErrorMemoryAllocation;
    };
    api.synchronize = [](cudaStream_t s) {
      return reinterpret_cast<mock_stream_state*>(s)->query_status.load(
               std::memory_order_acquire) == cudaSuccess
               ? cudaSuccess
               : cudaErrorInvalidValue;
    };
    api.query = [](cudaStream_t s) {
      return reinterpret_cast<mock_stream_state*>(s)->query_status.load(std::memory_order_acquire);
    };

    cuda_event_completion_poll poll(api);
    auto& lane                  = detail::device_lanes::get(poll, stream, 0);
    cudaError_t observed_status = cudaSuccess;
    int retired                 = 0;
    {
      auto sub = lane.begin();
      sub.on_retire([&](cudaError_t st) noexcept {
        observed_status = st;
        ++retired;
      });
      auto const rc = sub.commit();
      CHECK(rc == cudaErrorInvalidValue);
      CHECK(lane.enqueue_error() == cudaErrorMemoryAllocation);
      detail::device_lanes::publish_failure(lane, rc);
    }

    // ECCUncorrectable is fatal for reporting priority, NOT proof that DMA stopped.
    state.query_status.store(cudaErrorECCUncorrectable, std::memory_order_release);
    CHECK(detail::device_lanes::drain(poll) == 0);
    CHECK(retired == 0);

    // A later successful query or synchronization confirms DMA stop without losing ECC.
    state.query_status.store(cudaSuccess, std::memory_order_release);
    if (GENERATE(false, true)) {
      CHECK(lane.quiesce() == cudaSuccess);
    } else {
      CHECK(detail::device_lanes::drain(poll) == 1);
    }
    CHECK(lane.enqueue_error() == cudaErrorMemoryAllocation);
    CHECK(lane.fault_error() == cudaErrorInvalidValue);
    CHECK(retired == 1);
    CHECK(observed_status == cudaErrorECCUncorrectable);
    CHECK(detail::device_lanes::drain(poll) == 0);
  }
}

TEST_CASE("native copy descriptor OOM preserves the host exception before DMA (CE-1)",
          "[io][coordinator][io_sender][gpu]")
{
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    std::ignore = cudaGetLastError();
    SKIP("requires a CUDA device");
  }
  auto const to_host = GENERATE(false, true);
  auto const fail_at = GENERATE(1U, 2U, 3U);  // dst, src, size arrays in device_copy_batch
  CAPTURE(to_host, fail_at);
  std::uint8_t byte{};
  iovec const entry{&byte, 1};
  std::span<iovec const> const host{&entry, 1};
  cucascade::io::range const range{0, 1};
  // Only the descriptor arrays are built. No copy may reach CUDA.
  cucascade::io::device_cpy_request request{
    range, cucascade::io::device_buffer{&byte, ::cuda::stream_ref{cudaStream_t{nullptr}}, device}};
  std::size_t failures{};
  cucascade::io::device_cpy_request::submit_result result;
  {
    cucascade::test::scoped_allocation_counter alloc;
    alloc.fail_from(fail_at);
    result   = to_host ? request.copy_to_host_async_detailed(range, host)
                       : request.copy_async_detailed(range, host);
    failures = alloc.failed();
  }
  CHECK(failures == 1);
  CHECK_FALSE(result.attempted);
  CHECK(result.status == cudaSuccess);
  REQUIRE(result.host_error);
  CHECK_THROWS_AS(std::rethrow_exception(result.host_error), std::bad_alloc);
}

TEST_CASE("grouped_coordinator preserves cuda_status_error code under sustained OOM (CE-7)",
          "[io][coordinator]")
{
  grouped_coordinator coordinator{64, 1};
  auto future               = coordinator.get_future();
  std::size_t failed_allocs = 0;
  {
    cucascade::test::scoped_allocation_counter alloc;
    alloc.fail_from(1);
    coordinator.report_error(cudaErrorIllegalAddress);
    failed_allocs = alloc.failed();
  }
  CHECK(failed_allocs >= 1);
  cudaError_t observed = cudaSuccess;
  try {
    std::ignore = std::move(future).get(2s);
    FAIL("expected cuda_status_error");
  } catch (cucascade::cuda_status_error const& e) {
    observed = e.error_code();
  }
  CHECK(observed == cudaErrorIllegalAddress);
}
