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

#include <cucascade/error.hpp>
#include <cucascade/exec/cuda_event_completion_poll.hpp>
#include <cucascade/io/io_request.hpp>

#include <catch2/catch_all.hpp>

#include <atomic>
#include <chrono>
#include <exception>
#include <memory>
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
}
