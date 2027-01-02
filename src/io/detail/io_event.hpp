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

#include <cuda_runtime_api.h>

#include <exception>
#include <string>
#include <tuple>

namespace cucascade::io::detail {

inline void check_cuda_status(cudaError_t status)
{
  if (status == cudaSuccess) { return; }
  std::ignore = cudaGetLastError();
  std::rethrow_exception(make_cuda_status_error_ptr(status, [status] {
    auto const* message = cudaGetErrorString(status);
    return std::string{"I/O CUDA error: "} + (message != nullptr ? message : "");
  }));
}

// Match the existing event pools, retaining raw creation and recording errors
// for the I/O coordinator even if the diagnostic cannot be allocated.
class io_event final {
 public:
  explicit io_event(unsigned flags = cudaEventDisableTiming)
  {
    check_cuda_status(cudaEventCreateWithFlags(&_event, flags));
  }
  ~io_event() noexcept { std::ignore = cudaEventDestroy(_event); }
  io_event(io_event const&)            = delete;
  io_event& operator=(io_event const&) = delete;

  [[nodiscard]] cudaEvent_t get() const noexcept { return _event; }
  [[nodiscard]] cudaError_t query_raw_status() const noexcept { return cudaEventQuery(_event); }
  [[nodiscard]] cudaError_t synchronize_no_throw() const noexcept
  {
    return cudaEventSynchronize(_event);
  }

 private:
  cudaEvent_t _event{};
};

}  // namespace cucascade::io::detail

// Test synchronization for injected stream failures. Wait for the worker to
// observe the fault before requesting stop, independent of poll latency.
namespace cucascade::io::uring::detail {
[[nodiscard]] bool stream_fault_observed_for_testing() noexcept;
}
namespace cucascade::io::cufile::detail {
[[nodiscard]] bool stream_fault_observed_for_testing() noexcept;
}
