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

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>

/**
 * @file reactor_test_hooks.hpp
 * @brief TESTING ONLY: observation points of the REST reactor's worker loop, so tests can
 *        assert scheduling invariants deterministically (e.g. that work queued during a pass
 *        starts in the same pass, without an extra blocking wait).
 */

namespace cucascade::io::rest::testing {

struct reactor_events {
  /// A data GET attempt was handed to the transport (worker thread): the object key, the
  /// attempt number (0 = first) and the worker's blocking-wait count at that moment.
  std::function<void(std::string_view key, std::size_t attempt, std::uint64_t waits)>
    on_get_started;
  /// A data GET attempt completed (worker thread), before any retry or follow-up is scheduled:
  /// key, attempt, HTTP status (0 = transport failure), wait count.
  std::function<void(
    std::string_view key, std::size_t attempt, unsigned status, std::uint64_t waits)>
    on_get_finished;
  /// Called right before a data GET is handed to the transport (worker thread); a throw is
  /// treated as a failure of the transport's submit.
  std::function<void(std::string_view key)> before_get_submit;
  /// Override device selection before checking a parked copy's stream. Called on the
  /// worker with true for shutdown synchronization. Return 0 for the real result.
  std::function<int(bool synchronize)> copy_device_error;
};

/// Install @p events (nullptr removes them).  Not synchronized with running reactors: install
/// before starting the reactor under test and remove after shutting it down.
void set_reactor_events(reactor_events const* events) noexcept;

/// Force post-copy cudaEventRecord failures during H2D staging tests.
void set_copy_event_record_failure_for_testing(bool enabled) noexcept;

/// Override H2D copy event query, stream query, and shutdown stream sync statuses with raw
/// cudaError_t values (0 / cudaSuccess disables each override).
void fail_copy_queries_for_testing(int event_error,
                                   int stream_error = 0,
                                   int sync_error   = 0) noexcept;

}  // namespace cucascade::io::rest::testing
