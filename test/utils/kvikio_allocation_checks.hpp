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

#include "allocation_counter.hpp"
#include "sender_test_helpers.hpp"

#include <cucascade/io/io_context.hpp>

#include <catch2/catch_all.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace cucascade::test {

// Reject before admission, then measure delivery separately with allocation
// failure still armed. Both the role and context ledgers must settle once.
inline void check_rejected_read(io::ioctx& ctx, io::io_object const& obj, bool closed)
{
  ctx.set_attribution_role(io::io_attribution_role::scan_kvikio);
  auto& global           = io::global_attribution_ledger(ctx.attribution_role());
  auto const before      = ctx.attribution_snapshot();
  auto const role_before = global.snapshot();
  std::uint8_t byte      = 0xaa;
  int callbacks          = 0;
  bool published         = true;
  std::vector<io::prepared_io_slice> slices;
  slices.emplace_back(io::range{0, 1}, io::host_buffer{&byte}).on_complete =
    std::make_shared<io::prepared_io_completion>([&](auto, bool ok) noexcept {
      ++callbacks;
      published = ok;
    });
  detail::started_state<std::size_t, io::bytes_sender> state;
  std::size_t failed, delivery;
  bool sound;
  {
    scoped_allocation_counter call;
    call.fail_from(1);
    auto sender = ctx.mixed_readv_async_io(obj, std::move(slices));
    failed      = call.failed();
    scoped_allocation_counter deliver;
    deliver.fail_from(1);
    state.connect_and_start(std::move(sender));
    state.wait_done();
    delivery = deliver.attempts();
    sound    = call.accounting_ok() && deliver.accounting_ok();
  }
  CHECK(sound);
  REQUIRE(failed > 0);
  CHECK(delivery == 0);
  CHECK(state.completions == 1);
  CHECK(state.status == sender_status::error);
  CHECK(state.error);
  CHECK(callbacks == 1);
  CHECK_FALSE(published);
  CHECK(byte == 0xaa);
  for (auto delta : {ctx.attribution_snapshot() - before, global.snapshot() - role_before}) {
    CHECK(delta.canceled_count == (closed ? 1 : 0));
    CHECK(delta.error_count == (closed ? 0 : 1));
    CHECK(delta.scan_backend_bytes() == 0);
  }
}

// Run in the provider's watchdog child. The receiver, callback and slice storage
// are identical for the positive control and every injected failure.
inline void check_kvikio_read_allocations(io::ioctx& ctx,
                                          io::io_object const& obj,
                                          std::uint8_t expected)
{
  std::size_t baseline = 0;
  for (std::size_t k = 0; k <= baseline + 1; ++k) {
    std::uint8_t byte = 0xaa;
    int callbacks     = 0;
    bool published    = false;
    std::vector<io::prepared_io_slice> slices;
    slices.emplace_back(io::range{0, 1}, io::host_buffer{&byte}).on_complete =
      std::make_shared<io::prepared_io_completion>([&](auto, bool ok) noexcept {
        ++callbacks;
        published = ok;
      });
    detail::started_state<std::size_t, io::bytes_sender> state;
    auto const before = ctx.attribution_snapshot();
    std::size_t attempts, peak, failed, call, failed_seq;
    bool sound;
    {
      scoped_allocation_counter alloc;
      alloc.fail_from(k);
      auto sender = ctx.mixed_readv_async_io(obj, std::move(slices));
      call        = alloc.attempts();
      state.connect_and_start(std::move(sender));
      state.wait_done();
      attempts   = alloc.attempts();
      failed     = alloc.failed();
      failed_seq = alloc.last_failed_seq();
      peak       = alloc.peak_live_bytes();
      sound      = alloc.accounting_ok();
    }
    auto const delta = ctx.attribution_snapshot() - before;
    CAPTURE(k, call, attempts, peak, failed, failed_seq);
    REQUIRE(sound);
    REQUIRE(state.completions == 1);
    REQUIRE(callbacks == 1);
    CHECK(delta.canceled_count == 0);
    if (k == 0) {
      baseline = attempts;
      REQUIRE(baseline > 0);
      CHECK(call == 1);
    }
    if (k > 0 && k <= baseline) {
      REQUIRE(failed > 0);
      CHECK(failed_seq >= k);
      REQUIRE(state.status == sender_status::error);
      REQUIRE(state.error);
      CHECK_FALSE(published);
      CHECK(delta.error_count == 1);
      CHECK(delta.scan_backend_bytes() == 0);
    } else {
      REQUIRE(failed == 0);
      REQUIRE(state.status == sender_status::value);
      CHECK(state.value == 1);
      CHECK(byte == expected);
      CHECK(published);
      CHECK(delta.error_count == 0);
      CHECK(delta.scan_backend_bytes() == 1);
    }
  }
}

inline void check_closed_read_accounting(io::ioctx& ctx, io::io_object const& obj)
{
  auto const before = ctx.attribution_snapshot();
  detail::started_state<std::size_t, io::bytes_sender> state;
  std::size_t failed;
  bool rejected = false;
  {
    scoped_allocation_counter alloc;
    alloc.fail_from(1);
    state.connect_and_start(ctx.host_read_async(obj, 0, 0, nullptr));
    state.wait_done();
    try {
      std::uint8_t dst{};
      std::ignore = ctx.host_read(obj, 0, 1, &dst);
    } catch (...) {
      rejected = true;
    }
    failed = alloc.failed();
  }
  CHECK(failed >= 2);
  CHECK(rejected);
  CHECK(state.completions == 1);
  CHECK(state.status == sender_status::error);
  CHECK(state.error);
  auto const delta = ctx.attribution_snapshot() - before;
  CHECK(delta.canceled_count == 2);
  CHECK(delta.error_count == 0);
}

}  // namespace cucascade::test
