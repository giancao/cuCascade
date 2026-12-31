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

#include "../utils/allocation_counter.hpp"

#include <cucascade/error.hpp>
#include <cucascade/io/io_sender.hpp>

#include <catch2/catch_test_macros.hpp>
#include <stdexec/execution.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

namespace {

using namespace cucascade::io;

// Move-only, non-default-constructible, non-move-assignable payload type.
struct strict_payload {
  int value;
  explicit strict_payload(int v) noexcept : value(v) {}
  strict_payload(strict_payload&& other) noexcept : value(std::exchange(other.value, -1)) {}
  strict_payload& operator=(strict_payload&&)      = delete;
  strict_payload(strict_payload const&)            = delete;
  strict_payload& operator=(strict_payload const&) = delete;
};

struct throwing_stop_token {
  struct callback_error : std::runtime_error {
    callback_error() : std::runtime_error("stop callback registration failed") {}
  };

  template <typename Callback>
  struct callback_type {
    callback_type(throwing_stop_token, Callback) { throw callback_error{}; }
  };

  [[nodiscard]] bool stop_requested() const noexcept { return false; }
  [[nodiscard]] bool stop_possible() const noexcept { return true; }
  friend bool operator==(throwing_stop_token, throwing_stop_token) noexcept = default;
};

struct throwing_stop_env {
  [[nodiscard]] throwing_stop_token query(stdexec::get_stop_token_t) const noexcept { return {}; }
};

struct inplace_stop_env {
  stdexec::inplace_stop_token token;
  [[nodiscard]] stdexec::inplace_stop_token query(stdexec::get_stop_token_t) const noexcept
  {
    return token;
  }
};

struct outcome_probe {
  int values{0};
  int errors{0};
  int stopped{0};
  std::size_t last_value{0};
  std::exception_ptr last_error{};
  bool saw_completion_scope{false};
  bool saw_defer_scope{false};
};

template <typename Env>
struct probe_receiver {
  using receiver_concept = stdexec::receiver_t;

  outcome_probe* probe;
  Env env{};

  [[nodiscard]] Env get_env() const noexcept { return env; }

  void set_value(std::size_t v) && noexcept
  {
    probe->saw_completion_scope = detail::in_completion_callback_scope();
    probe->saw_defer_scope      = detail::in_defer_destroy_scope();
    probe->last_value           = v;
    ++probe->values;
  }

  void set_value() && noexcept
  {
    probe->saw_completion_scope = detail::in_completion_callback_scope();
    probe->saw_defer_scope      = detail::in_defer_destroy_scope();
    ++probe->values;
  }

  void set_error(std::exception_ptr err) && noexcept
  {
    probe->saw_completion_scope = detail::in_completion_callback_scope();
    probe->saw_defer_scope      = detail::in_defer_destroy_scope();
    probe->last_error           = std::move(err);
    ++probe->errors;
  }

  void set_stopped() && noexcept
  {
    probe->saw_completion_scope = detail::in_completion_callback_scope();
    probe->saw_defer_scope      = detail::in_defer_destroy_scope();
    ++probe->stopped;
  }
};

class manual_source final : public detail::async_source<std::size_t> {
 public:
  struct stats {
    int started{0};
    int stop_requests{0};
    int destroyed{0};
    bool start_saw_completion_scope{false};
    bool start_saw_defer_scope{false};
  };

  explicit manual_source(stats* st, bool complete_on_stop = false) noexcept
    : _stats(st), _complete_on_stop(complete_on_stop)
  {
  }

  ~manual_source() noexcept override { ++_stats->destroyed; }

  void start(detail::waiter<std::size_t>& w) noexcept override
  {
    ++_stats->started;
    _stats->start_saw_completion_scope = detail::in_completion_callback_scope();
    _stats->start_saw_defer_scope      = detail::in_defer_destroy_scope();
    if (_stopped.load(std::memory_order_acquire)) {
      w.complete_stopped();
      return;
    }
    _waiter = &w;
  }

  void request_stop() noexcept override
  {
    ++_stats->stop_requests;
    _stopped.store(true, std::memory_order_release);
    if (_complete_on_stop && _waiter != nullptr) {
      auto* w = std::exchange(_waiter, nullptr);
      w->complete_stopped();
    }
  }

  void finish_value(std::size_t v) noexcept
  {
    auto* w = std::exchange(_waiter, nullptr);
    if (w != nullptr) { w->complete_value(v); }
  }

  void finish_error(std::exception_ptr err) noexcept
  {
    auto* w = std::exchange(_waiter, nullptr);
    if (w != nullptr) { w->complete_error(std::move(err)); }
  }

 private:
  stats* _stats;
  bool _complete_on_stop{false};
  std::atomic<bool> _stopped{false};
  detail::waiter<std::size_t>* _waiter{nullptr};
};

struct alignas(64) aligned_probe_node {
  std::uint64_t words[8]{};
};

}  // namespace

TEST_CASE("io_sender five states, void, strict payload, and move assignment", "[io_sender]")
{
  SECTION("immediate value, void, error, stopped, and empty/moved-from via sync_wait")
  {
    REQUIRE(sync_wait(detail::make_value_sender<std::size_t>(42)) == 42);
    REQUIRE_NOTHROW(sync_wait(detail::make_done_sender()));

    auto err = std::make_exception_ptr(std::runtime_error("boom"));
    REQUIRE_THROWS_AS(sync_wait(detail::make_error_sender<std::size_t>(err)), std::runtime_error);
    REQUIRE_THROWS_AS(sync_wait(detail::make_error_sender<void>(err)), std::runtime_error);

    bool saw_canceled = false;
    try {
      (void)sync_wait(detail::make_stopped_sender<std::size_t>());
    } catch (std::system_error const& e) {
      saw_canceled = (e.code() == std::errc::operation_canceled);
    }
    REQUIRE(saw_canceled);

    bytes_sender empty;
    REQUIRE_THROWS_AS(sync_wait(std::move(empty)), std::logic_error);

    auto moved_from = detail::make_value_sender<std::size_t>(7);
    auto moved_to   = std::move(moved_from);
    REQUIRE(sync_wait(std::move(moved_to)) == 7);
    REQUIRE_THROWS_AS(sync_wait(std::move(moved_from)), std::logic_error);
  }

  SECTION("strict move-only non-default-constructible non-move-assignable payload")
  {
    auto s1 = detail::make_value_sender<strict_payload>(strict_payload{11});
    auto s2 = detail::make_value_sender<strict_payload>(strict_payload{22});
    s1      = std::move(s2);
    auto r  = sync_wait(std::move(s1));
    REQUIRE(r.value == 22);
    REQUIRE_THROWS_AS(sync_wait(std::move(s2)), std::logic_error);
  }

  SECTION("null exception_ptr is normalized to non-null bad_alloc fallback")
  {
    auto s = detail::make_error_sender<std::size_t>(std::exception_ptr{});
    REQUIRE(detail::is_inline_error(s));
    REQUIRE_THROWS_AS(sync_wait(std::move(s)), std::bad_alloc);
  }

  SECTION("move assignment destroys overwritten unstarted source and handles self-move")
  {
    manual_source::stats st1{};
    manual_source::stats st2{};
    auto s1 = detail::make_source_sender<std::size_t>(
      detail::source_ref<std::size_t>(new manual_source(&st1), detail::adopt_ref));
    auto s2 = detail::make_source_sender<std::size_t>(
      detail::source_ref<std::size_t>(new manual_source(&st2), detail::adopt_ref));

    s1 = std::move(s2);
    REQUIRE(st1.started == 0);
    REQUIRE(st1.destroyed == 1);
    REQUIRE(st2.started == 0);
    REQUIRE(st2.destroyed == 0);

    // Unstarted destruction cleans up s2 without starting it.
    s1 = bytes_sender{};
    REQUIRE(st2.started == 0);
    REQUIRE(st2.destroyed == 1);
  }
}

TEST_CASE("io_sender stop semantics, scopes, self-destroy, and throwing stop token", "[io_sender]")
{
  SECTION("pre-stopped token cancels immediate value and source without starting, preserves error")
  {
    stdexec::inplace_stop_source stop_src;
    stop_src.request_stop();

    outcome_probe p_val{};
    auto op_val =
      stdexec::connect(detail::make_value_sender<std::size_t>(99),
                       probe_receiver<inplace_stop_env>{&p_val, {stop_src.get_token()}});
    stdexec::start(op_val);
    REQUIRE(p_val.values == 0);
    REQUIRE(p_val.stopped == 1);
    REQUIRE(p_val.saw_completion_scope);
    REQUIRE(p_val.saw_defer_scope);

    outcome_probe p_err{};
    auto err = std::make_exception_ptr(std::invalid_argument("rejected"));
    auto op_err =
      stdexec::connect(detail::make_error_sender<std::size_t>(err),
                       probe_receiver<inplace_stop_env>{&p_err, {stop_src.get_token()}});
    stdexec::start(op_err);
    REQUIRE(p_err.errors == 1);
    REQUIRE(p_err.stopped == 0);
    REQUIRE(p_err.saw_completion_scope);

    manual_source::stats st{};
    outcome_probe p_src{};
    auto src = detail::make_source_sender<std::size_t>(
      detail::source_ref<std::size_t>(new manual_source(&st), detail::adopt_ref));
    auto op_src = stdexec::connect(
      std::move(src), probe_receiver<inplace_stop_env>{&p_src, {stop_src.get_token()}});
    stdexec::start(op_src);
    REQUIRE(st.stop_requests == 1);
    REQUIRE(st.started == 1);
    REQUIRE(!st.start_saw_completion_scope);
    REQUIRE(st.start_saw_defer_scope);
    REQUIRE(p_src.stopped == 1);
    REQUIRE(p_src.saw_completion_scope);
    REQUIRE(st.destroyed == 1);
  }

  SECTION("synchronous self-destroy on completion and recursive same-thread stop")
  {
    manual_source::stats st{};
    auto* raw_src = new manual_source(&st, /*complete_on_stop=*/true);
    stdexec::inplace_stop_source stop_src;
    bool callback_ran = false;

    struct self_destroying_op {
      struct recv {
        using receiver_concept = stdexec::receiver_t;
        self_destroying_op* owner;
        stdexec::inplace_stop_token token;
        bool* ran;

        [[nodiscard]] inplace_stop_env get_env() const noexcept { return {token}; }
        void set_value(std::size_t) && noexcept { delete owner; }
        void set_error(std::exception_ptr) && noexcept { delete owner; }
        void set_stopped() && noexcept
        {
          *ran = true;
          REQUIRE(detail::in_completion_callback_scope());
          REQUIRE(detail::in_defer_destroy_scope());
          delete owner;
        }
      };

      using op_t = decltype(stdexec::connect(std::declval<bytes_sender>(), std::declval<recv>()));
      op_t op;

      self_destroying_op(bytes_sender s, stdexec::inplace_stop_token tok, bool* ran)
        : op(stdexec::connect(std::move(s), recv{this, tok, ran}))
      {
      }
    };

    auto sender = detail::make_source_sender<std::size_t>(
      detail::source_ref<std::size_t>(raw_src, detail::adopt_ref));
    auto* holder = new self_destroying_op(std::move(sender), stop_src.get_token(), &callback_ran);
    stdexec::start(holder->op);
    REQUIRE(st.started == 1);
    REQUIRE(!st.start_saw_completion_scope);
    REQUIRE(st.start_saw_defer_scope);
    REQUIRE(!callback_ran);

    // Trigger synchronous completion and self-destruction from inside stop_request::operator()().
    stop_src.request_stop();
    REQUIRE(callback_ran);
    REQUIRE(st.stop_requests == 1);
    REQUIRE(st.destroyed == 1);
  }

  SECTION("throwing stop-callback subscription settles with error and releases unstarted source")
  {
    manual_source::stats st{};
    outcome_probe probe{};
    auto sender = detail::make_source_sender<std::size_t>(
      detail::source_ref<std::size_t>(new manual_source(&st), detail::adopt_ref));
    auto op = stdexec::connect(std::move(sender), probe_receiver<throwing_stop_env>{&probe, {}});
    stdexec::start(op);
    REQUIRE(st.started == 0);
    REQUIRE(st.destroyed == 1);
    REQUIRE(probe.errors == 1);
    REQUIRE(probe.saw_completion_scope);
    REQUIRE_THROWS_AS(std::rethrow_exception(probe.last_error),
                      throwing_stop_token::callback_error);
  }
}

TEST_CASE("io_sender sustained OOM zero-allocation delivery and W1 empty-message cuda_status_error",
          "[io_sender]")
{
  SECTION(
    "immediate value and already-captured error deliver with 0 operator new under fail_from(1)")
  {
    auto pre_err = std::make_exception_ptr(std::runtime_error("pre-existing"));
    outcome_probe p_val{};
    outcome_probe p_err{};
    stdexec::env<> empty_env{};

    std::size_t val_attempts = 0;
    std::size_t err_attempts = 0;
    bool val_ok              = false;
    bool err_ok              = false;

    {
      cucascade::test::scoped_allocation_counter alloc;
      alloc.fail_from(1);
      auto op = stdexec::connect(detail::make_value_sender<std::size_t>(123),
                                 probe_receiver<stdexec::env<>>{&p_val, empty_env});
      stdexec::start(op);
      val_attempts = alloc.attempts();
      val_ok       = alloc.accounting_ok();
    }
    REQUIRE(val_ok);
    REQUIRE(val_attempts == 0);
    REQUIRE(p_val.values == 1);
    REQUIRE(p_val.last_value == 123);

    {
      cucascade::test::scoped_allocation_counter alloc;
      alloc.fail_from(1);
      auto op = stdexec::connect(detail::make_error_sender<std::size_t>(pre_err),
                                 probe_receiver<stdexec::env<>>{&p_err, empty_env});
      stdexec::start(op);
      err_attempts = alloc.attempts();
      err_ok       = alloc.accounting_ok();
    }
    REQUIRE(err_ok);
    REQUIRE(err_attempts == 0);
    REQUIRE(p_err.errors == 1);
    REQUIRE_THROWS_AS(std::rethrow_exception(p_err.last_error), std::runtime_error);
  }

  SECTION("W1 gate: empty-message cuda_status_error does 0 operator new under sustained OOM")
  {
    std::exception_ptr direct_ep;
    std::size_t direct_attempts = 0;
    bool direct_ok              = false;

    {
      cucascade::test::scoped_allocation_counter alloc;
      alloc.fail_from(1);
      direct_ep =
        std::make_exception_ptr(cucascade::cuda_status_error(cudaErrorIllegalAddress, ""));
      direct_attempts = alloc.attempts();
      direct_ok       = alloc.accounting_ok();
    }

    REQUIRE(direct_ok);
    REQUIRE(direct_attempts == 0);
    REQUIRE(direct_ep != nullptr);

    cudaError_t captured_status = cudaSuccess;
    try {
      std::rethrow_exception(direct_ep);
    } catch (cucascade::cuda_status_error const& e) {
      captured_status = e.error_code();
    }
    REQUIRE(captured_status == cudaErrorIllegalAddress);

    // make_cuda_status_error_ptr preserves the exact cudaError_t when message construction throws
    // bad_alloc under sustained fail_from(1).
    std::exception_ptr helper_ep;
    std::size_t helper_failed = 0;
    bool helper_ok            = false;
    {
      cucascade::test::scoped_allocation_counter alloc;
      alloc.fail_from(1);
      helper_ep     = detail::make_cuda_status_error_ptr(cudaErrorLaunchFailure, [] {
        return std::string(128, 'x');  // forces heap allocation -> bad_alloc
      });
      helper_failed = alloc.failed();
      helper_ok     = alloc.accounting_ok();
    }
    REQUIRE(helper_ok);
    REQUIRE(helper_failed >= 1);
    REQUIRE(helper_ep != nullptr);

    cudaError_t helper_status = cudaSuccess;
    try {
      std::rethrow_exception(helper_ep);
    } catch (cucascade::cuda_status_error const& e) {
      helper_status = e.error_code();
    }
    REQUIRE(helper_status == cudaErrorLaunchFailure);
  }
}

TEST_CASE("scoped_allocation_counter positive controls: unaligned, over-aligned, cross-thread free",
          "[io_sender]")
{
  SECTION("unaligned and 64-byte aligned new/delete plus fault injection")
  {
    std::size_t attempts         = 0;
    std::size_t succeeded        = 0;
    std::size_t aligned_attempts = 0;
    std::size_t aligned_ok       = 0;
    std::size_t aligned_fail     = 0;
    std::size_t failed_seq       = 0;
    std::size_t failed_align     = 0;
    std::uintptr_t last_addr     = 0;
    std::size_t last_align       = 0;
    std::size_t peak_bytes       = 0;
    std::size_t live_after       = 0;
    std::size_t deallocs         = 0;
    bool acct_ok                 = false;

    bool threw = false;
    {
      // Keep pointers opaque to the compiler so -O3 does not elide replaceable new/delete.
      std::atomic<std::uint64_t*> sink_small{nullptr};
      std::atomic<aligned_probe_node*> sink_align{nullptr};
      std::atomic<aligned_probe_node*> sink_fail{nullptr};

      cucascade::test::scoped_allocation_counter alloc;
      sink_small.store(new std::uint64_t(42), std::memory_order_release);
      sink_align.store(new aligned_probe_node{}, std::memory_order_release);
      last_addr  = alloc.last_succeeded_addr();
      last_align = alloc.last_succeeded_align();
      peak_bytes = alloc.peak_live_bytes();

      // Free the aligned object on a different thread (created outside the counter's fault window
      // by querying current attempts before arming fail_at).
      auto* p_align = sink_align.exchange(nullptr, std::memory_order_acq_rel);
      std::thread freer([p_align] { delete p_align; });
      freer.join();
      delete sink_small.exchange(nullptr, std::memory_order_acq_rel);

      std::size_t const next_seq = alloc.attempts() + 1;
      alloc.fail_at(next_seq);
      try {
        sink_fail.store(new aligned_probe_node{}, std::memory_order_release);
        delete sink_fail.exchange(nullptr, std::memory_order_acq_rel);
      } catch (std::bad_alloc const&) {
        threw = true;
      }

      attempts         = alloc.attempts();
      succeeded        = alloc.succeeded();
      aligned_attempts = alloc.aligned_attempts();
      aligned_ok       = alloc.aligned_succeeded();
      aligned_fail     = alloc.aligned_failed();
      failed_seq       = alloc.last_failed_seq();
      failed_align     = alloc.last_failed_align();
      live_after       = alloc.live_bytes();
      deallocs         = alloc.deallocations();
      acct_ok          = alloc.accounting_ok();
    }

    REQUIRE(acct_ok);
    REQUIRE(threw);
    REQUIRE(attempts == succeeded + 1);
    REQUIRE(aligned_attempts == 2);
    REQUIRE(aligned_ok == 1);
    REQUIRE(aligned_fail == 1);
    REQUIRE(failed_seq == attempts);
    REQUIRE(failed_align == 64);
    REQUIRE((last_addr % 64) == 0);
    REQUIRE(last_align == 64);
    REQUIRE(peak_bytes >= sizeof(std::uint64_t) + sizeof(aligned_probe_node));
    REQUIRE(live_after == 0);
    REQUIRE(deallocs == succeeded);
  }
}
