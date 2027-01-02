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

#include <cucascade/io/io_sender.hpp>

#include <cstddef>
#include <exception>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace cucascade::io {

/**
 * @brief Deferred call that owns a read: destroying it waits for the read, so a future returned by
 * std::async(std::launch::deferred, joining_future{...}) joins its read when it is dropped.
 */
template <typename T>
class joining_future {
 public:
  explicit joining_future(std::future<T> read) noexcept : _read(std::move(read)) {}

  joining_future(joining_future&&) noexcept            = default;
  joining_future& operator=(joining_future&&) noexcept = delete;
  joining_future(joining_future const&)                = delete;
  joining_future& operator=(joining_future const&)     = delete;

  ~joining_future()
  {
    if (_read.valid()) { _read.wait(); }
  }

  T operator()() { return _read.get(); }

 private:
  std::future<T> _read;
};

namespace detail {

struct std_bridge_state {
  struct receiver {
    using receiver_concept = stdexec::receiver_t;

    std_bridge_state* state;

    [[nodiscard]] stdexec::env<> get_env() const noexcept { return {}; }

    void set_value(std::size_t bytes) && noexcept
    {
      state->value = bytes;
      state->loop.finish();
    }

    void set_error(std::exception_ptr err) && noexcept
    {
      state->error = err ? std::move(err) : io::detail::fallback_bad_alloc_ptr();
      state->loop.finish();
    }

    void set_stopped() && noexcept
    {
      state->stopped = true;
      state->loop.finish();
    }
  };

  using op_t = decltype(stdexec::connect(std::declval<bytes_sender>(), std::declval<receiver>()));

  stdexec::run_loop loop{};
  std::size_t value{0};
  std::exception_ptr error{};
  bool stopped{false};
  bool joined{false};
  // Declared last so it is destroyed before `loop` and the result slots; also reset immediately in
  // join() so backend resources do not outlive the blocking join.
  std::optional<op_t> op{};

  void join() noexcept
  {
    if (joined || !op.has_value()) { return; }
    loop.run();
    joined = true;
    op.reset();
  }
};

class joining_bridge {
 public:
  explicit joining_bridge(std::shared_ptr<std_bridge_state> state) noexcept
    : _state(std::move(state))
  {
  }

  joining_bridge(joining_bridge&& other) noexcept : _state(std::move(other._state)) {}
  joining_bridge& operator=(joining_bridge&&)      = delete;
  joining_bridge(joining_bridge const&)            = delete;
  joining_bridge& operator=(joining_bridge const&) = delete;

  ~joining_bridge() noexcept
  {
    if (_state) { _state->join(); }
  }

  std::size_t operator()()
  {
    if (!_state) { throw std::logic_error("cucascade::io: joining_bridge invoked without state"); }
    _state->join();
    if (_state->error) { std::rethrow_exception(_state->error); }
    if (_state->stopped) {
      throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                              "cucascade::io: operation canceled");
    }
    return _state->value;
  }

 private:
  std::shared_ptr<std_bridge_state> _state;
};

}  // namespace detail

/**
 * @brief Bridge a lazy bytes_sender into a std::future that starts the I/O immediately and joins
 * on get(), wait(), or destruction (libcudf / advising_reader compatibility boundary).
 *
 * The shared state and deferred std::future wrapper are allocated before connecting and starting
 * @p sender so an allocation failure throws synchronously with zero submitted I/O.
 */
[[nodiscard]] inline std::future<std::size_t> bridge_sender_to_std(bytes_sender&& sender)
{
  auto state = std::make_shared<detail::std_bridge_state>();
  auto fut   = std::async(std::launch::deferred, detail::joining_bridge{state});
  state->op.emplace(detail::in_place_from([&]() noexcept {
    return stdexec::connect(std::move(sender), detail::std_bridge_state::receiver{state.get()});
  }));
  stdexec::start(*state->op);
  return fut;
}

}  // namespace cucascade::io
