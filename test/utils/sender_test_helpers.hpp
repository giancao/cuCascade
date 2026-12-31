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

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <system_error>
#include <type_traits>
#include <utility>

namespace cucascade::test {

enum class sender_status { pending, value, error, stopped };

template <typename T>
struct sender_outcome {
  sender_status status{sender_status::pending};
  T value{};
  std::exception_ptr error{};

  [[nodiscard]] bool ok() const noexcept { return status == sender_status::value; }
  [[nodiscard]] bool is_error() const noexcept { return status == sender_status::error; }
  [[nodiscard]] bool is_stopped() const noexcept { return status == sender_status::stopped; }
  [[nodiscard]] bool timed_out() const noexcept { return status == sender_status::pending; }
};

template <>
struct sender_outcome<void> {
  sender_status status{sender_status::pending};
  std::exception_ptr error{};

  [[nodiscard]] bool ok() const noexcept { return status == sender_status::value; }
  [[nodiscard]] bool is_error() const noexcept { return status == sender_status::error; }
  [[nodiscard]] bool is_stopped() const noexcept { return status == sender_status::stopped; }
  [[nodiscard]] bool timed_out() const noexcept { return status == sender_status::pending; }
};

struct stop_env {
  std::stop_token token;

  [[nodiscard]] std::stop_token query(stdexec::get_stop_token_t) const noexcept { return token; }
};

namespace detail {

template <typename... Args>
struct single_value_type;

template <>
struct single_value_type<> {
  using type = void;
};

template <typename T>
struct single_value_type<T> {
  using type = std::decay_t<T>;
};

template <typename... Variants>
struct single_variant_type;

template <typename V>
struct single_variant_type<V> {
  using type = typename V::type;
};

template <typename Sender>
using sender_value_t = typename stdexec::
  value_types_of_t<std::decay_t<Sender>, stop_env, single_value_type, single_variant_type>::type;

template <typename T>
struct started_state_base {
  struct empty_storage {};
  using storage_t = std::conditional_t<std::is_void_v<T>, empty_storage, T>;

  std::mutex mtx;
  std::condition_variable cv;
  std::stop_source stop_src;
  std::size_t completions{0};
  sender_status status{sender_status::pending};
  storage_t value{};
  std::exception_ptr error{};

  explicit started_state_base(bool pre_stopped = false)
  {
    if (pre_stopped) { stop_src.request_stop(); }
  }

  void wait_done() noexcept
  {
    std::unique_lock<std::mutex> lock(mtx);
    cv.wait(lock, [this] { return status != sender_status::pending; });
  }

  virtual ~started_state_base() noexcept = default;
};

template <typename T, typename Sender>
struct started_state final : started_state_base<T> {
  struct receiver {
    using receiver_concept = stdexec::receiver_t;

    started_state_base<T>* state{nullptr};

    [[nodiscard]] stop_env get_env() const noexcept
    {
      return stop_env{state->stop_src.get_token()};
    }

    template <typename U = T>
      requires(!std::is_void_v<U>)
    void set_value(U&& v) && noexcept
    {
      std::lock_guard<std::mutex> lock(state->mtx);
      state->value = std::forward<U>(v);
      ++state->completions;
      state->status = sender_status::value;
      state->cv.notify_all();
    }

    template <typename U = T>
      requires(std::is_void_v<U>)
    void set_value() && noexcept
    {
      std::lock_guard<std::mutex> lock(state->mtx);
      ++state->completions;
      state->status = sender_status::value;
      state->cv.notify_all();
    }

    void set_error(std::exception_ptr ep) && noexcept
    {
      std::lock_guard<std::mutex> lock(state->mtx);
      state->error = std::move(ep);
      ++state->completions;
      state->status = sender_status::error;
      state->cv.notify_all();
    }

    void set_stopped() && noexcept
    {
      std::lock_guard<std::mutex> lock(state->mtx);
      ++state->completions;
      state->status = sender_status::stopped;
      state->cv.notify_all();
    }
  };

  using op_t = decltype(stdexec::connect(std::declval<Sender>(), std::declval<receiver>()));

  std::optional<op_t> op;

  explicit started_state(bool pre_stopped = false) : started_state_base<T>(pre_stopped) {}

  void connect_and_start(Sender&& sender)
  {
    op.emplace(io::detail::in_place_from(
      [&]() { return stdexec::connect(std::move(sender), receiver{this}); }));
    stdexec::start(*op);
  }

  ~started_state() noexcept override
  {
    if (op.has_value()) { this->wait_done(); }
    op.reset();
  }
};

}  // namespace detail

/**
 * @brief Movable handle to a started sender completing with @p T.
 *
 * Starts the sender on construction, supports bounded waits and cooperative
 * stop requests, and always joins completion before destroying the operation
 * state.
 */
template <typename T>
class started_op {
 public:
  started_op() noexcept = default;

  template <stdexec::sender Sender>
  explicit started_op(Sender&& sender, bool pre_stopped = false)
  {
    using state_t = detail::started_state<T, std::decay_t<Sender>>;
    auto state    = std::make_unique<state_t>(pre_stopped);
    state->connect_and_start(std::forward<Sender>(sender));
    _state = std::move(state);
  }

  started_op(started_op&&) noexcept            = default;
  started_op& operator=(started_op&&) noexcept = default;
  started_op(started_op const&)                = delete;
  started_op& operator=(started_op const&)     = delete;
  ~started_op()                                = default;

  [[nodiscard]] bool valid() const noexcept { return _state != nullptr; }

  [[nodiscard]] bool ready() const noexcept
  {
    if (!_state) { return false; }
    std::lock_guard<std::mutex> lock(_state->mtx);
    return _state->status != sender_status::pending;
  }

  [[nodiscard]] bool is_done() const noexcept { return ready(); }

  void request_stop() noexcept
  {
    if (_state) { _state->stop_src.request_stop(); }
  }

  [[nodiscard]] std::stop_token get_stop_token() const noexcept
  {
    return _state ? _state->stop_src.get_token() : std::stop_token{};
  }

  void wait() const
  {
    if (!_state) { throw std::logic_error("started_op::wait on empty handle"); }
    _state->wait_done();
  }

  template <typename Rep, typename Period>
  [[nodiscard]] bool wait_for(std::chrono::duration<Rep, Period> timeout) const
  {
    if (!_state) { throw std::logic_error("started_op::wait_for on empty handle"); }
    std::unique_lock<std::mutex> lock(_state->mtx);
    return _state->cv.wait_for(
      lock, timeout, [this] { return _state->status != sender_status::pending; });
  }

  [[nodiscard]] sender_outcome<T> outcome() const
  {
    wait();
    std::lock_guard<std::mutex> lock(_state->mtx);
    if constexpr (std::is_void_v<T>) {
      return sender_outcome<void>{_state->status, _state->error};
    } else {
      return sender_outcome<T>{_state->status, _state->value, _state->error};
    }
  }

  template <typename Rep, typename Period>
  [[nodiscard]] sender_outcome<T> outcome_for(std::chrono::duration<Rep, Period> timeout) const
  {
    if (!wait_for(timeout)) { return sender_outcome<T>{}; }
    std::lock_guard<std::mutex> lock(_state->mtx);
    if constexpr (std::is_void_v<T>) {
      return sender_outcome<void>{_state->status, _state->error};
    } else {
      return sender_outcome<T>{_state->status, _state->value, _state->error};
    }
  }

  T get()
  {
    if (!_state) { throw std::logic_error("started_op::get on empty handle"); }
    _state->wait_done();
    return extract_locked();
  }

  template <typename Rep, typename Period>
  T get(std::chrono::duration<Rep, Period> timeout)
  {
    if (!_state) { throw std::logic_error("started_op::get on empty handle"); }
    if (!wait_for(timeout)) { throw std::runtime_error("started_op::get timed out"); }
    return extract_locked();
  }

  T wait_get() { return get(); }

  template <typename Rep, typename Period>
  T wait_get(std::chrono::duration<Rep, Period> timeout)
  {
    return get(timeout);
  }

 private:
  T extract_locked()
  {
    auto state = std::move(_state);
    std::lock_guard<std::mutex> lock(state->mtx);
    if (state->status == sender_status::error) { std::rethrow_exception(state->error); }
    if (state->status == sender_status::stopped) {
      throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                              "operation stopped");
    }
    if constexpr (!std::is_void_v<T>) { return std::move(state->value); }
  }

  std::unique_ptr<detail::started_state_base<T>> _state;
};

template <typename T>
using started_sender = started_op<T>;

template <stdexec::sender Sender>
[[nodiscard]] auto launch(Sender&& sender, bool pre_stopped = false)
{
  using value_t = detail::sender_value_t<Sender>;
  return started_op<value_t>(std::forward<Sender>(sender), pre_stopped);
}

template <stdexec::sender Sender>
[[nodiscard]] auto start_sender(Sender&& sender, bool pre_stopped = false)
{
  return launch(std::forward<Sender>(sender), pre_stopped);
}

template <typename T, typename Rep = std::int64_t, typename Period = std::ratio<1>>
T sync_wait_for(io::io_sender<T>&& sender,
                std::chrono::duration<Rep, Period> timeout = std::chrono::seconds{30})
{
  return launch(std::move(sender)).get(timeout);
}

template <typename T, typename Rep = std::int64_t, typename Period = std::ratio<1>>
[[nodiscard]] sender_outcome<T> sync_wait_outcome(
  io::io_sender<T>&& sender,
  std::chrono::duration<Rep, Period> timeout = std::chrono::seconds{30},
  bool pre_stopped                           = false)
{
  return launch(std::move(sender), pre_stopped).outcome_for(timeout);
}

template <typename T, typename Rep = std::int64_t, typename Period = std::ratio<1>>
[[nodiscard]] std::exception_ptr capture_sender_error(
  io::io_sender<T>&& sender, std::chrono::duration<Rep, Period> timeout = std::chrono::seconds{30})
{
  auto out = sync_wait_outcome(std::move(sender), timeout);
  if (out.is_error()) { return out.error; }
  if (out.is_stopped()) {
    return std::make_exception_ptr(
      std::system_error(std::make_error_code(std::errc::operation_canceled), "operation stopped"));
  }
  return nullptr;
}

}  // namespace cucascade::test
