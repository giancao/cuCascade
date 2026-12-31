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

#pragma once

#if defined(__CUDACC__) && defined(__CUDACC_VER_MAJOR__) && \
  (__CUDACC_VER_MAJOR__ < 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ < 5))
#error \
  "cucascade/io/io_sender.hpp requires a host C++20 compiler (or nvcc >= 13.5) because stdexec v0.11.0 is unsupported by older nvcc frontends"
#endif

#include <cucascade/error.hpp>

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

// GCC at -O1/-O2 can emit a false-positive -Wmaybe-uninitialized inside stdexec v0.11.0's
// internal variant destructor when consumers include stdexec headers without -isystem.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#include <stdexec/execution.hpp>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace cucascade::io {

template <typename T>
class io_sender;

using bytes_sender = io_sender<std::size_t>;
using done_sender  = io_sender<void>;

namespace detail {

/// Thread-local depth counter for deferring ioctx teardown on provider/callback threads.
std::size_t& defer_destroy_scope_depth() noexcept;

/// RAII scope marking a stack on which KvikIO ioctx teardown must be deferred to a reaper thread.
struct defer_destroy_scope {
  defer_destroy_scope() noexcept { ++defer_destroy_scope_depth(); }
  ~defer_destroy_scope() noexcept { --defer_destroy_scope_depth(); }

  defer_destroy_scope(defer_destroy_scope const&)            = delete;
  defer_destroy_scope& operator=(defer_destroy_scope const&) = delete;
  defer_destroy_scope(defer_destroy_scope&&)                 = delete;
  defer_destroy_scope& operator=(defer_destroy_scope&&)      = delete;
};

[[nodiscard]] inline bool in_defer_destroy_scope() noexcept
{
  return defer_destroy_scope_depth() > 0;
}

/// Thread-local depth counter wrapping user-visible completion callbacks only (receiver set_*,
/// prefetch on_done, prepared_io_slice::on_complete) — never Operation::start() / source::start().
std::size_t& completion_callback_scope_depth() noexcept;

/// RAII scope identifying completion-callback reentrancy for deadlock avoidance on single-reactor
/// prefetch reuse.
struct completion_callback_scope {
  completion_callback_scope() noexcept { ++completion_callback_scope_depth(); }
  ~completion_callback_scope() noexcept { --completion_callback_scope_depth(); }

  completion_callback_scope(completion_callback_scope const&)            = delete;
  completion_callback_scope& operator=(completion_callback_scope const&) = delete;
  completion_callback_scope(completion_callback_scope&&)                 = delete;
  completion_callback_scope& operator=(completion_callback_scope&&)      = delete;
};

[[nodiscard]] inline bool in_completion_callback_scope() noexcept
{
  return completion_callback_scope_depth() > 0;
}

/// Pre-warmed non-null std::bad_alloc exception_ptr usable under sustained OOM with zero heap
/// allocations.
[[nodiscard]] std::exception_ptr fallback_bad_alloc_ptr() noexcept;

/// Construct an exception_ptr from a factory callable without throwing; falls back to
/// current_exception() or fallback_bad_alloc_ptr() on OOM.
template <typename Factory>
[[nodiscard]] std::exception_ptr make_error_ptr_from(Factory&& factory) noexcept
{
  try {
    auto err = std::make_exception_ptr(std::forward<Factory>(factory)());
    return err ? err : fallback_bad_alloc_ptr();
  } catch (...) {
    auto err = std::current_exception();
    return err ? err : fallback_bad_alloc_ptr();
  }
}

/// Construct an exception_ptr directly from an exception type and arguments without evaluating
/// allocating argument expressions outside the try block.
template <typename Exception, typename... Args>
[[nodiscard]] std::exception_ptr make_error_ptr(Args&&... args) noexcept
{
  try {
    auto err = std::make_exception_ptr(Exception(std::forward<Args>(args)...));
    return err ? err : fallback_bad_alloc_ptr();
  } catch (...) {
    auto err = std::current_exception();
    return err ? err : fallback_bad_alloc_ptr();
  }
}

/// Construct a cuda_status_error exception_ptr that preserves the original cudaError_t status even
/// when message formatting throws std::bad_alloc (falling back to empty-message cuda_status_error).
template <typename MessageBuilder>
[[nodiscard]] std::exception_ptr make_cuda_status_error_ptr(cudaError_t status,
                                                            MessageBuilder&& build_msg) noexcept
{
  try {
    auto msg = std::forward<MessageBuilder>(build_msg)();
    auto err = std::make_exception_ptr(cuda_status_error(status, msg));
    if (err) { return err; }
  } catch (...) {
    // Message formatting or string copy failed; retry with zero-allocation empty message to
    // preserve the exact cudaError_t status code.
  }
  try {
    auto err = std::make_exception_ptr(cuda_status_error(status, ""));
    if (err) { return err; }
  } catch (...) {
    auto err = std::current_exception();
    if (err) { return err; }
  }
  return fallback_bad_alloc_ptr();
}

/// Helper for constructing an immovable operation state directly inside std::optional via
/// guaranteed copy elision (`opt.emplace(in_place_from([&] { return stdexec::connect(...); }))`).
template <typename Fn>
struct in_place_from {
  Fn fn;

  using result_t = std::invoke_result_t<Fn&>;

  constexpr operator result_t() noexcept(std::is_nothrow_invocable_v<Fn&>) { return fn(); }
};

template <typename Fn>
in_place_from(Fn) -> in_place_from<Fn>;

enum class waiter_outcome : std::uint8_t { pending, value, error, stopped };

struct waiter_base {
  void (*notify)(waiter_base*) noexcept {nullptr};
  waiter_outcome result{waiter_outcome::pending};
  std::exception_ptr error{};
  bool external_failure_attribution{false};
  bool error_is_canceled{false};
  bool stopped_by_shutdown{false};
};

template <typename T>
struct waiter : waiter_base {
  std::optional<T> value{};

  void complete_value(T v) noexcept
  {
    value.emplace(std::move(v));
    result = waiter_outcome::value;
    notify(this);
  }

  void complete_error(std::exception_ptr err, bool is_canceled = false) noexcept
  {
    error             = err ? std::move(err) : fallback_bad_alloc_ptr();
    error_is_canceled = is_canceled;
    result            = waiter_outcome::error;
    notify(this);
  }

  void complete_stopped(bool by_shutdown = false) noexcept
  {
    stopped_by_shutdown = by_shutdown;
    result              = waiter_outcome::stopped;
    notify(this);
  }
};

template <>
struct waiter<void> : waiter_base {
  void complete_value() noexcept
  {
    result = waiter_outcome::value;
    notify(this);
  }

  void complete_error(std::exception_ptr err, bool is_canceled = false) noexcept
  {
    error             = err ? std::move(err) : fallback_bad_alloc_ptr();
    error_is_canceled = is_canceled;
    result            = waiter_outcome::error;
    notify(this);
  }

  void complete_stopped(bool by_shutdown = false) noexcept
  {
    stopped_by_shutdown = by_shutdown;
    result              = waiter_outcome::stopped;
    notify(this);
  }
};

/// Intrusively reference-counted base for deferred asynchronous I/O sources backing io_sender<T>.
template <typename T>
class async_source {
 public:
  async_source() noexcept          = default;
  virtual ~async_source() noexcept = default;

  async_source(async_source const&)            = delete;
  async_source& operator=(async_source const&) = delete;
  async_source(async_source&&)                 = delete;
  async_source& operator=(async_source&&)      = delete;

  /// Begin the asynchronous operation and eventually notify @p w exactly once.
  using value_type = T;

  virtual void start(waiter<T>& w) noexcept = 0;

  /// Cooperative stop notification; may be called before start(), concurrently with start(), or
  /// during execution. Must never touch unpublished waiter or child operations.
  virtual void request_stop() noexcept = 0;

  void add_ref() noexcept { _ref_count.fetch_add(1, std::memory_order_relaxed); }

  void release() noexcept
  {
    if (_ref_count.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      // Unstarted sources may release the final context in a member destructor.
      defer_destroy_scope const guard;
      delete this;
    }
  }

 private:
  std::atomic<std::size_t> _ref_count{1};
};

struct adopt_ref_t {
  explicit adopt_ref_t() = default;
};
inline constexpr adopt_ref_t adopt_ref{};

struct retain_ref_t {
  explicit retain_ref_t() = default;
};
inline constexpr retain_ref_t retain_ref{};

/// Single-pointer intrusive smart pointer for async_source<T> distinguishing adoption of an initial
/// reference from retaining an existing pointer.
template <typename T>
class source_ref {
 public:
  source_ref() noexcept = default;

  source_ref(async_source<T>* ptr, adopt_ref_t) noexcept : _ptr(ptr) {}

  source_ref(async_source<T>* ptr, retain_ref_t) noexcept : _ptr(ptr)
  {
    if (_ptr != nullptr) { _ptr->add_ref(); }
  }

  source_ref(source_ref const& other) noexcept : _ptr(other._ptr)
  {
    if (_ptr != nullptr) { _ptr->add_ref(); }
  }

  source_ref(source_ref&& other) noexcept : _ptr(std::exchange(other._ptr, nullptr)) {}

  source_ref& operator=(source_ref const& other) noexcept
  {
    if (this == &other) { return *this; }
    auto* next = other._ptr;
    if (next != nullptr) { next->add_ref(); }
    auto* prev = std::exchange(_ptr, next);
    if (prev != nullptr) { prev->release(); }
    return *this;
  }

  source_ref& operator=(source_ref&& other) noexcept
  {
    if (this == &other) { return *this; }
    auto* prev = std::exchange(_ptr, std::exchange(other._ptr, nullptr));
    if (prev != nullptr) { prev->release(); }
    return *this;
  }

  ~source_ref() noexcept { reset(); }

  void reset() noexcept
  {
    auto* prev = std::exchange(_ptr, nullptr);
    if (prev != nullptr) { prev->release(); }
  }

  [[nodiscard]] async_source<T>* get() const noexcept { return _ptr; }
  [[nodiscard]] async_source<T>* operator->() const noexcept { return _ptr; }
  [[nodiscard]] explicit operator bool() const noexcept { return _ptr != nullptr; }

 private:
  async_source<T>* _ptr{nullptr};
};

template <typename Derived, typename... Args>
[[nodiscard]] source_ref<typename Derived::value_type> make_source_ref(Args&&... args)
{
  return source_ref<typename Derived::value_type>(new Derived(std::forward<Args>(args)...),
                                                  adopt_ref);
}

template <typename T>
struct value_signature {
  using type = stdexec::set_value_t(T);
};

template <>
struct value_signature<void> {
  using type = stdexec::set_value_t();
};

struct empty_value_tag {};

template <typename T>
class sender_state {
 public:
  static_assert(std::is_void_v<T> || std::is_nothrow_move_constructible_v<T>,
                "io_sender<T> requires T to be void or nothrow move-constructible");

  enum class kind : std::uint8_t { empty, value, error, stopped, source };

  using stored_value_t = std::conditional_t<std::is_void_v<T>, empty_value_tag, T>;

  struct value_box {
    stored_value_t value;
  };
  struct error_tag {};
  struct error_box {
    std::exception_ptr err;
  };
  struct canceled_error_box {
    std::exception_ptr err;
  };
  struct stopped_tag {};

  sender_state() noexcept : _storage(std::in_place_index<0>) {}

  explicit sender_state(stored_value_t v) noexcept
    : _storage(std::in_place_index<1>, value_box{std::move(v)})
  {
  }

  sender_state(error_tag, std::exception_ptr err, bool is_canceled = false) noexcept
    : _storage(std::in_place_index<0>)
  {
    auto resolved = err ? std::move(err) : fallback_bad_alloc_ptr();
    if (is_canceled) {
      _storage.template emplace<3>(canceled_error_box{std::move(resolved)});
    } else {
      _storage.template emplace<2>(error_box{std::move(resolved)});
    }
  }

  explicit sender_state(stopped_tag) noexcept : _storage(std::in_place_index<4>) {}

  explicit sender_state(source_ref<T> src) noexcept : _storage(std::in_place_index<0>)
  {
    if (src) { _storage.template emplace<5>(std::move(src)); }
  }

  sender_state(sender_state&& other) noexcept : _storage(std::move(other._storage))
  {
    other.reset();
  }

  sender_state& operator=(sender_state&& other) noexcept
  {
    if (this == &other) { return *this; }
    reset();
    switch (other._storage.index()) {
      case 1: _storage.template emplace<1>(std::move(std::get<1>(other._storage))); break;
      case 2: _storage.template emplace<2>(std::move(std::get<2>(other._storage))); break;
      case 3: _storage.template emplace<3>(std::move(std::get<3>(other._storage))); break;
      case 4: _storage.template emplace<4>(); break;
      case 5: _storage.template emplace<5>(std::move(std::get<5>(other._storage))); break;
      default: break;
    }
    other.reset();
    return *this;
  }

  sender_state(sender_state const&)            = delete;
  sender_state& operator=(sender_state const&) = delete;

  ~sender_state() noexcept = default;

  void reset() noexcept { _storage.template emplace<0>(); }

  [[nodiscard]] kind state_kind() const noexcept
  {
    switch (_storage.index()) {
      case 1: return kind::value;
      case 2:
      case 3: return kind::error;
      case 4: return kind::stopped;
      case 5: return kind::source;
      default: return kind::empty;
    }
  }

  [[nodiscard]] bool error_is_canceled() const noexcept { return _storage.index() == 3; }

  [[nodiscard]] stored_value_t take_value() noexcept
  {
    stored_value_t out = std::move(std::get<1>(_storage).value);
    reset();
    return out;
  }

  [[nodiscard]] std::exception_ptr take_error() noexcept
  {
    std::exception_ptr out = (_storage.index() == 3) ? std::move(std::get<3>(_storage).err)
                                                     : std::move(std::get<2>(_storage).err);
    reset();
    return out ? out : fallback_bad_alloc_ptr();
  }

  [[nodiscard]] source_ref<T> take_source() noexcept
  {
    source_ref<T> out = std::move(std::get<5>(_storage));
    reset();
    return out;
  }

  [[nodiscard]] source_ref<T> const& peek_source() const noexcept { return std::get<5>(_storage); }

 private:
  std::variant<std::monostate, value_box, error_box, canceled_error_box, stopped_tag, source_ref<T>>
    _storage;
};

struct sender_access;

}  // namespace detail

/**
 * @brief Concrete, move-only, lazy P2300/stdexec sender for asynchronous cuCascade I/O operations.
 *
 * No I/O is submitted until the connected operation state's `start()` is invoked. Destroying an
 * unstarted sender or an unstarted connected operation state has no receiver completion and
 * releases any unsubmitted resources cleanly.
 *
 * Immediate values, already-captured errors, and stopped outcomes are stored inline so delivering
 * them requires zero heap allocations even under sustained OOM.
 */
template <typename T>
class io_sender {
 public:
  static_assert(std::is_void_v<T> || std::is_nothrow_move_constructible_v<T>,
                "io_sender<T> requires T to be void or nothrow move-constructible");

  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<typename detail::value_signature<T>::type,
                                   stdexec::set_error_t(std::exception_ptr),
                                   stdexec::set_stopped_t()>;

  io_sender() noexcept                       = default;
  io_sender(io_sender&&) noexcept            = default;
  io_sender& operator=(io_sender&&) noexcept = default;
  io_sender(io_sender const&)                = delete;
  io_sender& operator=(io_sender const&)     = delete;
  ~io_sender() noexcept                      = default;

  template <typename Receiver>
  class operation : private detail::waiter<T> {
   public:
    using operation_state_concept = stdexec::operation_state_t;

    operation(Receiver receiver, detail::sender_state<T> state) noexcept(
      std::is_nothrow_move_constructible_v<Receiver>)
      : _receiver(std::move(receiver)), _state(std::move(state))
    {
    }

    ~operation() noexcept
    {
      if constexpr (has_stop_callback) { _stop_callback.reset(); }
      _state.reset();
    }

    operation(operation const&)            = delete;
    operation& operator=(operation const&) = delete;
    operation(operation&&)                 = delete;
    operation& operator=(operation&&)      = delete;

    void start() & noexcept
    {
      detail::defer_destroy_scope defer_guard;

      using kind = typename detail::sender_state<T>::kind;
      switch (_state.state_kind()) {
        case kind::empty: {
          auto err = detail::make_error_ptr<std::logic_error>(
            "cucascade::io: cannot start an empty or moved-from io_sender");
          detail::completion_callback_scope cb_guard;
          stdexec::set_error(std::move(_receiver), std::move(err));
          return;
        }
        case kind::error: {
          bool const is_canceled = _state.error_is_canceled();
          std::exception_ptr err = _state.take_error();
          detail::completion_callback_scope cb_guard;
          if constexpr (requires(Receiver&& r, std::exception_ptr e, bool c) {
                          std::move(r).set_error_classified(std::move(e), c);
                        }) {
            std::move(_receiver).set_error_classified(std::move(err), is_canceled);
          } else {
            stdexec::set_error(std::move(_receiver), std::move(err));
          }
          return;
        }
        case kind::stopped: {
          _state.reset();
          detail::completion_callback_scope cb_guard;
          stdexec::set_stopped(std::move(_receiver));
          return;
        }
        case kind::value: {
          if constexpr (has_stop_callback) {
            if (stdexec::get_stop_token(stdexec::get_env(_receiver)).stop_requested()) {
              _state.reset();
              detail::completion_callback_scope cb_guard;
              stdexec::set_stopped(std::move(_receiver));
              return;
            }
          }
          if constexpr (std::is_void_v<T>) {
            _state.reset();
            detail::completion_callback_scope cb_guard;
            stdexec::set_value(std::move(_receiver));
          } else {
            T val = _state.take_value();
            detail::completion_callback_scope cb_guard;
            stdexec::set_value(std::move(_receiver), std::move(val));
          }
          return;
        }
        case kind::source: break;
      }

      detail::source_ref<T> keep = _state.peek_source();
      this->notify               = &operation::on_notify;
      if constexpr (requires { Receiver::k_external_failure_attribution; }) {
        this->external_failure_attribution = Receiver::k_external_failure_attribution;
      }

      if constexpr (has_stop_callback) {
        try {
          auto token = stdexec::get_stop_token(stdexec::get_env(_receiver));
          _stop_callback.emplace(std::move(token), stop_request{keep.get()});
        } catch (...) {
          auto err = std::current_exception();
          if (!err) { err = detail::fallback_bad_alloc_ptr(); }
          _state.reset();
          keep.reset();
          detail::completion_callback_scope cb_guard;
          stdexec::set_error(std::move(_receiver), std::move(err));
          return;
        }
      }

      // Per I-STOP-BEFORE-START / I-SELF-DESTROY, `this` may be destroyed synchronously inside
      // `keep->start(*this)`. Do not touch `this` afterwards; `keep` is released inside
      // `defer_guard`.
      keep->start(*this);
    }

   private:
    struct stop_request {
      detail::async_source<T>* src;

      void operator()() const noexcept
      {
        // Retain an independent reference before invoking request_stop() so even if a synchronous
        // completion destroys Operation (and this stop_callback), we never touch `this` afterwards.
        detail::defer_destroy_scope defer_guard;
        detail::source_ref<T> keep(src, detail::retain_ref);
        keep->request_stop();
      }
    };

    struct no_stop_callback {};

    using stop_token_t                      = stdexec::stop_token_of_t<stdexec::env_of_t<Receiver>>;
    static constexpr bool has_stop_callback = !stdexec::unstoppable_token<stop_token_t>;
    using stop_callback_storage_t =
      std::conditional_t<has_stop_callback,
                         std::optional<stdexec::stop_callback_for_t<stop_token_t, stop_request>>,
                         no_stop_callback>;

    static void on_notify(detail::waiter_base* base) noexcept
    {
      detail::defer_destroy_scope defer_guard;
      auto& self = static_cast<operation&>(static_cast<detail::waiter<T>&>(*base));

      // Keep the source alive while disarming the stop callback so a concurrent stop thread
      // always observes a live source, then clear Operation's reference before invoking the
      // receiver (I-SELF-DESTROY).
      detail::source_ref<T> src_keep = self._state.take_source();
      if constexpr (has_stop_callback) { self._stop_callback.reset(); }

      auto const outcome = self.result;
      if (outcome == detail::waiter_outcome::value) {
        if constexpr (std::is_void_v<T>) {
          src_keep.reset();
          detail::completion_callback_scope cb_guard;
          stdexec::set_value(std::move(self._receiver));
        } else {
          T val = std::move(*self.value);
          self.value.reset();
          src_keep.reset();
          detail::completion_callback_scope cb_guard;
          stdexec::set_value(std::move(self._receiver), std::move(val));
        }
      } else if (outcome == detail::waiter_outcome::error) {
        std::exception_ptr err = std::move(self.error);
        if (!err) { err = detail::fallback_bad_alloc_ptr(); }
        bool const is_canceled = self.error_is_canceled;
        src_keep.reset();
        detail::completion_callback_scope cb_guard;
        if constexpr (requires(Receiver&& r, std::exception_ptr e, bool c) {
                        std::move(r).set_error_classified(std::move(e), c);
                      }) {
          std::move(self._receiver).set_error_classified(std::move(err), is_canceled);
        } else {
          stdexec::set_error(std::move(self._receiver), std::move(err));
        }
      } else {
        bool const by_shutdown = self.stopped_by_shutdown;
        src_keep.reset();
        detail::completion_callback_scope cb_guard;
        if constexpr (requires(Receiver&& r, bool s) { std::move(r).set_stopped_classified(s); }) {
          std::move(self._receiver).set_stopped_classified(by_shutdown);
        } else {
          stdexec::set_stopped(std::move(self._receiver));
        }
      }
    }

    Receiver _receiver;
    detail::sender_state<T> _state;
    // Declared last so it is destroyed first on teardown.
    [[no_unique_address]] stop_callback_storage_t _stop_callback{};
  };

  template <stdexec::receiver_of<completion_signatures> Receiver>
  [[nodiscard]] operation<std::decay_t<Receiver>> connect(Receiver&& receiver) && noexcept(
    std::is_nothrow_constructible_v<std::decay_t<Receiver>, Receiver&&>)
  {
    return operation<std::decay_t<Receiver>>(std::forward<Receiver>(receiver), std::move(_state));
  }

 private:
  friend struct detail::sender_access;

  explicit io_sender(detail::sender_state<T> state) noexcept : _state(std::move(state)) {}

  detail::sender_state<T> _state{};
};

namespace detail {

struct sender_access {
  template <typename T>
  [[nodiscard]] static io_sender<T> make_value(T value) noexcept
  {
    return io_sender<T>(sender_state<T>(std::move(value)));
  }

  [[nodiscard]] static io_sender<void> make_void_value() noexcept
  {
    return io_sender<void>(sender_state<void>(empty_value_tag{}));
  }

  template <typename T>
  [[nodiscard]] static io_sender<T> make_error(std::exception_ptr err,
                                               bool is_canceled = false) noexcept
  {
    return io_sender<T>(
      sender_state<T>(typename sender_state<T>::error_tag{}, std::move(err), is_canceled));
  }

  template <typename T>
  [[nodiscard]] static io_sender<T> make_stopped() noexcept
  {
    return io_sender<T>(sender_state<T>(typename sender_state<T>::stopped_tag{}));
  }

  template <typename T>
  [[nodiscard]] static io_sender<T> make_source(source_ref<T> src) noexcept
  {
    return io_sender<T>(sender_state<T>(std::move(src)));
  }

  template <typename T>
  [[nodiscard]] static bool is_inline_error(io_sender<T> const& sender) noexcept
  {
    return sender._state.state_kind() == sender_state<T>::kind::error;
  }
};

template <typename T>
[[nodiscard]] inline io_sender<T> make_value_sender(T value) noexcept
{
  return sender_access::make_value<T>(std::move(value));
}

[[nodiscard]] inline io_sender<void> make_done_sender() noexcept
{
  return sender_access::make_void_value();
}

template <typename T>
[[nodiscard]] inline io_sender<T> make_error_sender(std::exception_ptr err,
                                                    bool is_canceled = false) noexcept
{
  return sender_access::make_error<T>(std::move(err), is_canceled);
}

template <typename T>
[[nodiscard]] inline io_sender<T> make_stopped_sender() noexcept
{
  return sender_access::make_stopped<T>();
}

template <typename T>
[[nodiscard]] inline io_sender<T> make_source_sender(source_ref<T> src) noexcept
{
  return sender_access::make_source<T>(std::move(src));
}

template <typename T>
[[nodiscard]] inline bool is_inline_error(io_sender<T> const& sender) noexcept
{
  return sender_access::is_inline_error(sender);
}

}  // namespace detail

/**
 * @brief Synchronously execute an io_sender<T> on the calling thread via stdexec::sync_wait.
 *
 * Returns T (or void), rethrows any error as-is, and translates a stopped completion to
 * `std::system_error(std::make_error_code(std::errc::operation_canceled))`.
 *
 * Must not be called from a reactor, cache completion worker, or thread depended upon by the
 * target CUDA stream.
 */
template <typename T>
[[nodiscard]] T sync_wait(io_sender<T>&& sender)
{
  auto result = stdexec::sync_wait(std::move(sender));
  if (!result.has_value()) {
    throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                            "cucascade::io: operation canceled");
  }
  return std::move(std::get<0>(*result));
}

inline void sync_wait(io_sender<void>&& sender)
{
  auto result = stdexec::sync_wait(std::move(sender));
  if (!result.has_value()) {
    throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                            "cucascade::io: operation canceled");
  }
}

}  // namespace cucascade::io
