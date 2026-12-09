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

// Compiled with -Dkvikio=cucascade_kvikio (cmake/kvikio_private.cmake): every `kvikio` below, and
// in KvikIO's headers, names the private copy.

#include "io/uring/kvikio_host_reads.hpp"

#include <cucascade/io/cache/types.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/log/logging.hpp>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/logger.hpp>

#include <stdexec/execution.hpp>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

namespace cucascade::io::uring {

namespace kx = kvikio::experimental;

namespace {

std::atomic<std::uint64_t> served_reads{0};
std::atomic<std::uint64_t> served_cache_fills{0};
std::atomic<void (*)(std::string const&)> open_hook{nullptr};

[[nodiscard]] std::exception_ptr cancelled(char const* what)
{
  return std::make_exception_ptr(
    std::system_error(std::make_error_code(std::errc::operation_canceled), what));
}

void forward_record(int lvl, char const* message)
{
  auto const level = lvl <= 0   ? log::level::trace
                     : lvl == 1 ? log::level::debug
                     : lvl == 2 ? log::level::info
                     : lvl == 3 ? log::level::warn
                                : log::level::error;
  CUCASCADE_LOG_IMPL(level, "kvikio: {}", std::string_view{message});
}

[[nodiscard]] rapids_logger::level_enum to_kvikio_level(log::level level) noexcept
{
  switch (level) {
    case log::level::trace: return rapids_logger::level_enum::trace;
    case log::level::debug: return rapids_logger::level_enum::debug;
    case log::level::info: return rapids_logger::level_enum::info;
    case log::level::warn: return rapids_logger::level_enum::warn;
    case log::level::error: return rapids_logger::level_enum::error;
    case log::level::fatal: return rapids_logger::level_enum::critical;
    case log::level::off: return rapids_logger::level_enum::off;
  }
  return rapids_logger::level_enum::warn;
}

/// Forward KvikIO's log records to cuCascade's sink, once per process however many contexts are
/// created. A level set with KVIKIO_LOG_LEVEL is kept, with KvikIO's own sink; otherwise KvikIO,
/// which logs nothing by default, takes cuCascade's threshold of this moment.
void forward_kvikio_logs() noexcept
{
  static std::once_flag once;
  std::call_once(once, [] {
    try {
      auto& logger = kvikio::default_logger();
      if (std::getenv("KVIKIO_LOG_LEVEL") == nullptr) {
        logger.set_level(to_kvikio_level(log::get_min_level()));
      }
      logger.sinks().push_back(std::make_shared<rapids_logger::callback_sink_mt>(&forward_record));
    } catch (std::exception const& e) {
      CUCASCADE_LOG_WARN("kvikio host reads: cannot forward KvikIO's log: {}", e.what());
    }
  });
}

/// A local file opened by the context's reactors and by KvikIO.
class kvikio_object final : public local_io_object {
 public:
  kvikio_object(local_io_object&& file, kx::io_object handle)
    : local_io_object(std::move(file)), _handle(std::move(handle))
  {
  }

  [[nodiscard]] kx::io_object const& handle() const noexcept { return _handle; }

 private:
  kx::io_object _handle;
};

[[nodiscard]] kvikio_object const& as_kvikio(io_object const& object)
{
  auto const* file = dynamic_cast<kvikio_object const*>(&object);
  if (file == nullptr) {
    throw std::invalid_argument("kvikio host reads: the object was not opened through KvikIO");
  }
  return *file;
}

[[nodiscard]] kx::io_priority to_kvikio_priority(io_priority priority) noexcept
{
  return resolve_priority(priority, io_priority::high) == io_priority::low ? kx::io_priority::low
                                                                           : kx::io_priority::high;
}

/// Constructs what @p make returns in place, for an operation state, which cannot be moved.
template <class Make>
struct in_place_from {
  Make make;
  // NOLINTNEXTLINE(google-explicit-constructor)
  operator std::invoke_result_t<Make>() && { return make(); }
};
template <class Make>
in_place_from(Make) -> in_place_from<Make>;

struct readv_job;

/// Receives the next ready record of a job's batch.
struct record_receiver {
  using receiver_concept = stdexec::receiver_t;
  readv_job* job;

  void set_value(std::optional<kx::fragment_ready> record) && noexcept;
  void set_error(std::exception_ptr error) && noexcept;
  void set_stopped() && noexcept;
};

/// Receives the terminal state of a job's batch (when no slice wants per-chunk completions).
struct done_receiver {
  using receiver_concept = stdexec::receiver_t;
  readv_job* job;

  void set_value(std::size_t) && noexcept;
  void set_error(std::exception_ptr error) && noexcept;
  void set_stopped() && noexcept;
};

/**
 * One readv: the caller's slices (their completions), the KvikIO batch built from them and the
 * caller's promise. A record's id indexes `targets`: a contiguous slice, or one cache chunk.
 *
 * It owns itself from submission (`self`) until `finish`, which may destroy it while the operation
 * that completed is still on the stack: KvikIO does not touch a waiter after notifying it, and
 * nothing here touches the job after `finish`.
 */
struct readv_job {
  struct target {
    std::size_t slice{0};
    cache::cached_chunk* chunk{nullptr};  ///< null for a contiguous slice
    bool reported{false};
  };

  std::vector<prepared_io_slice> slices;
  std::vector<kx::batch_slice> batch;
  std::vector<kx::host_fragment> fragments;
  std::vector<target> targets;
  std::size_t bytes{0};
  bool report{false};
  kx::read_batch reads;
  exec::promise<std::size_t> promise;
  std::shared_ptr<readv_job> self;

  // One operation at a time takes the next record; it is reused, so a record costs no allocation.
  std::optional<stdexec::connect_result_t<kx::fragment_sender, record_receiver>> next_op;
  std::optional<stdexec::connect_result_t<kx::bytes_sender, done_receiver>> done_op;
  // A record that arrives inside start() asks pump's loop for the next one instead of recursing.
  std::mutex mutex;
  bool starting{false};
  bool again{false};

  void complete(target& t, bool success) noexcept
  {
    t.reported  = true;
    auto& slice = slices[t.slice];
    if (slice.on_complete == nullptr) return;
    if (t.chunk != nullptr) {
      (*slice.on_complete)(std::span<cache::cached_chunk* const>{&t.chunk, 1}, success);
    } else {
      (*slice.on_complete)(std::span<cache::cached_chunk* const>{}, success);
    }
  }

  void finish(std::exception_ptr error, bool stopped) noexcept
  {
    auto keep          = std::move(self);
    bool const success = error == nullptr && !stopped;
    for (auto& t : targets) {
      if (!t.reported) complete(t, success);
    }
    try {
      if (error != nullptr) {
        promise.set_exception(std::move(error));
      } else if (stopped) {
        promise.set_exception(cancelled("kvikio host reads: the read was cancelled"));
      } else {
        promise.set_value(bytes);
      }
    } catch (...) {
      CUCASCADE_LOG_ERROR("kvikio host reads: cannot complete a read");
    }
  }

  void on_record(std::optional<kx::fragment_ready> record) noexcept
  {
    if (!record.has_value()) {
      finish(nullptr, false);
      return;
    }
    if (record->id < targets.size()) { complete(targets[record->id], true); }
    {
      std::lock_guard lock(mutex);
      if (starting) {
        again = true;
        return;
      }
    }
    pump();
  }

  /// Take records until one does not arrive inside start(). Only called while no record operation
  /// is outstanding, so `self` is set.
  void pump() noexcept
  {
    auto const keep = self;
    for (;;) {
      {
        std::lock_guard lock(mutex);
        starting = true;
        again    = false;
      }
      next_op.emplace(in_place_from{
        [this] { return stdexec::connect(reads.next_ready(), record_receiver{this}); }});
      stdexec::start(*next_op);
      std::lock_guard lock(mutex);
      starting = false;
      if (!again) return;
    }
  }

  void wait_done() noexcept
  {
    done_op.emplace(
      in_place_from{[this] { return stdexec::connect(reads.completion(), done_receiver{this}); }});
    stdexec::start(*done_op);
  }
};

void record_receiver::set_value(std::optional<kx::fragment_ready> record) && noexcept
{
  job->on_record(std::move(record));
}
void record_receiver::set_error(std::exception_ptr error) && noexcept { job->finish(error, false); }
void record_receiver::set_stopped() && noexcept { job->finish(nullptr, true); }

void done_receiver::set_value(std::size_t) && noexcept { job->finish(nullptr, false); }
void done_receiver::set_error(std::exception_ptr error) && noexcept { job->finish(error, false); }
void done_receiver::set_stopped() && noexcept { job->finish(nullptr, true); }

}  // namespace

struct kvikio_host_reads::state {
  std::size_t chunk_bytes{0};
  std::mutex mutex;
  std::shared_ptr<kx::io_context> context;  ///< null once shut down

  [[nodiscard]] std::shared_ptr<kx::io_context> get()
  {
    std::lock_guard lock(mutex);
    if (context == nullptr) {
      throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                              "kvikio host reads: the context was shut down");
    }
    return context;
  }
};

kvikio_host_reads::kvikio_host_reads(std::size_t n_reactors, std::size_t chunk_bytes)
  : _state{std::make_shared<state>()}
{
  forward_kvikio_logs();
  kx::io_context_options options;
  options.transport        = kx::transport_kind::uring;
  options.uring.n_reactors = n_reactors;
  // Host reads stage nothing.
  options.staging.budget_bytes = 0;
  _state->chunk_bytes          = chunk_bytes;
  _state->context              = std::make_shared<kx::io_context>(std::move(options));
}

kvikio_host_reads::~kvikio_host_reads() { shutdown(); }

void kvikio_host_reads::shutdown() noexcept
{
  std::shared_ptr<kx::io_context> context;
  {
    std::lock_guard lock(_state->mutex);
    context = std::move(_state->context);
  }
  // Destroying the last reference closes the context and waits for its reads; a read in flight
  // holds a reference until it is submitted.
}

bool kvikio_host_reads::serves(io_object const& object) noexcept
{
  return dynamic_cast<kvikio_object const*>(&object) != nullptr;
}

std::uint64_t kvikio_host_reads::reads_served() noexcept
{
  return served_reads.load(std::memory_order_relaxed);
}

std::uint64_t kvikio_host_reads::cache_fills_served() noexcept
{
  return served_cache_fills.load(std::memory_order_relaxed);
}

void kvikio_host_reads::set_open_hook_for_testing(void (*hook)(std::string const& path)) noexcept
{
  open_hook.store(hook, std::memory_order_release);
}

void kvikio_host_reads::log_for_testing(char const* message)
{
  kvikio::default_logger().log(rapids_logger::level_enum::warn, std::string{message});
}

std::unique_ptr<local_io_object> kvikio_host_reads::open(std::unique_ptr<local_io_object> object)
{
  if (auto* const hook = open_hook.load(std::memory_order_acquire); hook != nullptr) {
    hook(object->object_path());
  }
  auto handle          = _state->get()->open(object->object_path());
  auto const mine      = object->identity();
  auto const theirs    = handle.identity();
  bool const same_file = mine.kind == identity_kind::local_stat &&
                         theirs.kind == kx::object_identity::kind_type::local_stat &&
                         mine.device == theirs.device && mine.inode == theirs.inode &&
                         mine.size == theirs.size && mine.ctime_ns == theirs.ctime_ns;
  if (!same_file) {
    throw descriptor_mismatch_error("kvikio host reads: '" + object->object_path() +
                                    "' changed between the reactor's open and KvikIO's");
  }
  return std::make_unique<kvikio_object>(std::move(*object), std::move(handle));
}

std::size_t kvikio_host_reads::read(io_object const& object,
                                    std::size_t offset,
                                    std::size_t size,
                                    std::uint8_t* destination)
{
  auto const& file  = as_kvikio(object);
  auto const length = file.size();
  if (offset >= length) return 0;
  size = std::min(size, length - offset);
  if (size == 0) return 0;
  auto const context = _state->get();
  served_reads.fetch_add(1, std::memory_order_relaxed);
  auto result =
    stdexec::sync_wait(context->read(file.handle(), kx::file_range{offset, size}, destination));
  if (!result.has_value()) { std::rethrow_exception(cancelled("kvikio host reads: cancelled")); }
  return std::get<0>(*result);
}

exec::semi_future<std::size_t> kvikio_host_reads::readv(
  io_object const& object, std::vector<prepared_io_slice>&& input) noexcept
{
  auto job = std::make_shared<readv_job>();
  try {
    auto const& file  = as_kvikio(object);
    auto const length = file.size();

    // As templated_ioctx::mixed_readv_async_io: drop what is outside the object (its completion
    // reports failure: success would publish never-filled chunks), clamp the rest.
    job->slices.reserve(input.size());
    std::size_t chunks = 0;
    for (auto& slice : input) {
      if (slice.rng.size == 0 || slice.rng.offset >= length) {
        if (slice.on_complete != nullptr) {
          (*slice.on_complete)(slice.h_buffer.fragments(), false);
          slice.on_complete.reset();
        }
        continue;
      }
      slice.rng.size = std::min(slice.rng.size, length - slice.rng.offset);
      job->bytes += slice.rng.size;
      job->report = job->report || slice.on_complete != nullptr;
      chunks += slice.h_buffer.fragments().size();
      job->slices.push_back(std::move(slice));
    }
    input.clear();
    auto future = job->promise.get_semi_future();
    if (job->slices.empty()) {
      job->promise.set_value(std::size_t{0});
      return future;
    }

    // A contiguous slice is one KvikIO slice. A cache slice reads the fill span of each chunk (as
    // the reactors plan it), clipped to the object; chunks whose spans follow each other form one
    // KvikIO slice of fragments. A chunk whose span starts at the end reads nothing and is done.
    job->fragments.reserve(chunks);
    job->targets.reserve(job->slices.size() + chunks);
    std::vector<std::size_t> done_at_once;
    for (std::size_t index = 0; index < job->slices.size(); ++index) {
      auto const& slice = job->slices[index];
      if (slice.is_contiguous()) {
        auto* const host = std::get<std::uint8_t*>(slice.h_buffer.buffer);
        if (host == nullptr) { throw std::invalid_argument("host readv destination is null"); }
        job->targets.push_back({index, nullptr});
        job->batch.push_back(kx::batch_slice{
          kx::file_range{slice.rng.offset, slice.rng.size}, host, {}, {}, job->targets.size() - 1});
        continue;
      }
      auto const slice_chunks = slice.h_buffer.fragments();
      if (slice_chunks.empty()) {
        throw std::invalid_argument("kvikio host reads: a fragmented slice has no chunks");
      }
      std::size_t run_first = job->fragments.size();
      std::size_t run_begin = 0;
      std::size_t run_end   = 0;
      auto close_run        = [&] {
        if (job->fragments.size() == run_first) return;
        job->batch.push_back(
          kx::batch_slice{kx::file_range{run_begin, run_end - run_begin},
                          nullptr,
                          std::span<kx::host_fragment const>{job->fragments.data() + run_first,
                                                             job->fragments.size() - run_first}});
        run_first = job->fragments.size();
      };
      for (auto* chunk : slice_chunks) {
        if (chunk == nullptr || chunk->data == nullptr) {
          throw std::invalid_argument("kvikio host reads: a cache chunk is not allocated");
        }
        auto [begin, end] =
          cache::fill_span(chunk->state.get_fill(), chunk->offset, _state->chunk_bytes);
        end = std::min(end, length);
        job->targets.push_back({index, chunk});
        auto const id = job->targets.size() - 1;
        if (begin >= end) {
          done_at_once.push_back(id);
          continue;
        }
        if (job->fragments.size() != run_first && begin != run_end) { close_run(); }
        if (job->fragments.size() == run_first) { run_begin = begin; }
        run_end = end;
        job->fragments.push_back(kx::host_fragment{
          kx::file_range{begin, end - begin}, chunk->data + (begin - chunk->offset), id});
      }
      close_run();
    }

    kx::batch_read_options options;
    options.priority         = to_kvikio_priority(job->slices.front().priority);
    options.report_fragments = job->report;
    auto const context       = _state->get();
    job->reads               = context->batch_read(file.handle(), job->batch, options);
    // Submitted: nothing below throws, so the I/O is never left running behind an error.
    served_reads.fetch_add(1, std::memory_order_relaxed);
    if (chunks != 0) { served_cache_fills.fetch_add(1, std::memory_order_relaxed); }
    for (auto const id : done_at_once) {
      job->complete(job->targets[id], true);
    }
    job->self = job;
    if (job->report) {
      job->pump();
    } else {
      job->wait_done();
    }
    return future;
  } catch (...) {
    auto const error = std::current_exception();
    // Nothing was submitted: every completion reports failure.
    for (auto& slice : job->slices) {
      if (slice.on_complete != nullptr) { (*slice.on_complete)(slice.h_buffer.fragments(), false); }
    }
    for (auto& slice : input) {
      if (slice.on_complete != nullptr) { (*slice.on_complete)(slice.h_buffer.fragments(), false); }
    }
    return exec::make_semi_future<std::size_t>(exec::try_t<std::size_t>(error));
  }
}

}  // namespace cucascade::io::uring
