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
#include <array>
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
std::atomic<void (*)(void*) noexcept> chunk_ready_hook{nullptr};
std::atomic<void*> chunk_ready_hook_arg{nullptr};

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
  kvikio_object(local_io_object&& file, kx::IoObject handle)
    : local_io_object(std::move(file)), _handle(std::move(handle))
  {
  }

  [[nodiscard]] kx::IoObject const& handle() const noexcept { return _handle; }

 private:
  kx::IoObject _handle;
};

[[nodiscard]] kvikio_object const& as_kvikio(io_object const& object)
{
  auto const* file = dynamic_cast<kvikio_object const*>(&object);
  if (file == nullptr) {
    throw std::invalid_argument("kvikio host reads: the object was not opened through KvikIO");
  }
  return *file;
}

[[nodiscard]] kx::IoPriority to_kvikio_priority(io_priority priority) noexcept
{
  return resolve_priority(priority, io_priority::high) == io_priority::low ? kx::IoPriority::LOW
                                                                           : kx::IoPriority::HIGH;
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

/// Receives the terminal state of a job's batch.
struct done_receiver {
  using receiver_concept = stdexec::receiver_t;
  readv_job* job;

  void set_value(std::size_t) && noexcept;
  void set_error(std::exception_ptr error) && noexcept;
  void set_stopped() && noexcept;
};

/**
 * One readv: the caller's slices (their completions), the KvikIO batch built from them, the
 * in-place sender operation state, and the caller's promise. A ReadyChunk's id indexes `targets`: a
 * contiguous slice, or one cache chunk.
 *
 * It owns itself from `start()` (`self`) until `finish`, which may destroy it while the operation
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
  std::vector<kx::ReadSlice> batch;
  std::vector<kx::HostChunk> chunks;
  std::vector<target> targets;
  std::size_t bytes{0};
  bool report{false};
  exec::promise<std::size_t> promise;
  std::shared_ptr<readv_job> self;
  std::optional<stdexec::connect_result_t<kx::BytesSender, done_receiver>> op;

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

  static void on_chunk_ready(std::span<kx::ReadyChunk const> ready, void* user) noexcept
  {
    auto* job                       = static_cast<readv_job*>(user);
    constexpr std::size_t max_batch = 32;
    std::array<cache::cached_chunk*, max_batch> cached{};
    std::size_t cached_count = 0;
    std::size_t cached_slice = 0;
    auto flush_cached        = [&]() noexcept {
      if (cached_count == 0) return;
      auto& slice = job->slices[cached_slice];
      if (slice.on_complete != nullptr) {
        (*slice.on_complete)(std::span<cache::cached_chunk* const>{cached.data(), cached_count},
                             true);
      }
      cached_count = 0;
    };
    for (auto const& chunk : ready) {
      auto const idx = static_cast<std::size_t>(chunk.id);
      if (idx >= job->targets.size()) continue;
      auto& target = job->targets[idx];
      if (target.chunk == nullptr) {
        flush_cached();
        job->complete(target, true);
        continue;
      }
      target.reported = true;
      if (cached_count != 0 && (target.slice != cached_slice || cached_count == max_batch)) {
        flush_cached();
      }
      cached_slice           = target.slice;
      cached[cached_count++] = target.chunk;
    }
    flush_cached();
    if (auto* const hook = chunk_ready_hook.load(std::memory_order_acquire); hook != nullptr) {
      hook(chunk_ready_hook_arg.load(std::memory_order_relaxed));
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
};

void done_receiver::set_value(std::size_t) && noexcept { job->finish(nullptr, false); }
void done_receiver::set_error(std::exception_ptr error) && noexcept { job->finish(error, false); }
void done_receiver::set_stopped() && noexcept { job->finish(nullptr, true); }

}  // namespace

struct kvikio_host_reads::state {
  std::size_t chunk_bytes{0};
  std::mutex mutex;
  std::shared_ptr<kx::IoContext> context;  ///< null once shut down

  [[nodiscard]] std::shared_ptr<kx::IoContext> get()
  {
    std::lock_guard lock(mutex);
    if (context == nullptr) {
      throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                              "kvikio host reads: the context was shut down");
    }
    return context;
  }
};

kvikio_host_reads::kvikio_host_reads(std::size_t n_reactors,
                                     std::size_t chunk_bytes,
                                     uring::config const& config)
  : _state{std::make_shared<state>()}
{
  forward_kvikio_logs();
  kx::IoContextOptions options;
  options.transport             = kx::TransportPolicy::IO_URING;
  options.io_uring.num_reactors = n_reactors;
  // Mirror the cache-mode-applied uring config. Note that KvikIO counts `slices_per_pass` in
  // physical operations rather than cuCascade's logical slices.
  options.io_uring.use_direct_io        = config.use_odirect;
  options.io_uring.slices_per_pass      = config.slices_per_pass;
  options.io_uring.low_service_interval = config.low_service_interval;
  _state->chunk_bytes                   = chunk_bytes;
  _state->context                       = std::make_shared<kx::IoContext>(std::move(options));
}

kvikio_host_reads::~kvikio_host_reads() { shutdown(); }

void kvikio_host_reads::shutdown() noexcept
{
  std::shared_ptr<kx::IoContext> context;
  {
    std::lock_guard lock(_state->mutex);
    context = std::move(_state->context);
  }
  // Drain explicitly on the shutdown caller thread even if another thread temporarily holds a
  // local `shared_ptr<kx::IoContext>` inside an in-progress `open()` or `readv()`.
  if (context != nullptr) {
    try {
      std::ignore = stdexec::sync_wait(context->close());
    } catch (...) {
    }
  }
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

void kvikio_host_reads::set_chunk_ready_hook_for_testing(void (*hook)(void* arg) noexcept,
                                                         void* arg) noexcept
{
  chunk_ready_hook_arg.store(arg, std::memory_order_relaxed);
  chunk_ready_hook.store(hook, std::memory_order_release);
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
  if (object->fd() < 0) {
    throw descriptor_mismatch_error("kvikio host reads: reactor descriptor is invalid for '" +
                                    object->object_path() + "'");
  }
  auto const context     = _state->get();
  auto handle            = context->open(object->object_path());
  auto const anchored    = context->open("/proc/self/fd/" + std::to_string(object->fd()));
  auto const handle_id   = handle.identity();
  auto const anchored_id = anchored.identity();
  bool const same_file   = !handle_id.empty() && handle_id == anchored_id;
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
    stdexec::sync_wait(context->read(file.handle(), kx::ReadSlice{{offset, size}, destination}));
  if (!result.has_value()) { std::rethrow_exception(cancelled("kvikio host reads: cancelled")); }
  return std::get<0>(*result);
}

exec::semi_future<std::size_t> kvikio_host_reads::readv(
  io_object const& object, std::vector<prepared_io_slice>&& input) noexcept
{
  std::shared_ptr<readv_job> job;
  exec::semi_future<std::size_t> future;
  try {
    job               = std::make_shared<readv_job>();
    future            = job->promise.get_semi_future();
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
    if (job->slices.empty()) {
      job->promise.set_value(std::size_t{0});
      return future;
    }

    // A contiguous slice is one KvikIO slice. A cache slice reads the fill span of each chunk (as
    // the reactors plan it), clipped to the object; chunks whose spans follow each other form one
    // KvikIO slice of scatter chunks. A chunk whose span starts at the end reads nothing and is
    // done.
    job->chunks.reserve(chunks);
    job->targets.reserve(job->slices.size() + chunks);
    std::vector<std::size_t> done_at_once;
    for (std::size_t index = 0; index < job->slices.size(); ++index) {
      auto const& slice = job->slices[index];
      if (slice.is_contiguous()) {
        auto* const host = std::get<std::uint8_t*>(slice.h_buffer.buffer);
        if (host == nullptr) { throw std::invalid_argument("host readv destination is null"); }
        job->targets.push_back({index, nullptr});
        job->batch.push_back(kx::ReadSlice{kx::ByteRange{slice.rng.offset, slice.rng.size},
                                           host,
                                           {},
                                           nullptr,
                                           static_cast<std::uint64_t>(job->targets.size() - 1)});
        continue;
      }
      auto const slice_chunks = slice.h_buffer.fragments();
      if (slice_chunks.empty()) {
        throw std::invalid_argument("kvikio host reads: a fragmented slice has no chunks");
      }
      std::size_t run_first = job->chunks.size();
      std::size_t run_begin = 0;
      std::size_t run_end   = 0;
      auto close_run        = [&] {
        if (job->chunks.size() == run_first) return;
        job->batch.push_back(
          kx::ReadSlice{kx::ByteRange{run_begin, run_end - run_begin},
                        nullptr,
                        std::span<kx::HostChunk const>{job->chunks.data() + run_first,
                                                       job->chunks.size() - run_first}});
        run_first = job->chunks.size();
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
        if (job->chunks.size() != run_first && begin != run_end) { close_run(); }
        if (job->chunks.size() == run_first) { run_begin = begin; }
        run_end = end;
        // For an EOF-ending chunk, the trailing bytes up to the chunk boundary belong exclusively
        // to this loading chunk and may be block-padded by KvikIO to stay on O_DIRECT.
        std::size_t const capacity =
          (end == length) ? (_state->chunk_bytes - (begin - chunk->offset)) : 0;
        job->chunks.push_back(kx::HostChunk{kx::ByteRange{begin, end - begin},
                                            chunk->data + (begin - chunk->offset),
                                            static_cast<std::uint64_t>(id),
                                            capacity});
      }
      close_run();
    }

    kx::ReadOptions options;
    options.priority = to_kvikio_priority(job->slices.front().priority);
    kx::ReadyChunkCallback on_ready{};
    if (job->report) { on_ready = kx::ReadyChunkCallback{&readv_job::on_chunk_ready, job.get()}; }

    auto const context = _state->get();
    // Lazy sender: validates and borrows `job->batch` and `job->chunks` (kept alive by `job->self`
    // until `finish()`); no I/O runs until `start()` below.
    auto sender = context->batch_read(file.handle(), job->batch, options, on_ready);

    // Everything below is noexcept: publish zero-byte chunks before any worker can touch `targets`,
    // then connect and start the batch.
    served_reads.fetch_add(1, std::memory_order_relaxed);
    if (chunks != 0) { served_cache_fills.fetch_add(1, std::memory_order_relaxed); }
    for (auto const id : done_at_once) {
      job->complete(job->targets[id], true);
    }
    job->self = job;
    job->op.emplace(
      in_place_from{[&] { return stdexec::connect(std::move(sender), done_receiver{job.get()}); }});
    stdexec::start(*job->op);
    return future;
  } catch (...) {
    auto const error = std::current_exception();
    // Nothing was started: every remaining completion reports failure exactly once.
    if (job != nullptr) {
      for (auto& slice : job->slices) {
        if (slice.on_complete != nullptr) {
          (*slice.on_complete)(slice.h_buffer.fragments(), false);
          slice.on_complete.reset();
        }
      }
    }
    for (auto& slice : input) {
      if (slice.on_complete != nullptr) {
        (*slice.on_complete)(slice.h_buffer.fragments(), false);
        slice.on_complete.reset();
      }
    }
    // Reuse the pre-allocated promise/future when available (zero allocations in catch).
    if (future.valid()) {
      try {
        job->promise.set_exception(error);
        return future;
      } catch (...) {
      }
    } else if (job != nullptr && job->promise.valid()) {
      // Satisfy the unretrieved promise before `job` is destroyed so `~promise()` does not allocate
      // a `broken_promise_error`.
      try {
        job->promise.set_exception(error);
      } catch (...) {
      }
    }
    return exec::make_semi_future<std::size_t>(exec::try_t<std::size_t>(error));
  }
}

}  // namespace cucascade::io::uring
