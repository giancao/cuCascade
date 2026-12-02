// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cucascade/exec/completion_controller.hpp>
#include <cucascade/io/cache/types.hpp>
#include <cucascade/io/local_file.hpp>

#include <stdexec/coroutine.hpp>

namespace cucascade::io::cache {
using prefetch_terminal = exec::invocable<void(exec::try_t<std::size_t>&&) &&>;

/// The aliasing file handle pins cache storage until both the observer and all
/// backend requests release it, including if allocating a sender observer fails.
struct local_prefetch_fill {
  std::shared_ptr<io_object const> file;
  std::shared_ptr<exec::completion_controller::slot> admission;
  prefetch_terminal terminal;
  std::vector<cached_chunk*> unpublished;
  exec::try_t<std::size_t> result;

  ~local_prefetch_fill()
  {
    if (!terminal) return;
    for (auto* chunk : unpublished) {
      if (chunk) std::ignore = chunk->state.mark_load_failed();
    }
    std::move(terminal)(std::move(result));
  }
};

inline stdexec::task<void> collect_local_prefetch(kvikio::io::local::read_batch batch,
                                                  std::shared_ptr<local_prefetch_fill> fill)
{
  try {
    while (auto event = co_await batch.next_ready()) {
      auto*& chunk = fill->unpublished[event->slice_index];
      publish_chunk_fill(std::span{&chunk, 1}, true);
      chunk = nullptr;
    }
    fill->result = co_await batch.completion();
  } catch (...) {
    fill->result = std::current_exception();
  }
}

/// Return false if setup failed before taking ownership of the caller's terminal.
inline bool start_local_prefetch(engine_ioctx& ctx,
                                 std::shared_ptr<io_object const> file,
                                 std::span<prepared_io_slice const> prepared,
                                 std::shared_ptr<exec::completion_controller::slot> admission,
                                 prefetch_terminal& terminal)
{
  namespace api   = kvikio::io::local;
  auto fill       = std::make_shared<local_prefetch_fill>();
  fill->file      = std::move(file);
  fill->admission = std::move(admission);
  std::vector<api::read_slice> slices;
  slices.reserve(prepared.size());
  fill->unpublished.reserve(prepared.size());
  for (auto const& s : prepared) {
    auto fragments = s.h_buffer.fragments();
    if (fragments.size() != 1) return false;
    auto const& f = fragments.front();
    slices.push_back({s.rng, kvikio::io::host_view{f.data, f.size}, f.handle});
    fill->unpublished.push_back(chunk_of(f.handle));
  }
  auto io     = local_file_io(ctx);
  auto object = io.attach(std::shared_ptr<io_object const>{fill, fill->file.get()});
  // A stopped observer (e.g. context shutdown) also rolls back unpublished chunks.
  fill->result   = std::make_exception_ptr(std::runtime_error("local prefetch stopped"));
  fill->terminal = std::move(terminal);
  try {
    auto batch = io.batch_read(object, std::move(slices), {.priority = io_priority::low});
    ::exec::start_detached(
      stdexec::starts_on(stdexec::inline_scheduler{},
                         collect_local_prefetch(std::move(batch), fill)) |
      stdexec::upon_error([fill](std::exception_ptr e) noexcept { fill->result = e; }));
  } catch (...) {
    fill->result = std::current_exception();
  }
  return true;
}
}  // namespace cucascade::io::cache
