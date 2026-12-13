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

#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/io/uring/config.hpp>
#include <cucascade/io/uring/uring_reactor.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Host reads of local files through KvikIO's low-level API (`kvikio::experimental::IoContext`),
// built from the kvikio submodule as a private, renamed static library
// (cmake/kvikio_private.cmake). No KvikIO type appears here: only kvikio_host_reads.cpp includes
// KvikIO's headers.

namespace cucascade::io::uring {

/**
 * @brief A KvikIO context serving the host reads of the local files a @c uring_ioctx opened.
 *
 * Reads into device memory, writes and flushes stay on the context's own reactors.
 */
class kvikio_host_reads {
 public:
  /// Create the KvikIO context with @p n_reactors io_uring reactors; @p chunk_bytes is the cache
  /// chunk size the fill spans of fragmented (cache) slices are computed with, and @p config
  /// supplies `use_odirect`, `slices_per_pass`, and `low_service_interval` (note that KvikIO
  /// interprets `slices_per_pass` in physical ops rather than logical slices).
  /// @throws std::system_error when the process may not use io_uring.
  kvikio_host_reads(std::size_t n_reactors,
                    std::size_t chunk_bytes,
                    uring::config const& config = {});
  ~kvikio_host_reads();

  kvikio_host_reads(kvikio_host_reads const&)            = delete;
  kvikio_host_reads& operator=(kvikio_host_reads const&) = delete;

  /**
   * @brief @p object, also opened by KvikIO; its host reads then go through KvikIO.
   *
   * @throws descriptor_mismatch_error when the two opens do not see the same file (device, inode,
   * size, ctime).
   */
  [[nodiscard]] std::unique_ptr<local_io_object> open(std::unique_ptr<local_io_object> object);

  /// Whether @p object came from @ref open.
  [[nodiscard]] static bool serves(io_object const& object) noexcept;

  /// Read [@p offset, @p offset + @p size), clamped to the object's size, into @p destination.
  std::size_t read(io_object const& object,
                   std::size_t offset,
                   std::size_t size,
                   std::uint8_t* destination);

  /// Read host-only @p slices (contiguous and cache-chunk targets), as
  /// templated_ioctx::mixed_readv_async_io does: slices are clamped to the object's size, and every
  /// slice's completion runs before the future resolves.
  exec::semi_future<std::size_t> readv(io_object const& object,
                                       std::vector<prepared_io_slice>&& slices) noexcept;

  /// Close the KvikIO context; later reads fail with a cancellation error.
  void shutdown() noexcept;

  /// Host reads (calls of @ref read and @ref readv) KvikIO served in this process, for tests.
  [[nodiscard]] static std::uint64_t reads_served() noexcept;
  /// Of those, the @ref readv calls that filled cache chunks, for tests.
  [[nodiscard]] static std::uint64_t cache_fills_served() noexcept;

  /// Test seam: @p hook runs in @ref open after the reactor's open and before KvikIO's, with the
  /// path (null removes it).
  static void set_open_hook_for_testing(void (*hook)(std::string const& path)) noexcept;
  /// Test seam: @p hook runs after a ready-chunk batch has been flushed to slice completions
  /// (null removes it).
  static void set_chunk_ready_hook_for_testing(void (*hook)(void* arg) noexcept,
                                               void* arg = nullptr) noexcept;
  /// Test seam: log @p message as a warning through KvikIO's logger.
  static void log_for_testing(char const* message);

 private:
  struct state;
  std::shared_ptr<state> _state;
};

}  // namespace cucascade::io::uring
