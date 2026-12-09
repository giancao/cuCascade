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

// Host reads of local files through KvikIO (src/io/uring/kvikio_host_reads.cpp): the uring
// context that make_uring_ioctx_factory builds, used the way a scan uses it.

#include "cache_test_fixture.hpp"
#include "io/uring/kvikio_host_reads.hpp"

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/config.hpp>
#include <cucascade/io/datasource_factory.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

using cucascade::io::datasource;
using cucascade::io::uring::kvikio_host_reads;
using cucascade::test::advise;
using cucascade::test::identity_cache_config;
using cucascade::test::identity_memory;

namespace {

[[nodiscard]] std::uint8_t byte_at(std::size_t offset) noexcept
{
  return static_cast<std::uint8_t>((offset * 2654435761ULL) >> 11);
}

/// A temporary file of @p bytes known bytes, removed on scope exit.
class scratch_file {
 public:
  explicit scratch_file(std::size_t bytes)
    : _path((std::filesystem::temp_directory_path() /
             ("cucascade_kvikio_" + std::to_string(::getpid()) + "_" +
              std::to_string(next_id().fetch_add(1)) + ".bin"))
              .string())
  {
    std::vector<char> data(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
      data[i] = static_cast<char>(byte_at(i));
    }
    std::ofstream out(_path, std::ios::binary);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    out.close();
    REQUIRE(out);
  }
  ~scratch_file()
  {
    std::error_code ec;
    std::filesystem::remove(_path, ec);
    std::filesystem::remove(_path + ".old", ec);
  }
  scratch_file(scratch_file const&)            = delete;
  scratch_file& operator=(scratch_file const&) = delete;

  [[nodiscard]] std::string const& path() const noexcept { return _path; }

 private:
  static std::atomic<int>& next_id()
  {
    static std::atomic<int> id{0};
    return id;
  }
  std::string _path;
};

[[nodiscard]] bool holds_file_bytes(std::uint8_t const* data, std::size_t offset, std::size_t size)
{
  for (std::size_t i = 0; i < size; ++i) {
    if (data[i] != byte_at(offset + i)) return false;
  }
  return true;
}

/// The local-disk context a scan gets: make_uring_ioctx_factory with one reactor.
struct factory_context {
  explicit factory_context(bool with_cache) : memory(identity_memory())
  {
    cucascade::io::io_config config;
    config.uring_n_reactors = 1;
    context                 = cucascade::io::make_uring_ioctx_factory(*memory)(config);
    REQUIRE(context != nullptr);
    context->start();
    if (with_cache) {
      context->initialize_cache(*memory, identity_cache_config(), nullptr);
      REQUIRE(context->uses_fs_cache());
    }
  }
  ~factory_context()
  {
    context->shutdown();
    context->shutdown_cache();
  }
  factory_context(factory_context const&)            = delete;
  factory_context& operator=(factory_context const&) = delete;

  std::unique_ptr<cucascade::memory::memory_reservation_manager> memory;
  std::shared_ptr<cucascade::io::ioctx> context;
};

}  // namespace

TEST_CASE("KvikIO serves the host reads of the factory's local context, not its device reads",
          "[kvikio][uring]")
{
  constexpr std::size_t bytes = (3UL << 20) + 123;
  scratch_file const file{bytes};
  factory_context fixture{false};
  auto& context     = *fixture.context;
  auto const object = context.open_io_object(file.path());
  REQUIRE(kvikio_host_reads::serves(*object));
  auto const before = kvikio_host_reads::reads_served();

  std::vector<std::uint8_t> host(bytes);
  // The synchronous read; a range past the end is clamped, as before.
  CHECK(context.host_read(*object, 5, bytes - 5, host.data()) == bytes - 5);
  CHECK(holds_file_bytes(host.data(), 5, bytes - 5));
  CHECK(context.host_read(*object, bytes - 10, 100, host.data()) == 10);
  CHECK(holds_file_bytes(host.data(), bytes - 10, 10));
  // The asynchronous single and vector reads.
  CHECK(std::move(context.host_read_async_io(*object, 4096, 65536, host.data())).get() == 65536);
  CHECK(holds_file_bytes(host.data(), 4096, 65536));
  std::vector<cucascade::io::slice> slices;
  slices.emplace_back(0, 7, host.data());
  slices.emplace_back(1UL << 20, 1UL << 20, host.data() + 4096);
  slices.emplace_back(bytes - 3, 3, host.data() + (2UL << 20));
  CHECK(std::move(context.host_readv_async_io(*object, slices)).get() == 7 + (1UL << 20) + 3);
  CHECK(holds_file_bytes(host.data(), 0, 7));
  CHECK(holds_file_bytes(host.data() + 4096, 1UL << 20, 1UL << 20));
  CHECK(holds_file_bytes(host.data() + (2UL << 20), bytes - 3, 3));
  CHECK(kvikio_host_reads::reads_served() - before == 4);

  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::ignore = cudaGetLastError();
    return;
  }
  // A device read stays on the context's own reactors.
  void* device = nullptr;
  REQUIRE(cudaMalloc(&device, 65536) == cudaSuccess);
  auto const stream = ::cuda::stream_ref{cudaStream_t{nullptr}};
  CHECK(std::move(context.device_read_async_io(
                    *object, 8192, 65536, static_cast<std::uint8_t*>(device), stream))
          .get() == 65536);
  std::vector<std::uint8_t> back(65536);
  REQUIRE(cudaMemcpy(back.data(), device, back.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(holds_file_bytes(back.data(), 8192, 65536));
  REQUIRE(cudaFree(device) == cudaSuccess);
  CHECK(kvikio_host_reads::reads_served() - before == 4);
}

TEST_CASE("a cache miss read through KvikIO fills and publishes the chunks a later read reuses",
          "[kvikio][uring][cache]")
{
  factory_context fixture{true};
  auto& cache      = *fixture.context->cache();
  auto const bytes = 2 * cache.chunk_size() + 4096 + 17;
  scratch_file const file{bytes};
  auto const fills = kvikio_host_reads::cache_fills_served();

  datasource first{fixture.context, fixture.context->open_io_object(file.path())};
  advise(first, bytes);
  std::vector<std::uint8_t> data(bytes);
  REQUIRE(first.host_read(0, bytes, data.data()) == bytes);
  CHECK(holds_file_bytes(data.data(), 0, bytes));
  // The chunks were filled by KvikIO.
  CHECK(kvikio_host_reads::cache_fills_served() > fills);
  CHECK(cache.claimed_bytes() > 0);

  // A second open of the unchanged file reads the published chunks: no I/O.
  auto const served = kvikio_host_reads::reads_served();
  datasource second{fixture.context, fixture.context->open_io_object(file.path())};
  std::vector<std::uint8_t> again(bytes);
  REQUIRE(second.host_read(0, bytes, again.data()) == bytes);
  CHECK(again == data);
  CHECK(kvikio_host_reads::reads_served() == served);
}

TEST_CASE("a file truncated after open fails its cache fill and publishes no chunk",
          "[kvikio][uring][cache]")
{
  auto fixture     = std::make_unique<factory_context>(true);
  auto const chunk = fixture->context->cache()->chunk_size();
  auto const bytes = 2 * chunk;
  scratch_file const file{bytes};
  auto const object = fixture->context->open_io_object(file.path());
  auto reader       = std::make_unique<datasource>(fixture->context, object);
  std::filesystem::resize_file(file.path(), chunk / 2);

  std::vector<std::uint8_t> data(bytes, 0xEE);
  {
    std::vector<cudf::io::text::byte_range_info> ranges;
    ranges.emplace_back(0, static_cast<std::int64_t>(bytes));
    reader->fadvise(ranges, 0);
    std::ignore = reader->prepare_prefetch(false);
  }
  CHECK_THROWS(reader->host_read(0, bytes, data.data()));
  // Had a chunk been published after the failed fill, this read would return its bytes instead of
  // failing again.
  CHECK_THROWS(reader->host_read(chunk, chunk, data.data()));
  // A cached read fills whole chunks, which now run past the end; a read of the backend of what
  // the file still holds reads in full.
  REQUIRE(
    std::move(fixture->context->host_read_async_io(*object, 0, chunk / 2, data.data())).get() ==
    chunk / 2);
  CHECK(holds_file_bytes(data.data(), 0, chunk / 2));
  // Drained: the datasource, the cache and the context go without touching freed buffers.
  reader.reset();
  fixture.reset();
}

TEST_CASE("an open whose reactor and KvikIO descriptors name different files is refused",
          "[kvikio][uring]")
{
  scratch_file const file{8192};
  factory_context fixture{false};
  // Between the two opens the path is renamed and another file takes its place.
  kvikio_host_reads::set_open_hook_for_testing([](std::string const& path) {
    std::filesystem::rename(path, path + ".old");
    std::ofstream other(path, std::ios::binary);
    other << std::string(8192, 'z');
  });
  CHECK_THROWS_AS(fixture.context->open_io_object(file.path()),
                  cucascade::io::descriptor_mismatch_error);
  kvikio_host_reads::set_open_hook_for_testing(nullptr);
  // An unchanged path opens fine.
  CHECK(kvikio_host_reads::serves(*fixture.context->open_io_object(file.path())));
}

TEST_CASE("KvikIO's log reaches cuCascade's sink once however many contexts exist", "[kvikio][log]")
{
  if (std::getenv("KVIKIO_LOG_LEVEL") != nullptr) {
    SKIP("KVIKIO_LOG_LEVEL decides KvikIO's level");
  }
  std::mutex mutex;
  std::vector<std::string> records;
  auto const previous_level = cucascade::log::get_min_level();
  auto previous =
    cucascade::log::set_sink(cucascade::log::make_sink([&](cucascade::log::record const& record) {
                               std::lock_guard lock(mutex);
                               records.emplace_back(record.message);
                             }),
                             cucascade::log::level::warn);
  {
    factory_context first{false};
    factory_context second{false};
    factory_context third{false};
    kvikio_host_reads::log_for_testing("kvikio-forwarding-probe");
  }
  cucascade::log::set_sink(std::move(previous), previous_level);
  std::size_t seen = 0;
  for (auto const& message : records) {
    if (message.find("kvikio-forwarding-probe") != std::string::npos) ++seen;
  }
  CHECK(seen == 1);
}
