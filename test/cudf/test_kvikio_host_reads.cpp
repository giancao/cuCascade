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
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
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
  explicit scratch_file(std::size_t bytes, std::optional<char> constant_fill = std::nullopt)
    : _path((std::filesystem::temp_directory_path() /
             ("cucascade_kvikio_" + std::to_string(::getpid()) + "_" +
              std::to_string(next_id().fetch_add(1)) + ".bin"))
              .string())
  {
    std::vector<char> data(bytes, constant_fill.value_or(0));
    if (!constant_fill.has_value()) {
      for (std::size_t i = 0; i < bytes; ++i) {
        data[i] = static_cast<char>(byte_at(i));
      }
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

TEST_CASE("cache_mode::os propagates buffered reads through datasource_factory to KvikIO",
          "[kvikio][uring][cache]")
{
  constexpr std::size_t bytes = 1ULL << 20;
  scratch_file const file{bytes};
  auto const page_size = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));

  auto memory = identity_memory();
  cucascade::io::io_config config;
  config.uring_n_reactors = 1;
  config.cache.mode       = cucascade::io::cache::cache_mode::os;
  config.apply_cache_mode();
  REQUIRE_FALSE(config.uring.use_odirect);

  auto context = cucascade::io::make_uring_ioctx_factory(*memory)(config);
  REQUIRE(context != nullptr);
  context->start();
  auto const obj = context->open_io_object(file.path());
  REQUIRE(kvikio_host_reads::serves(*obj));

  auto count_resident = [&](bool evict) -> std::ptrdiff_t {
    int const fd = ::open(file.path().c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    if (evict) {
      std::ignore = ::fdatasync(fd);
      std::ignore = ::posix_fadvise(fd, 0, static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
    }
    void* mapped = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) return -1;
    std::vector<unsigned char> vec((bytes + page_size - 1) / page_size, 0);
    int const rc = ::mincore(mapped, bytes, vec.data());
    ::munmap(mapped, bytes);
    if (rc != 0) return -1;
    std::ptrdiff_t n = 0;
    for (unsigned char const b : vec) {
      if ((b & 1U) != 0) ++n;
    }
    return n;
  };

  bool const can_probe = (count_resident(true) == 0);
  void* raw            = nullptr;
  REQUIRE(::posix_memalign(&raw, page_size, bytes) == 0);
  std::unique_ptr<void, decltype(&std::free)> buf{raw, &std::free};

  auto const before = kvikio_host_reads::reads_served();
  REQUIRE(
    std::move(context->host_read_async_io(*obj, 0, bytes, static_cast<std::uint8_t*>(buf.get())))
      .get() == bytes);
  CHECK(kvikio_host_reads::reads_served() == before + 1);
  CHECK(holds_file_bytes(static_cast<std::uint8_t const*>(buf.get()), 0, bytes));
  if (can_probe) { CHECK(count_resident(false) > 0); }

  context->shutdown();
}

TEST_CASE("A2 forced reclaim and reuse of a ready host chunk stays safe while sibling chunk runs",
          "[kvikio][uring][cache][eviction]")
{
  // Exercise both fs_cache::prefetch (normal & truncated-tail error) and host_read_ranges_async
  // (demand read with memcpy) while chunk 0 is forcibly reclaimed and its pool block is reused by
  // another file's cache fill before chunk 1 completes.
  for (int scenario = 0; scenario < 3; ++scenario) {
    CAPTURE(scenario);
    auto memory = identity_memory();

    // State touched by reactor worker callbacks must outlive `context->shutdown()` on every exit
    // path (including assertion unwinds).
    struct PauseState {
      std::atomic<int> hits{0};
      std::mutex mutex;
      std::condition_variable cv;
      bool chunk0_ready{false};
      bool released{false};

      void on_chunk_ready() noexcept
      {
        auto const hit = hits.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (hit == 1) {
          std::unique_lock lock(mutex);
          chunk0_ready = true;
          cv.notify_all();
          cv.wait_for(lock, std::chrono::seconds{15}, [&] { return released; });
          return;
        }
        std::lock_guard lock(mutex);
        cv.notify_all();
      }

      [[nodiscard]] bool wait_chunk0_ready(std::chrono::seconds timeout = std::chrono::seconds{5})
      {
        std::unique_lock lock(mutex);
        return cv.wait_for(lock, timeout, [&] { return chunk0_ready; });
      }

      [[nodiscard]] bool wait_hits(int target,
                                   std::chrono::seconds timeout = std::chrono::seconds{5})
      {
        std::unique_lock lock(mutex);
        return cv.wait_for(
          lock, timeout, [&] { return hits.load(std::memory_order_acquire) >= target; });
      }

      void release() noexcept
      {
        {
          std::lock_guard lock(mutex);
          released = true;
        }
        cv.notify_all();
      }
    } pause;

    std::atomic<int> prefetch_done{0};
    bool prefetch_ok = false;
    std::future<std::size_t> demand_fut;
    std::vector<std::uint8_t> demand_dst;

    cucascade::io::io_config config;
    config.uring_n_reactors      = 1;
    config.uring.slices_per_pass = 1;  // submit chunk 0 before chunk 1 on the single reactor
    config.apply_cache_mode();
    auto context = cucascade::io::make_uring_ioctx_factory(*memory)(config);
    REQUIRE(context != nullptr);
    context->start();
    auto cache_config                  = identity_cache_config();
    cache_config.max_merged_fill_bytes = 0;  // keep chunk 0 and chunk 1 in separate slices
    context->initialize_cache(*memory, cache_config, nullptr);
    REQUIRE(context->uses_fs_cache());

    // Release any paused worker and drain/join all reactor threads before clearing the global
    // chunk-ready hook (and its arg) or destroying `pause`, `prefetch_done`, or `demand_dst`.
    struct CleanupGuard {
      std::shared_ptr<cucascade::io::ioctx> ctx;
      PauseState* pause_state;
      ~CleanupGuard()
      {
        pause_state->release();
        if (ctx != nullptr) {
          ctx->shutdown();
          if (ctx->cache() != nullptr) {
            ctx->cache()->set_before_reclaim_claim_for_testing(nullptr);
          }
          ctx->shutdown_cache();
        }
        kvikio_host_reads::set_chunk_ready_hook_for_testing(nullptr);
      }
    } cleanup{context, &pause};

    auto& cache           = *context->cache();
    auto const chunk_size = cache.chunk_size();

    scratch_file const file_a{2 * chunk_size};
    scratch_file const file_b{chunk_size, static_cast<char>(0x5A)};
    auto const obj_a = context->open_io_object(file_a.path());
    auto const obj_b = context->open_io_object(file_b.path());
    REQUIRE(kvikio_host_reads::serves(*obj_a));
    REQUIRE(kvikio_host_reads::serves(*obj_b));

    if (scenario == 1) {
      // Truncate chunk 1 so the second chunk fails with EIO after chunk 0 was reclaimed and reused.
      std::filesystem::resize_file(file_a.path(), chunk_size);
    }

    kvikio_host_reads::set_chunk_ready_hook_for_testing(
      [](void* arg) noexcept { static_cast<PauseState*>(arg)->on_chunk_ready(); }, &pause);

    // Prepare file A's 2 chunks in fs_cache through datasource.
    datasource ds_a{context, obj_a};
    advise(ds_a, 2 * chunk_size);
    REQUIRE(cache.claimed_bytes() == 2 * chunk_size);

    if (scenario == 0 || scenario == 1) {
      REQUIRE(ds_a.prefetch_async([&](cucascade::io::cache::prefetch_result res) noexcept {
        prefetch_ok = res.ok;
        prefetch_done.store(1, std::memory_order_release);
      }) == cucascade::io::prefetch_refusal::issued);
    } else {
      demand_dst.assign(2 * chunk_size, 0xEE);
      std::array<cucascade::io::slice, 1> const reqs{
        cucascade::io::slice{0, 2 * chunk_size, demand_dst.data()}};
      demand_fut = ds_a.host_read_ranges_async(reqs);
    }

    // Wait until chunk 0 has been published as `cached` while chunk 1 is still `loading`.
    REQUIRE(pause.wait_chunk0_ready(std::chrono::seconds{5}));

    // Capture chunk 0's buffer pointer right as forced reclaim claims it, so we can verify
    // chunk 1 never touches the reclaimed & reused memory block while completing.
    std::uint8_t* reclaimed_ptr = nullptr;
    cache.set_before_reclaim_claim_for_testing([&](cucascade::io::cache::cached_chunk const& c) {
      if (c.offset == 0 && c.data != nullptr) { reclaimed_ptr = c.data; }
    });

    // Force-reclaim chunk 0 while chunk 1 is still in flight; only chunk 0 may be reclaimed.
    auto const reclaimed = cache.reclaim(cucascade::io::cache::reclaim_mode::forced, chunk_size);
    cache.set_before_reclaim_claim_for_testing(nullptr);
    CHECK(reclaimed == chunk_size);
    CHECK(cache.claimed_bytes() == chunk_size);
    REQUIRE(reclaimed_ptr != nullptr);

    // Allocate a new chunk for file B from the pool, confirm B actually reused the reclaimed
    // address, and overwrite it with sentinel 0xA5 while file A's chunk 1 is still in flight.
    datasource ds_b{context, obj_b};
    advise(ds_b, chunk_size);
    REQUIRE(cache.claimed_bytes() == 2 * chunk_size);
    auto const b_chunks =
      cucascade::io::cache::fs_cache_test_access::materialised_chunks(cache, *obj_b, 0, chunk_size);
    REQUIRE(b_chunks.size() == 1);
    REQUIRE(b_chunks[0]->data == reclaimed_ptr);
    std::memset(reclaimed_ptr, 0xA5, chunk_size);

    // Release file A's worker so chunk 1 finishes (success or EIO) while chunk 0's former block is
    // held by file B.
    pause.release();

    if (scenario == 0 || scenario == 1) {
      auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
      while (prefetch_done.load(std::memory_order_acquire) == 0 &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
      }
      REQUIRE(prefetch_done.load(std::memory_order_acquire) == 1);
      if (scenario == 0) {
        CHECK(prefetch_ok);
      } else {
        CHECK_FALSE(prefetch_ok);
      }
    } else {
      // `datasource::host_read_ranges_async` returns a `std::launch::deferred` joining future
      // (`wait_for` returns `deferred`), so bound completion via chunk 1's ready callback first.
      REQUIRE(pause.wait_hits(2, std::chrono::seconds{5}));
      REQUIRE(demand_fut.get() == 2 * chunk_size);
      CHECK(holds_file_bytes(demand_dst.data(), 0, 2 * chunk_size));
    }

    kvikio_host_reads::set_chunk_ready_hook_for_testing(nullptr);

    // Neither KvikIO nor cuCascade may have touched the reclaimed & reused buffer.
    CHECK(std::all_of(
      reclaimed_ptr, reclaimed_ptr + chunk_size, [](std::uint8_t b) { return b == 0xA5; }));

    // Fill and verify file B via cache (if file A had touched or rolled back the reused block,
    // file B's data or cache state would be corrupted).
    std::vector<std::uint8_t> out_b(chunk_size, 0);
    REQUIRE(ds_b.host_read(0, chunk_size, out_b.data()) == chunk_size);
    CHECK(std::all_of(out_b.begin(), out_b.end(), [](std::uint8_t b) { return b == 0x5A; }));

    // Re-read file B from cache: must hit cache with 0 extra KvikIO reads.
    auto const reads_before_hit = kvikio_host_reads::reads_served();
    std::fill(out_b.begin(), out_b.end(), 0);
    datasource ds_b2{context, obj_b};
    REQUIRE(ds_b2.host_read(0, chunk_size, out_b.data()) == chunk_size);
    CHECK(kvikio_host_reads::reads_served() == reads_before_hit);
    CHECK(std::all_of(out_b.begin(), out_b.end(), [](std::uint8_t b) { return b == 0x5A; }));
  }
}
