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

// Unit tests for the KvikIO host-read bridge in cucascade_io_tests (links allocation_counter).

#include "io/uring/kvikio_host_reads.hpp"
#include "utils/allocation_counter.hpp"
#include "utils/test_memory_resources.hpp"

#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/cache/types.hpp>
#include <cucascade/io/uring/config.hpp>
#include <cucascade/io/uring/uring_ioctx.hpp>
#include <cucascade/io/uring/uring_reactor.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <catch2/catch_all.hpp>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace cucascade::io::cache {

struct fs_cache_test_access {
  static cache_handle request(fs_cache& cache,
                              io_object const& obj,
                              std::span<const fs_cache::byte_range> ranges)
  {
    return cache.initiate_prefetching_request(obj, ranges, std::nullopt);
  }

  static prepare_result prepare(fs_cache& cache, cache_handle& handle)
  {
    return cache.prepare(handle, false);
  }
};

}  // namespace cucascade::io::cache

namespace {

using cucascade::io::host_buffer;
using cucascade::io::prepared_io_completion;
using cucascade::io::prepared_io_slice;
using cucascade::io::range;
using cucascade::io::cache::cached_chunk;
using cucascade::io::cache::chunk_fill;
using cucascade::io::uring::kvikio_host_reads;
using cucascade::io::uring::uring_ioctx;
using cucascade::io::uring::uring_reactor;

[[nodiscard]] std::uint8_t byte_at(std::size_t off) noexcept
{
  return static_cast<std::uint8_t>((off * 2654435761ULL) >> 11);
}

[[nodiscard]] bool holds_bytes(std::uint8_t const* data, std::size_t off, std::size_t size)
{
  for (std::size_t i = 0; i < size; ++i) {
    if (data[i] != byte_at(off + i)) return false;
  }
  return true;
}

struct scratch_file {
  std::string path;
  explicit scratch_file(std::size_t bytes)
  {
    static std::atomic<int> seq{0};
    path = (std::filesystem::temp_directory_path() /
            ("cucascade_kvikio_io_" + std::to_string(::getpid()) + "_" +
             std::to_string(seq.fetch_add(1)) + ".bin"))
             .string();
    std::vector<char> data(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
      data[i] = static_cast<char>(byte_at(i));
    }
    std::ofstream out(path, std::ios::binary);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    REQUIRE(out);
  }
  ~scratch_file()
  {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};

[[nodiscard]] std::ptrdiff_t resident_pages(std::string const& path, std::size_t bytes, bool evict)
{
  int const fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return -1;
  if (evict) {
    std::ignore = ::fdatasync(fd);
    std::ignore = ::posix_fadvise(fd, 0, static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
  }
  auto const page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  void* mapped    = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  if (mapped == MAP_FAILED) return -1;
  std::vector<unsigned char> vec((bytes + page - 1) / page, 0);
  int const rc = ::mincore(mapped, bytes, vec.data());
  ::munmap(mapped, bytes);
  if (rc != 0) return -1;
  std::ptrdiff_t n = 0;
  for (unsigned char const b : vec) {
    if ((b & 1U) != 0) ++n;
  }
  return n;
}

[[nodiscard]] bool supports_odirect(std::string const& path)
{
  int const fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  if (fd < 0) return false;
  ::close(fd);
  return true;
}

struct uring_fixture {
  explicit uring_fixture(cucascade::io::uring::config cfg)
    : mr(0, upstream, 128UL << 20, 128UL << 20, 1UL << 20, 64, 0)
  {
    io_ctx =
      std::make_unique<uring_ioctx>(1, std::make_shared<uring_reactor::reactor_context>(cfg, &mr));
    REQUIRE(io_ctx->use_kvikio_host_reads(1));
    io_ctx->start();
  }
  ~uring_fixture() { io_ctx->shutdown(); }

  cucascade::memory::numa_region_pinned_host_memory_resource upstream{0};
  cucascade::memory::fixed_size_host_memory_resource mr;
  std::unique_ptr<uring_ioctx> io_ctx;
};

void claim_loading(cached_chunk& chunk, std::uint8_t* data)
{
  chunk.data = data;
  REQUIRE(chunk.state.mark_queued());
  REQUIRE(chunk.state.mark_allocated());
  chunk_fill fill{};
  REQUIRE(chunk.state.take_loading_merging(chunk_fill{.full = true}, fill));
}

}  // namespace

TEST_CASE("uring_ioctx forwards use_odirect and EOF tail capacity to KvikIO host reads",
          "[kvikio][uring]")
{
  constexpr std::size_t chunk_size = 1ULL << 20;
  constexpr std::size_t file_bytes = chunk_size + 123;
  scratch_file const file{file_bytes};
  auto const page      = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  bool const can_probe = (resident_pages(file.path, file_bytes, true) == 0);

  auto alloc_aligned = [&](std::size_t bytes) {
    void* raw = nullptr;
    REQUIRE(::posix_memalign(&raw, page, bytes) == 0);
    return std::unique_ptr<std::uint8_t, decltype(&std::free)>{static_cast<std::uint8_t*>(raw),
                                                               &std::free};
  };

  // 1. use_odirect = false (e.g. cache_mode::os): aligned read populates page cache (buffered fd).
  {
    cucascade::io::uring::config cfg;
    cfg.use_odirect          = false;
    cfg.slices_per_pass      = 2;
    cfg.low_service_interval = 3;
    uring_fixture fixture{cfg};
    auto const obj = fixture.io_ctx->open_io_object(file.path);
    auto buf       = alloc_aligned(chunk_size);
    if (can_probe) REQUIRE(resident_pages(file.path, chunk_size, true) == 0);
    REQUIRE(std::move(fixture.io_ctx->host_read_async_io(*obj, 0, chunk_size, buf.get())).get() ==
            chunk_size);
    CHECK(holds_bytes(buf.get(), 0, chunk_size));
    if (can_probe) CHECK(resident_pages(file.path, chunk_size, false) > 0);
  }

  // 2. use_odirect = true: aligned prefix + capacity-backed EOF tail stay on O_DIRECT fd.
  {
    cucascade::io::uring::config cfg;
    cfg.use_odirect = true;
    uring_fixture fixture{cfg};
    auto const obj = fixture.io_ctx->open_io_object(file.path);
    auto buf0      = alloc_aligned(chunk_size);
    auto buf1      = alloc_aligned(chunk_size);
    cached_chunk c0{0};
    cached_chunk c1{chunk_size};
    claim_loading(c0, buf0.get());
    claim_loading(c1, buf1.get());
    if (can_probe) REQUIRE(resident_pages(file.path, file_bytes, true) == 0);
    std::vector<prepared_io_slice> slices;
    slices.emplace_back(range{0, chunk_size}, host_buffer{std::vector<cached_chunk*>{&c0}});
    slices.emplace_back(range{chunk_size, 123}, host_buffer{std::vector<cached_chunk*>{&c1}});
    REQUIRE(std::move(fixture.io_ctx->mixed_readv_async_io(*obj, std::move(slices))).get() ==
            file_bytes);
    CHECK(holds_bytes(c0.data, 0, chunk_size));
    CHECK(holds_bytes(c1.data, chunk_size, 123));
    if (can_probe && supports_odirect(file.path)) {
      CHECK(resident_pages(file.path, file_bytes, false) == 0);
    }
  }
}

TEST_CASE("kvikio_host_reads::readv settles every claimed chunk once on setup allocation failure",
          "[kvikio][uring]")
{
  constexpr std::size_t chunk_size = 1ULL << 20;
  scratch_file const file{2 * chunk_size};
  cucascade::io::uring::config cfg;
  cfg.use_odirect = false;
  uring_fixture fixture{cfg};
  auto const obj = fixture.io_ctx->open_io_object(file.path);

  std::vector<std::uint8_t> buf0(chunk_size, 0xCC);
  std::vector<std::uint8_t> buf1(chunk_size, 0xCC);
  std::vector<std::uint8_t> contig(4096, 0xCC);

  auto run_batch = [&](auto&& arm_counter, bool expect_ok) -> std::size_t {
    cached_chunk c0{0};
    cached_chunk c1{chunk_size};
    claim_loading(c0, buf0.data());
    claim_loading(c1, buf1.data());
    std::array<std::atomic<int>, 3> ok{};
    std::array<std::atomic<int>, 3> fail{};
    std::vector<prepared_io_slice> slices;
    slices.emplace_back(range{0, chunk_size}, host_buffer{std::vector<cached_chunk*>{&c0}});
    slices.emplace_back(range{chunk_size, chunk_size},
                        host_buffer{std::vector<cached_chunk*>{&c1}});
    slices.emplace_back(range{0, 4096}, host_buffer{contig.data()});
    for (std::size_t i = 0; i < slices.size(); ++i) {
      slices[i].on_complete = std::make_shared<prepared_io_completion>(
        [&ok, &fail, i](std::span<cached_chunk* const>, bool success) noexcept {
          (success ? ok[i] : fail[i]).fetch_add(1, std::memory_order_relaxed);
        });
    }
    auto const before       = kvikio_host_reads::reads_served();
    std::size_t alloc_count = 0;
    cucascade::exec::semi_future<std::size_t> fut;
    {
      cucascade::test::scoped_allocation_counter counter;
      arm_counter(counter);
      fut         = fixture.io_ctx->mixed_readv_async_io(*obj, std::move(slices));
      alloc_count = counter.count();
    }
    if (expect_ok) {
      REQUIRE(std::move(fut).get() == 2 * chunk_size + 4096);
    } else {
      CHECK(kvikio_host_reads::reads_served() == before);
      CHECK_THROWS_AS(std::move(fut).get(), std::bad_alloc);
    }
    for (std::size_t i = 0; i < 3; ++i) {
      CHECK(ok[i].load() == (expect_ok ? 1 : 0));
      CHECK(fail[i].load() == (expect_ok ? 0 : 1));
    }
    return alloc_count;
  };

  auto const baseline = run_batch([](auto&) {}, true);
  REQUIRE(baseline >= 4);

  // Single-shot OOM at every allocation (1..baseline), including readv_job & get_semi_future.
  for (std::size_t n = 1; n <= baseline; ++n) {
    CAPTURE(n);
    run_batch([n](auto& c) { c.fail_at(n); }, false);
  }
  // Sustained OOM after job + future exist (alloc 4..baseline): catch reuses promise with 0 allocs.
  // Note: sustained OOM at allocs 1..3 would require legacy `exec::make_semi_future` (shared with
  // `templated_ioctx`) not to heap-allocate `ready_state`; cuCascade is migrating away from
  // `semi_future` to sender/receiver.
  for (std::size_t n = 4; n <= baseline; ++n) {
    CAPTURE(n);
    run_batch([n](auto& c) { c.fail_from(n); }, false);
  }

  std::vector<std::uint8_t> verify(4096, 0);
  REQUIRE(std::move(fixture.io_ctx->host_read_async_io(*obj, 0, 4096, verify.data())).get() ==
          4096);
  CHECK(holds_bytes(verify.data(), 0, 4096));
}

TEST_CASE("fs_cache prefetch and demand reads via KvikIO leave no loading chunks on setup OOM",
          "[kvikio][uring][cache]")
{
  constexpr std::size_t chunk_size = 1ULL << 20;
  constexpr std::size_t file_bytes = 2 * chunk_size;
  scratch_file const file{file_bytes};

  // Buffers and host memory backing the cache must outlive `shutdown_guard` on timeout/unwind.
  std::vector<std::uint8_t> dst(file_bytes, 0xEE);
  std::vector<cucascade::memory::memory_space_config> configs;
  configs.emplace_back(
    cucascade::test::malloc_host_space_config(0, 16 * chunk_size, chunk_size, 4));
  auto memory = std::make_unique<cucascade::memory::memory_reservation_manager>(std::move(configs));

  cucascade::io::uring::config cfg;
  cfg.use_odirect = false;
  uring_fixture fixture{cfg};

  cucascade::io::cache::config cache_cfg;
  cache_cfg.mode                            = cucascade::io::cache::cache_mode::cucs;
  cache_cfg.eviction                        = cucascade::io::cache::eviction_policy::lru;
  cache_cfg.min_prefetching_budget_fraction = 0.5;
  cache_cfg.eviction_threshold_fraction     = 1.0;
  cache_cfg.apply_mode();
  fixture.io_ctx->initialize_cache(*memory, cache_cfg, nullptr);
  REQUIRE(fixture.io_ctx->uses_fs_cache());

  struct CacheShutdownGuard {
    uring_ioctx* ctx;
    ~CacheShutdownGuard()
    {
      ctx->shutdown();
      ctx->shutdown_cache();
    }
  } shutdown_guard{fixture.io_ctx.get()};

  // Shared outcome state keeps the prefetch callback target valid even if a test wait times out
  // and unwinds before `shutdown_guard` finishes draining workers.
  struct PrefetchOutcome {
    std::atomic<int> done{0};
    std::atomic<bool> ok{false};
  };

  auto& cache    = *fixture.io_ctx->cache();
  auto const obj = fixture.io_ctx->open_io_object(file.path);
  REQUIRE(kvikio_host_reads::serves(*obj));

  std::array<cucascade::io::byte_range, 1> const full_range{
    cucascade::io::byte_range{0, static_cast<std::int64_t>(file_bytes)}};

  // 1. Prefetch: single-shot OOM at every setup/readv allocation and sustained OOM on tail allocs.
  {
    auto run_prefetch_fail = [&](auto&& arm_counter) -> std::size_t {
      auto handle = cucascade::io::cache::fs_cache_test_access::request(cache, *obj, full_range);
      REQUIRE(static_cast<bool>(handle));
      REQUIRE(cucascade::io::cache::fs_cache_test_access::prepare(cache, handle) ==
              cucascade::io::cache::prepare_result::prepared);
      auto const chunks = handle.chunks();
      REQUIRE(chunks != nullptr);
      REQUIRE(chunks->size() == 2);

      auto outcome      = std::make_shared<PrefetchOutcome>();
      auto const before = kvikio_host_reads::reads_served();
      cucascade::exec::invocable<void(cucascade::io::cache::prefetch_result) noexcept> on_done{
        [outcome](cucascade::io::cache::prefetch_result res) noexcept {
          outcome->ok.store(res.ok, std::memory_order_relaxed);
          outcome->done.fetch_add(1, std::memory_order_acq_rel);
        }};
      std::size_t allocs = 0;
      {
        cucascade::test::scoped_allocation_counter counter;
        arm_counter(counter);
        std::ignore = cache.prefetch(handle, std::move(on_done));
        allocs      = counter.count();
      }
      auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
      while (outcome->done.load(std::memory_order_acquire) == 0 &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
      }
      REQUIRE(outcome->done.load(std::memory_order_acquire) == 1);
      CHECK_FALSE(outcome->ok.load(std::memory_order_relaxed));
      CHECK(kvikio_host_reads::reads_served() == before);
      CHECK_FALSE(handle.is_prefetch_in_flight());
      for (auto* chunk : *chunks) {
        CHECK(chunk->state.get_state() == cucascade::io::cache::chunk_state::allocated);
      }
      return allocs;
    };

    // Sweep every allocation up to the first point where prefetch succeeds cleanly.
    std::size_t total_allocs = 0;
    for (std::size_t n = 1; n <= 64; ++n) {
      auto handle = cucascade::io::cache::fs_cache_test_access::request(cache, *obj, full_range);
      REQUIRE(static_cast<bool>(handle));
      REQUIRE(cucascade::io::cache::fs_cache_test_access::prepare(cache, handle) ==
              cucascade::io::cache::prepare_result::prepared);
      auto const chunks = handle.chunks();
      REQUIRE(chunks != nullptr);
      auto outcome      = std::make_shared<PrefetchOutcome>();
      auto const before = kvikio_host_reads::reads_served();
      cucascade::exec::invocable<void(cucascade::io::cache::prefetch_result) noexcept> on_done{
        [outcome](cucascade::io::cache::prefetch_result res) noexcept {
          outcome->ok.store(res.ok, std::memory_order_relaxed);
          outcome->done.fetch_add(1, std::memory_order_acq_rel);
        }};
      std::size_t made = 0;
      {
        cucascade::test::scoped_allocation_counter counter;
        counter.fail_at(n);
        std::ignore = cache.prefetch(handle, std::move(on_done));
        made        = counter.count();
      }
      auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
      while (outcome->done.load(std::memory_order_acquire) == 0 &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
      }
      REQUIRE(outcome->done.load(std::memory_order_acquire) == 1);
      if (made < n) {
        REQUIRE(outcome->ok.load(std::memory_order_relaxed));
        total_allocs = made;
        for (auto* chunk : *chunks) {
          CHECK(chunk->state.get_state() == cucascade::io::cache::chunk_state::cached);
        }
        break;
      }
      CAPTURE(n, made);
      CHECK_FALSE(outcome->ok.load(std::memory_order_relaxed));
      CHECK(kvikio_host_reads::reads_served() == before);
      CHECK_FALSE(handle.is_prefetch_in_flight());
      for (auto* chunk : *chunks) {
        CHECK(chunk->state.get_state() == cucascade::io::cache::chunk_state::allocated);
      }
    }
    REQUIRE(total_allocs >= 4);

    // Reclaim so chunks return to allocated, then verify sustained OOM on readv's post-future
    // allocations (`total_allocs`, `total_allocs - 1`) preserves bad_alloc with no stuck loading.
    REQUIRE(cache.reclaim(cucascade::io::cache::reclaim_mode::forced, file_bytes) == file_bytes);
    for (std::size_t n = total_allocs - 1; n <= total_allocs; ++n) {
      CAPTURE(n, total_allocs);
      (void)run_prefetch_fail([n](auto& c) { c.fail_from(n); });
    }
  }

  // 2. Demand host read: single-shot OOM at every allocation and sustained OOM on readv tail.
  {
    REQUIRE(cache.reclaim(cucascade::io::cache::reclaim_mode::forced, file_bytes) == file_bytes);
    auto handle = cucascade::io::cache::fs_cache_test_access::request(cache, *obj, full_range);
    REQUIRE(static_cast<bool>(handle));
    REQUIRE(cucascade::io::cache::fs_cache_test_access::prepare(cache, handle) ==
            cucascade::io::cache::prepare_result::prepared);
    auto const chunks = handle.chunks();
    REQUIRE(chunks != nullptr);
    REQUIRE(chunks->size() == 2);

    std::fill(dst.begin(), dst.end(), 0xEE);
    std::array<cucascade::io::slice, 1> const reqs{cucascade::io::slice{0, file_bytes, dst.data()}};

    std::size_t total_allocs = 0;
    for (std::size_t n = 1; n <= 64; ++n) {
      auto const before = kvikio_host_reads::reads_served();
      cucascade::exec::semi_future<std::size_t> fut;
      std::size_t made = 0;
      {
        cucascade::test::scoped_allocation_counter counter;
        counter.fail_at(n);
        fut  = cache.host_read_ranges_async(*obj, reqs, &handle);
        made = counter.count();
      }
      if (made < n) {
        REQUIRE(std::move(fut).get(std::chrono::seconds{5}) == file_bytes);
        CHECK(holds_bytes(dst.data(), 0, file_bytes));
        total_allocs = made;
        break;
      }
      CAPTURE(n, made);
      CHECK(kvikio_host_reads::reads_served() == before);
      CHECK_THROWS_AS(std::move(fut).get(std::chrono::seconds{5}), std::bad_alloc);
      for (auto* chunk : *chunks) {
        CHECK(chunk->state.get_state() == cucascade::io::cache::chunk_state::allocated);
      }
    }
    REQUIRE(total_allocs >= 4);

    // Reclaim & re-prepare so the sustained tail OOM reaches readv post-future allocations.
    REQUIRE(cache.reclaim(cucascade::io::cache::reclaim_mode::forced, file_bytes) == file_bytes);
    auto handle2 = cucascade::io::cache::fs_cache_test_access::request(cache, *obj, full_range);
    REQUIRE(cucascade::io::cache::fs_cache_test_access::prepare(cache, handle2) ==
            cucascade::io::cache::prepare_result::prepared);
    auto const chunks2 = handle2.chunks();
    REQUIRE(chunks2 != nullptr);
    for (std::size_t n = total_allocs - 1; n <= total_allocs; ++n) {
      CAPTURE(n, total_allocs);
      auto const before = kvikio_host_reads::reads_served();
      cucascade::exec::semi_future<std::size_t> fut;
      {
        cucascade::test::scoped_allocation_counter counter;
        counter.fail_from(n);
        fut = cache.host_read_ranges_async(*obj, reqs, &handle2);
      }
      CHECK(kvikio_host_reads::reads_served() == before);
      CHECK_THROWS_AS(std::move(fut).get(std::chrono::seconds{5}), std::bad_alloc);
      for (auto* chunk : *chunks2) {
        CHECK(chunk->state.get_state() == cucascade::io::cache::chunk_state::allocated);
      }
    }

    // Subsequent clean demand read succeeds after all OOM injections (caches both chunks).
    std::fill(dst.begin(), dst.end(), 0);
    auto fut = cache.host_read_ranges_async(*obj, reqs, &handle2);
    REQUIRE(std::move(fut).get(std::chrono::seconds{5}) == file_bytes);
    CHECK(holds_bytes(dst.data(), 0, file_bytes));

    // 3. Multi-slice cache hits grow `hits` geometrically (linear allocations, not per-slice
    // O(N^2))
    //    and OOM during mixed hit + claim never leaks a read pin or `loading` state.
    auto measure_hits = [&](std::size_t num_slices) {
      constexpr std::size_t slice_bytes = 1024;
      std::vector<cucascade::io::slice> slices;
      slices.reserve(num_slices);
      for (std::size_t i = 0; i < num_slices; ++i) {
        slices.emplace_back(i * slice_bytes, slice_bytes, dst.data() + i * slice_bytes);
      }
      std::size_t allocs = 0;
      cucascade::exec::semi_future<std::size_t> hit_fut;
      {
        cucascade::test::scoped_allocation_counter counter;
        hit_fut = cache.host_read_ranges_async(*obj, slices);
        allocs  = counter.count();
      }
      REQUIRE(std::move(hit_fut).get(std::chrono::seconds{5}) == num_slices * slice_bytes);
      CHECK(holds_bytes(dst.data(), 0, num_slices * slice_bytes));
      return allocs;
    };
    auto const allocs_256  = measure_hits(256);
    auto const allocs_1024 = measure_hits(1024);
    // `fetch_chunks` allocates 1 small vector per slice; geometric `hits` reserve adds only
    // log2(1024 / 256) = 2 allocations instead of one reallocation per slice.
    CHECK(allocs_1024 - allocs_256 <= (1024 - 256) + 16);

    // Mixed: chunk 0 cached (pinned on hit), chunk 1 allocated (claimed for loading). Every
    // single-shot OOM across setup must leave 0 pins on chunk 0 and chunk 1 in `allocated`.
    REQUIRE(cache.reclaim(cucascade::io::cache::reclaim_mode::forced, file_bytes) == file_bytes);
    auto handle3 = cucascade::io::cache::fs_cache_test_access::request(cache, *obj, full_range);
    REQUIRE(cucascade::io::cache::fs_cache_test_access::prepare(cache, handle3) ==
            cucascade::io::cache::prepare_result::prepared);
    auto const chunks3 = handle3.chunks();
    REQUIRE(chunks3 != nullptr);
    REQUIRE(chunks3->size() == 2);
    // Populate only chunk 0 so chunk 0 is `cached` and chunk 1 stays `allocated`.
    std::array<cucascade::io::slice, 1> const c0_req{
      cucascade::io::slice{0, chunk_size, dst.data()}};
    REQUIRE(std::move(cache.host_read_ranges_async(*obj, c0_req, &handle3))
              .get(std::chrono::seconds{5}) == chunk_size);
    REQUIRE((*chunks3)[0]->state.get_state() == cucascade::io::cache::chunk_state::cached);
    REQUIRE((*chunks3)[1]->state.get_state() == cucascade::io::cache::chunk_state::allocated);

    std::array<cucascade::io::slice, 3> const mixed_reqs{
      cucascade::io::slice{0, 1024, dst.data()},
      cucascade::io::slice{1024, 1024, dst.data() + 1024},
      cucascade::io::slice{chunk_size, chunk_size, dst.data() + chunk_size},
    };
    for (std::size_t n = 1; n <= 64; ++n) {
      cucascade::exec::semi_future<std::size_t> mixed_fut;
      std::size_t made = 0;
      {
        cucascade::test::scoped_allocation_counter counter;
        counter.fail_at(n);
        mixed_fut = cache.host_read_ranges_async(*obj, mixed_reqs, &handle3);
        made      = counter.count();
      }
      if (made < n) {
        REQUIRE(std::move(mixed_fut).get(std::chrono::seconds{5}) == 2048 + chunk_size);
        break;
      }
      CAPTURE(n, made);
      CHECK_THROWS_AS(std::move(mixed_fut).get(std::chrono::seconds{5}), std::bad_alloc);
      CHECK((*chunks3)[0]->state.get_pin_count() == 0);
      CHECK((*chunks3)[1]->state.get_state() == cucascade::io::cache::chunk_state::allocated);
    }
  }
}
