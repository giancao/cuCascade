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

// A write through an ioctx drops what its prefetching cache and metadata store
// hold for the written path.  Generations are only ever built through the cudf
// datasource's fadvise, so this lives with the cudf cache tests.

#include "cache_test_fixture.hpp"
#include "utils/sender_test_helpers.hpp"

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/config.hpp>
#include <cucascade/io/datasource_factory.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/uring/uring_ioctx.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <catch2/catch_all.hpp>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;
using cucascade::io::datasource;
using cucascade::test::advise;
using cucascade::test::identity_cache_config;
using cucascade::test::identity_memory;
using cucascade::test::wait_for_cache;

[[nodiscard]] std::vector<std::uint8_t> pattern(std::size_t bytes, std::uint8_t seed)
{
  std::vector<std::uint8_t> out(bytes);
  for (std::size_t i = 0; i < bytes; ++i) {
    out[i] = static_cast<std::uint8_t>(i * 31U + seed);
  }
  return out;
}

[[nodiscard]] std::vector<std::uint8_t> read_all(datasource& ds)
{
  std::vector<std::uint8_t> bytes(ds.size());
  REQUIRE(ds.host_read(0, bytes.size(), bytes.data()) == bytes.size());
  return bytes;
}

/** A uring ioctx with an armed fs_cache, and a scratch file of known bytes. */
struct write_cache_fixture {
  // Room for the factory's read and write reactors and a test's own reactor (64 MiB
  // of staging each) next to the cache.
  write_cache_fixture() : memory(identity_memory(1.0, 512ULL << 20))
  {
    cucascade::io::io_config config;
    config.uring_n_reactors = 1;
    context                 = cucascade::io::make_uring_ioctx_factory(*memory)(config);
    REQUIRE(context != nullptr);
    context->start();
    context->initialize_cache(*memory, identity_cache_config(), nullptr);
    REQUIRE(context->uses_fs_cache());
    bytes = 2 * context->cache()->chunk_size();
    path  = (std::filesystem::temp_directory_path() /
            ("cucascade_write_cache_" + std::to_string(::getpid()) + "_" +
             std::to_string(next_id.fetch_add(1)) + ".bin"))
             .string();
    auto const old_bytes = pattern(bytes, 1);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<char const*>(old_bytes.data()),
              static_cast<std::streamsize>(old_bytes.size()));
  }

  ~write_cache_fixture()
  {
    context->shutdown();
    context->shutdown_cache();
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }

  write_cache_fixture(write_cache_fixture const&)            = delete;
  write_cache_fixture& operator=(write_cache_fixture const&) = delete;

  /// A datasource over a fresh read-only object, its whole range prefetched
  /// and read through the cache.
  std::unique_ptr<datasource> cached_reader()
  {
    auto reader = std::make_unique<datasource>(context, context->open_io_object(path));
    advise(*reader, bytes);
    std::ignore = read_all(*reader);
    return reader;
  }

  static inline std::atomic<int> next_id{0};
  std::unique_ptr<cucascade::memory::memory_reservation_manager> memory;
  std::shared_ptr<cucascade::io::ioctx> context;
  std::size_t bytes{0};
  std::string path;
};

/// A uring ioctx whose write opens fail after the backend opened (and so
/// truncated) the file, as a failed object allocation would.
class failing_write_open_ioctx : public cucascade::io::uring::uring_ioctx {
 public:
  using uring_ioctx::uring_ioctx;

 protected:
  std::shared_ptr<cucascade::io::io_object> create_io_object_for_write(
    std::string path, cucascade::io::write_open_options options) override
  {
    std::ignore = uring_ioctx::create_io_object_for_write(std::move(path), options);
    throw std::bad_alloc{};
  }
};

}  // namespace

TEST_CASE("a truncating open that fails still invalidates its path", "[cache][write][uring]")
{
  write_cache_fixture fixture;
  auto* const host = fixture.memory->get_memory_spaces_for_tier(cucascade::memory::Tier::HOST)
                       .front()
                       ->get_memory_resource_of<cucascade::memory::Tier::HOST>();
  cucascade::io::uring::config cfg;
  failing_write_open_ioctx ctx{
    1, std::make_shared<cucascade::io::uring::uring_reactor::reactor_context>(cfg, host)};
  ctx.start();

  auto reader = ctx.open_io_object(fixture.path);
  ctx.metadata_store().register_metadata(*reader,
                                         std::make_shared<cucascade::io::io_object_metadata>());
  REQUIRE(ctx.metadata_store().has_path(fixture.path));

  REQUIRE_THROWS_AS(ctx.open_io_object_for_write(
                      fixture.path, {.mode = cucascade::io::write_mode::create_or_truncate}),
                    std::bad_alloc);
  CHECK(std::filesystem::file_size(fixture.path) == 0);
  CHECK_FALSE(ctx.metadata_store().has_path(fixture.path));
  ctx.shutdown();
}

TEST_CASE("a write retires the cached generations of its path", "[cache][write][uring]")
{
  write_cache_fixture fixture;
  auto& cache = *fixture.context->cache();
  auto& ctx   = *fixture.context;

  auto reader = fixture.cached_reader();
  CHECK(read_all(*reader) == pattern(fixture.bytes, 1));
  REQUIRE(cache.generation_count(fixture.path) == 1);
  CHECK(cache.retired_generation_count() == 0);
  ctx.metadata_store().register_metadata(reader->get_io_object(),
                                         std::make_shared<cucascade::io::io_object_metadata>());
  REQUIRE(ctx.metadata_store().has_path(fixture.path));

  auto const new_bytes = pattern(fixture.bytes, 7);
  auto writer =
    ctx.open_io_object_for_write(fixture.path, {.mode = cucascade::io::write_mode::open_existing});

  SECTION("asynchronous write")
  {
    CHECK(cucascade::io::sync_wait(ctx.host_write_async(
            *writer, 0, new_bytes.size(), new_bytes.data())) == new_bytes.size());
  }
  SECTION("synchronous write")
  {
    CHECK(ctx.host_write(*writer, 0, new_bytes.size(), new_bytes.data()) == new_bytes.size());
  }

  // The open reader still owns its generation, now retired; its pinned bytes
  // stay valid for it.  The parsed metadata of the path is gone.
  CHECK(cache.generation_count(fixture.path) == 1);
  CHECK(cache.retired_generation_count() == 1);
  CHECK_FALSE(ctx.metadata_store().has_path(fixture.path));
  CHECK(read_all(*reader).size() == fixture.bytes);
  reader.reset();
  CHECK(wait_for_cache([&] { return cache.generation_count(fixture.path) == 0; }, 5s));
  CHECK(cache.retired_generation_count() == 0);

  // A new reader builds a fresh generation from the written bytes.
  auto fresh = fixture.cached_reader();
  CHECK(read_all(*fresh) == new_bytes);
  CHECK(cache.generation_count(fixture.path) == 1);
}

TEST_CASE("a pending invalidation drops a generation built while the write ran",
          "[cache][write][uring]")
{
  write_cache_fixture fixture;
  auto& cache = *fixture.context->cache();

  // What the write front end does: one pass before the write starts, and one
  // held until the write settles.  A prefetch that raced the write builds a
  // generation in between; firing the pending pass drops it.  The race is
  // simulated with the cache calls the front end makes, not with a real write
  // racing a real prefetch.
  cache.invalidate(fixture.path);
  auto pending = cache.invalidate_later(fixture.path);
  REQUIRE(pending);
  auto racing = fixture.cached_reader();
  REQUIRE(cache.generation_count(fixture.path) == 1);
  CHECK(cache.retired_generation_count() == 0);

  pending.fire();
  CHECK_FALSE(pending);
  CHECK(cache.retired_generation_count() == 1);

  // An invalidated generation is never handed out again, even for the same key
  // and while its old reader keeps it alive: a new reader gets a new one.
  auto again = fixture.cached_reader();
  CHECK(cache.generation_count(fixture.path) == 2);
  CHECK(cache.retired_generation_count() == 1);
  racing.reset();
  CHECK(wait_for_cache([&] { return cache.generation_count(fixture.path) == 1; }, 5s));
  CHECK(cache.retired_generation_count() == 0);
}

TEST_CASE("shutting the cache down waits for a pending invalidation", "[cache][write][uring]")
{
  write_cache_fixture fixture;
  auto pending = fixture.context->cache()->invalidate_later(fixture.path);
  REQUIRE(pending);

  // A pending invalidation stands for a write still in flight: the cache must
  // outlive it, so its destructor waits until it fires.
  std::atomic<bool> closed{false};
  std::thread closer([&] {
    fixture.context->shutdown_cache();
    closed.store(true);
  });
  std::this_thread::sleep_for(200ms);
  CHECK_FALSE(closed.load());
  pending.fire();
  closer.join();
  CHECK(closed.load());
  CHECK(fixture.context->cache() == nullptr);
}

TEST_CASE("lazy write sender invalidates active cache at start and skips on drop or rejection",
          "[cache][write][uring]")
{
  auto memory = identity_memory(1.0, 512ULL << 20);
  cucascade::io::io_config config;
  config.uring_n_reactors = 1;
  auto ctx                = cucascade::io::make_uring_ioctx_factory(*memory)(config);
  REQUIRE(ctx != nullptr);
  ctx->start();

  auto const bytes = std::size_t{2} * (std::size_t{1} << 20);
  auto const path  = (std::filesystem::temp_directory_path() /
                     ("cucascade_lazy_write_cache_" + std::to_string(::getpid()) + ".bin"))
                      .string();
  struct cleanup_guard {
    std::shared_ptr<cucascade::io::ioctx> ctx;
    std::string path;
    ~cleanup_guard()
    {
      if (ctx) {
        ctx->shutdown();
        ctx->shutdown_cache();
      }
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  } guard{ctx, path};

  {
    auto const old_bytes = pattern(bytes, 1);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<char const*>(old_bytes.data()),
              static_cast<std::streamsize>(old_bytes.size()));
  }
  auto const new_bytes = pattern(bytes, 9);
  auto writer =
    ctx->open_io_object_for_write(path, {.mode = cucascade::io::write_mode::open_existing});

  SECTION("an externally owned cache supports immediate and delayed scalar reads")
  {
    cucascade::io::cache::fs_cache cache{*memory, ctx.get(), identity_cache_config(), nullptr};
    std::uint8_t byte{};
    CHECK(cache.host_read(*writer, 0, 1, &byte) == 1);
    CHECK(byte == pattern(1, 1).front());
    byte         = 0;
    auto handle  = std::make_unique<cucascade::io::cache::cache_handle>();
    auto delayed = cache.host_read_async(*writer, 0, 1, &byte, handle.get());
    auto op      = cucascade::test::start_sender(std::move(delayed));
    handle.reset();
    CHECK(op.wait_get(5s) == 1);
    CHECK(byte == pattern(1, 1).front());
  }

  SECTION("lazy scalar reads observe a write extending the previous EOF")
  {
    ctx->initialize_cache(*memory, identity_cache_config(), nullptr);
    REQUIRE(ctx->uses_fs_cache());
    std::uint8_t byte{};
    rmm::cuda_stream stream;
    rmm::device_buffer buffer(1, stream);
    auto host = ctx->host_read_async(*writer, bytes, 1, &byte);
    auto device =
      ctx->device_read_async(*writer, bytes, 1, static_cast<std::uint8_t*>(buffer.data()), stream);
    REQUIRE(ctx->host_write(*writer, bytes, 1, new_bytes.data()) == 1);
    CHECK(cucascade::io::sync_wait(std::move(host)) == 1);
    CHECK(byte == new_bytes.front());
    CHECK(cucascade::io::sync_wait(std::move(device)) == 1);
    byte = 0;
    REQUIRE(cudaMemcpy(&byte, buffer.data(), 1, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(byte == new_bytes.front());
  }

  SECTION("write created before cache init invalidates cache attached before start (none -> B)")
  {
    auto sender = ctx->host_write_async(*writer, 0, new_bytes.size(), new_bytes.data());

    ctx->initialize_cache(*memory, identity_cache_config(), nullptr);
    REQUIRE(ctx->uses_fs_cache());
    auto obj = ctx->open_io_object(path);
    auto ds  = std::make_unique<datasource>(ctx, obj);
    advise(*ds, bytes);
    CHECK(read_all(*ds) == pattern(bytes, 1));
    REQUIRE(ctx->cache()->generation_count(path) == 1);
    REQUIRE(ctx->cache()->retired_generation_count() == 0);

    CHECK(cucascade::io::sync_wait(std::move(sender)) == new_bytes.size());
    CHECK(ctx->cache()->retired_generation_count() == 1);
    datasource fresh{ctx, ctx->open_io_object(path)};
    CHECK(read_all(fresh) == new_bytes);
    ds.reset();
    CHECK(wait_for_cache([&] { return ctx->cache()->generation_count(path) == 0; }, 5s));
  }

  SECTION("write created across cache swap invalidates replacement cache (A -> B)")
  {
    ctx->initialize_cache(*memory, identity_cache_config(), nullptr);
    REQUIRE(ctx->uses_fs_cache());
    auto sender = ctx->host_write_async(*writer, 0, new_bytes.size(), new_bytes.data());

    std::uint8_t sentinel = 0xab;
    auto prior_read       = ctx->host_read_async(*writer, 0, 1, &sentinel);
    ctx->shutdown_cache();
    ctx->initialize_cache(*memory, identity_cache_config(), nullptr);
    REQUIRE(ctx->uses_fs_cache());
    try {
      std::ignore = cucascade::io::sync_wait(std::move(prior_read));
      FAIL("a pending read must not switch to the replacement cache");
    } catch (std::system_error const& error) {
      CHECK(error.code() == std::errc::operation_canceled);
    }
    CHECK(sentinel == 0xab);
    auto obj = ctx->open_io_object(path);
    auto ds  = std::make_unique<datasource>(ctx, obj);
    advise(*ds, bytes);
    CHECK(read_all(*ds) == pattern(bytes, 1));
    REQUIRE(ctx->cache()->retired_generation_count() == 0);

    CHECK(cucascade::io::sync_wait(std::move(sender)) == new_bytes.size());
    CHECK(ctx->cache()->retired_generation_count() == 1);
    datasource fresh{ctx, ctx->open_io_object(path)};
    CHECK(read_all(fresh) == new_bytes);
    ds.reset();
    CHECK(wait_for_cache([&] { return ctx->cache()->generation_count(path) == 0; }, 5s));
  }

  SECTION("dropping unstarted write sender or call-time write rejection does not invalidate cache")
  {
    ctx->initialize_cache(*memory, identity_cache_config(), nullptr);
    REQUIRE(ctx->uses_fs_cache());
    auto obj = ctx->open_io_object(path);
    auto ds  = std::make_unique<datasource>(ctx, obj);
    advise(*ds, bytes);
    CHECK(read_all(*ds) == pattern(bytes, 1));
    ctx->metadata_store().register_metadata(ds->get_io_object(),
                                            std::make_shared<cucascade::io::io_object_metadata>());
    REQUIRE(ctx->cache()->generation_count(path) == 1);
    REQUIRE(ctx->cache()->retired_generation_count() == 0);
    REQUIRE(ctx->metadata_store().has_path(path));

    {
      auto dropped = ctx->host_write_async(*writer, 0, new_bytes.size(), new_bytes.data());
      (void)dropped;
    }
    CHECK(ctx->cache()->retired_generation_count() == 0);
    CHECK(ctx->metadata_store().has_path(path));

    // Overlapping write slices are rejected at call time before constructing write_invalidation.
    std::array<cucascade::io::write_slice, 2> overlapping{
      cucascade::io::write_slice{0, 64, new_bytes.data()},
      cucascade::io::write_slice{32, 64, new_bytes.data() + 32}};
    auto rejected = ctx->host_writev_async(*writer, overlapping);
    CHECK_THROWS(cucascade::io::sync_wait(std::move(rejected)));
    CHECK(ctx->cache()->retired_generation_count() == 0);
    CHECK(ctx->metadata_store().has_path(path));
    ds.reset();
  }
}
