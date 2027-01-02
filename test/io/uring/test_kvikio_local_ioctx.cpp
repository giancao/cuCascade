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

#include "io/uring/kvikio_test_hooks.hpp"
#include "utils/allocation_counter.hpp"
#include "utils/child_test_runner.hpp"
#include "utils/cuda_test_utils.hpp"
#include "utils/kvikio_allocation_checks.hpp"
#include "utils/sender_test_helpers.hpp"
#include "utils/test_memory_resources.hpp"

#include <cucascade/error.hpp>
#include <cucascade/io/advising_reader.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/cache/types.hpp>
#include <cucascade/io/column_admission.hpp>
#include <cucascade/io/config.hpp>
#include <cucascade/io/datasource_factory.hpp>
#include <cucascade/io/io_attribution.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/uring/config.hpp>
#include <cucascade/io/uring/kvikio_local_ioctx.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <stdexec/execution.hpp>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <latch>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {

using cucascade::io::device_buffer;
using cucascade::io::host_buffer;
using cucascade::io::io_attribution_role;
using cucascade::io::io_config;
using cucascade::io::io_priority;
using cucascade::io::io_provider_type;
using cucascade::io::not_implemented_error;
using cucascade::io::prepared_io_completion;
using cucascade::io::prepared_io_slice;
using cucascade::io::range;
using cucascade::io::uring::kvikio_local_ioctx;

[[nodiscard]] std::uint8_t byte_at(std::size_t off) noexcept
{
  return static_cast<std::uint8_t>((off * 2654435761ULL) >> 11);
}

[[nodiscard]] bool holds_bytes(std::uint8_t const* data, std::size_t off, std::size_t size)
{
  for (std::size_t i = 0; i < size; ++i) {
    if (data[i] != byte_at(off + i)) { return false; }
  }
  return true;
}

[[nodiscard]] bool has_cuda_gpu() noexcept
{
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
    std::ignore = cudaGetLastError();
    return false;
  }
  return true;
}

struct scratch_file {
  std::string path;

  explicit scratch_file(std::size_t bytes)
  {
    static std::atomic<int> seq{0};
    path = (std::filesystem::temp_directory_path() /
            ("cucascade_kvikio_local_" + std::to_string(::getpid()) + "_" +
             std::to_string(seq.fetch_add(1)) + ".bin"))
             .string();
    std::vector<char> data(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
      data[i] = static_cast<char>(byte_at(i));
    }
    std::ofstream out(path, std::ios::binary);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    out.close();
    REQUIRE(out);
  }

  ~scratch_file()
  {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }

  scratch_file(scratch_file const&)            = delete;
  scratch_file& operator=(scratch_file const&) = delete;
};

[[nodiscard]] std::unique_ptr<cucascade::memory::memory_reservation_manager> make_single_gpu_rm(
  bool portable_host, std::size_t host_capacity = std::size_t{256} << 20)
{
  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(std::size_t{1} << 30)
    .set_reservation_fraction_per_gpu(0.75)
    .set_gpu_memory_resource_factory(cucascade::test::make_shared_current_device_resource)
    .set_per_numa_region_capacity(host_capacity)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(1.0)
    .set_host_portability(portable_host);
  return std::make_unique<cucascade::memory::memory_reservation_manager>(builder.build());
}

[[nodiscard]] cucascade::memory::fixed_size_host_memory_resource* first_host_mr(
  cucascade::memory::memory_reservation_manager& rm)
{
  auto spaces = rm.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  REQUIRE(!spaces.empty());
  return spaces.front()->get_memory_resource_of<cucascade::memory::Tier::HOST>();
}

}  // namespace

TEST_CASE("kvikio_local_ioctx 0-GPU host-only reads, read-only contract, and ENOTSUP on device",
          "[kvikio][uring][io]")
{
  REQUIRE(cucascade::io::kvikio_available());

  constexpr std::size_t bytes = (2UL << 20) + 123;
  scratch_file const file{bytes};

  cucascade::memory::lifetime_domain domain;
  cucascade::io::uring::config cfg{};
  auto ctx = kvikio_local_ioctx::create(2, cfg, nullptr, &domain);
  ctx->set_attribution_role(io_attribution_role::scan_kvikio);
  ctx->start();

  CHECK(ctx->type() == cucascade::io::io_context_type::uring);
  CHECK(ctx->supports(file.path));
  CHECK_FALSE(ctx->supports("s3://bucket/object"));
  CHECK(ctx->supports_vector_host_read());
  CHECK_FALSE(ctx->supports_device_read());
  CHECK_FALSE(ctx->supports_host_to_device_read());
  CHECK_FALSE(ctx->supports_device_range_read());
  CHECK_FALSE(ctx->supports_write());
  CHECK_FALSE(ctx->supports_device_write());
  CHECK(ctx->host_staging_bytes() == 0);

  auto obj = ctx->open_io_object("file://" + file.path);
  REQUIRE(obj != nullptr);
  CHECK(obj->size() == bytes);
  CHECK_FALSE(obj->writable());
  CHECK(obj->validation_tag_is_strong());
  CHECK_FALSE(obj->validation_tag().empty());
  CHECK(obj->identity().kind == cucascade::io::identity_kind::object_tag);
  CHECK(obj->identity().version == obj->validation_tag());

  std::vector<std::uint8_t> buf(bytes, 0);
  CHECK(ctx->host_read(*obj, 13, bytes - 13, buf.data()) == bytes - 13);
  CHECK(holds_bytes(buf.data(), 13, bytes - 13));
  CHECK(ctx->host_read(*obj, bytes - 10, 50, buf.data()) == 10);
  CHECK(holds_bytes(buf.data(), bytes - 10, 10));
  CHECK(ctx->host_read(*obj, bytes + 10, 64, buf.data()) == 0);

  std::vector<std::uint8_t> async_buf(65536, 0);
  CHECK(cucascade::io::sync_wait(ctx->host_read_async(*obj, 4096, 65536, async_buf.data())) ==
        65536);
  CHECK(holds_bytes(async_buf.data(), 4096, 65536));

  // R08: explicit read-only contract.
  CHECK_THROWS_AS(ctx->open_io_object_for_write(file.path), not_implemented_error);
  CHECK_THROWS_AS(ctx->host_write(*obj, 0, 16, async_buf.data()), not_implemented_error);
  CHECK_THROWS_AS(cucascade::io::sync_wait(ctx->host_write_async(*obj, 0, 16, async_buf.data())),
                  not_implemented_error);
  CHECK(ctx->attribution_snapshot().error_count == 1);  // rejected async write
  CHECK_THROWS_AS(ctx->flush(*obj), not_implemented_error);
  CHECK_THROWS_AS(cucascade::io::sync_wait(ctx->flush_async(*obj)), not_implemented_error);

  CHECK(ctx->attribution_snapshot().error_count == 2);  // rejected async flush

  // R09: 0-GPU host-only context rejects device read with ENOTSUP.
  std::uint8_t dummy = 0;
  try {
    std::ignore = cucascade::io::sync_wait(
      ctx->device_read_async_io(*obj, 0, 64, &dummy, ::cuda::stream_ref{cudaStream_t{nullptr}}));
    FAIL("expected ENOTSUP for device read on 0-GPU host-only context");
  } catch (std::system_error const& e) {
    CHECK(e.code() == std::errc::not_supported);
  }

  // R12: conservation invariant.
  auto const snap = ctx->attribution_snapshot();
  CHECK(snap.host_read_io_calls == 3);
  CHECK(snap.demand_host_bytes == (bytes - 13) + 10 + 65536);
  CHECK(snap.scan_backend_bytes() == snap.demand_host_bytes + snap.prefetch_bytes +
                                       snap.demand_device_bytes + snap.dual_target_bytes);
  CHECK(snap.error_count == 3);  // one additional rejection for the device read

  // An inline EOF callback may release both external owners before the
  // second slice is submitted.
  std::vector<prepared_io_slice> slices;
  slices.emplace_back(range{bytes, 1}, host_buffer{async_buf.data()});
  slices.front().on_complete = std::make_shared<prepared_io_completion>(
    [&](std::span<cucascade::io::cache::cached_chunk* const>, bool) noexcept {
      obj.reset();
      ctx.reset();
    });
  slices.emplace_back(range{0, 1024}, host_buffer{async_buf.data()});
  CHECK(cucascade::io::sync_wait(ctx->mixed_readv_async_io(*obj, std::move(slices))) == 1024);
  CHECK_FALSE(obj);
  CHECK_FALSE(ctx);
  CHECK(holds_bytes(async_buf.data(), 0, 1024));
}

TEST_CASE("kvikio_local_ioctx single-lifecycle shutdown and post-shutdown rejection (R03)",
          "[kvikio][uring][io]")
{
  scratch_file const file{16384};
  cucascade::io::uring::config cfg{};
  auto ctx = kvikio_local_ioctx::create(1, cfg, nullptr, nullptr);
  ctx->start();
  auto obj = ctx->open_io_object(file.path);

  ctx->shutdown();
  ctx->shutdown();  // idempotent

  // Restart after shutdown is forbidden (single-lifecycle).
  CHECK_THROWS_AS(ctx->start(), std::logic_error);

  // Post-shutdown open/read report operation_canceled.
  try {
    std::ignore = ctx->open_io_object(file.path);
    FAIL("expected operation_canceled on post-shutdown open");
  } catch (std::system_error const& e) {
    CHECK(e.code() == std::errc::operation_canceled);
  }

  std::vector<std::uint8_t> buf(4096, 0);
  try {
    std::ignore = ctx->host_read(*obj, 0, buf.size(), buf.data());
    FAIL("expected operation_canceled on post-shutdown host_read");
  } catch (std::system_error const& e) {
    CHECK(e.code() == std::errc::operation_canceled);
  }

  try {
    std::ignore =
      cucascade::io::sync_wait(ctx->host_read_async_io(*obj, 0, buf.size(), buf.data()));
    FAIL("expected operation_canceled on post-shutdown host_read_async_io");
  } catch (std::system_error const& e) {
    CHECK(e.code() == std::errc::operation_canceled);
  }

  // A-P1-3: post-shutdown fast paths (0-byte host_read_io & empty mixed_readv_async_io)
  // must still reject with operation_canceled rather than returning 0.
  try {
    std::ignore = ctx->host_read_io(*obj, 0, 0, buf.data());
    FAIL("expected operation_canceled on post-shutdown 0-byte host_read_io");
  } catch (std::system_error const& e) {
    CHECK(e.code() == std::errc::operation_canceled);
  }

  try {
    std::ignore = cucascade::io::sync_wait(ctx->mixed_readv_async_io(*obj, {}));
    FAIL("expected operation_canceled on post-shutdown empty mixed_readv_async_io");
  } catch (std::system_error const& e) {
    CHECK(e.code() == std::errc::operation_canceled);
  }

  auto const canceled_before = ctx->attribution_snapshot().canceled_count;
  auto const stream          = ::cuda::stream_ref{cudaStream_t{nullptr}};
  CHECK_THROWS_AS(cucascade::io::sync_wait(ctx->host_read_async(*obj, 0, 0, nullptr)),
                  std::system_error);
  CHECK_THROWS_AS(cucascade::io::sync_wait(ctx->device_read_async(*obj, 0, 0, nullptr, stream)),
                  std::system_error);
  CHECK_THROWS_AS(cucascade::io::sync_wait(ctx->host_readv_async_io(*obj, {})), std::system_error);
  CHECK_THROWS_AS(cucascade::io::sync_wait(ctx->device_readv_async_io(*obj, {}, stream)),
                  std::system_error);
  CHECK(ctx->attribution_snapshot().canceled_count == canceled_before + 4);

  // A-P1-3: foreign io_object must throw std::invalid_argument (never rewritten to
  // operation_canceled even after ctx is shut down, and never bypassed by 0-byte/empty).
  auto ctx2 = kvikio_local_ioctx::create(1, cfg, nullptr, nullptr);
  ctx2->start();
  auto obj2 = ctx2->open_io_object(file.path);
  CHECK_THROWS_AS(ctx->host_read_io(*obj2, 0, 0, buf.data()), std::invalid_argument);
  CHECK_THROWS_AS(ctx->host_read_io(*obj2, 0, 64, buf.data()), std::invalid_argument);
  CHECK_THROWS_AS(cucascade::io::sync_wait(ctx->mixed_readv_async_io(*obj2, {})),
                  std::invalid_argument);
  CHECK_THROWS_AS(ctx2->host_read_io(*obj, 0, 0, buf.data()), std::invalid_argument);
  CHECK_THROWS_AS(cucascade::io::sync_wait(ctx2->mixed_readv_async_io(*obj, {})),
                  std::invalid_argument);
  ctx2->shutdown();
}

TEST_CASE("kvikio_local_ioctx rejection allows reentrant shutdown", "[kvikio][uring][io]")
{
  if (cucascade::test::run_in_child("CUCASCADE_KVIKIO_LOCAL_REJECTION", std::chrono::seconds{20})) {
    return;
  }
  scratch_file const file{4096};
  auto ctx = kvikio_local_ioctx::create(1, {}, nullptr, nullptr);
  ctx->start();
  auto obj = ctx->open_io_object(file.path);
  ctx->shutdown();
  std::uint8_t byte{};
  std::size_t rejected = 0;
  std::vector<prepared_io_slice> slices;
  slices.emplace_back(range{0, 1}, host_buffer{&byte}).on_complete =
    std::make_shared<prepared_io_completion>([&](auto, bool ok) noexcept {
      if (!ok) { ++rejected; }
      ctx->shutdown();
    });
  CHECK_THROWS_AS(cucascade::io::sync_wait(ctx->mixed_readv_async_io(*obj, std::move(slices))),
                  std::system_error);
  CHECK(rejected == 1);
  CHECK(ctx->attribution_snapshot().canceled_count == 1);
}

TEST_CASE("kvikio_local_ioctx defers worker/inline self-destruction without deadlocking (R01/R02)",
          "[kvikio][uring][io]")
{
  scratch_file const file{4UL << 20};
  auto const main_tid = std::this_thread::get_id();
  bool ran_off_main   = false;

  for (int attempt = 0; attempt < 32 && !ran_off_main; ++attempt) {
    cucascade::io::uring::test_hooks::reset_kvikio_counters();

    std::unique_ptr<cucascade::memory::memory_reservation_manager> rm;
    cucascade::memory::lifetime_domain* dom = nullptr;
    if (has_cuda_gpu()) {
      rm  = make_single_gpu_rm(/*portable_host=*/true);
      dom = &rm->get_lifetime_domain();
    }

    cucascade::io::uring::config cfg{};
    std::shared_ptr<kvikio_local_ioctx> ctx;
    if (rm != nullptr) {
      std::vector<kvikio_local_ioctx::device_group> groups{{0, {9999}, first_host_mr(*rm)}};
      ctx = kvikio_local_ioctx::create(groups, 1, cfg);
      CHECK(ctx->host_staging_bytes() > 0);
    } else {
      ctx = kvikio_local_ioctx::create(1, cfg, nullptr, dom);
    }
    ctx->start();

    auto obj = ctx->open_io_object(file.path);
    std::vector<std::uint8_t> buf(2UL << 20, 0);
    std::mutex done_mtx;
    std::condition_variable done_cv;
    bool finished    = false;
    bool ok          = false;
    bool cb_off_main = false;

    auto sender = ctx->host_read_async_io(*obj, 4096, buf.size(), buf.data());
    std::weak_ptr<kvikio_local_ioctx> weak_ctx = ctx;
    // Move the SOLE shared_ptr to ctx into the inline callback so it drops on the
    // KvikIO worker thread!
    auto op = cucascade::test::start_sender(
      std::move(sender) | stdexec::then([captured_ctx = std::move(ctx),
                                         &done_mtx,
                                         &done_cv,
                                         &finished,
                                         &ok,
                                         &cb_off_main,
                                         main_tid](std::size_t n) mutable {
        cb_off_main = (std::this_thread::get_id() != main_tid);
        ok          = (n == (2UL << 20));
        captured_ctx.reset();
        {
          std::lock_guard<std::mutex> lk(done_mtx);
          finished = true;
        }
        done_cv.notify_all();
        return n;
      }));

    REQUIRE(ctx == nullptr);
    {
      std::unique_lock<std::mutex> lk(done_mtx);
      REQUIRE(done_cv.wait_for(lk, std::chrono::seconds{10}, [&] { return finished; }));
    }
    REQUIRE(op.wait_get(std::chrono::seconds{10}) == (2UL << 20));
    CHECK(ok);
    CHECK(holds_bytes(buf.data(), 4096, buf.size()));
    // Wait for batch_job::finalize() on the worker thread to release ctx_keepalive
    // and execute custom_delete() (which bumps kvikio_deferred_destroy_count) before
    // asserting the hook counter.
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    while (
      std::chrono::steady_clock::now() < deadline &&
      (!weak_ctx.expired() ||
       (cb_off_main && cucascade::io::uring::test_hooks::kvikio_deferred_destroy_count() == 0))) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    REQUIRE(weak_ctx.expired());
    if (cb_off_main) {
      ran_off_main = true;
      CHECK(cucascade::io::uring::test_hooks::kvikio_deferred_destroy_count() >= 1);
    }

    // Destroying rm here must wait for deferred teardown and staging block return (R02).
    rm.reset();
  }
  REQUIRE(ran_off_main);
}

TEST_CASE(
  "kvikio_local_ioctx re-entrant shutdown barrier, 0-GPU domain borrow, and fragmented edge cases",
  "[kvikio][uring][io]")
{
  // 1. A-P0-3: re-entrant shutdown() inside completion callback does not destroy kx::IoContext
  //    on a worker thread, and a concurrent non-worker shutdown() waits until the callback exits.
  {
    scratch_file const file{4UL << 20};
    auto const main_tid = std::this_thread::get_id();
    bool ran_off_main   = false;
    for (int attempt = 0; attempt < 32 && !ran_off_main; ++attempt) {
      cucascade::io::uring::config cfg{};
      auto ctx = kvikio_local_ioctx::create(1, cfg, nullptr, nullptr);
      ctx->start();
      auto obj = ctx->open_io_object(file.path);

      std::vector<std::uint8_t> buf(2UL << 20, 0);
      std::mutex mtx;
      std::condition_variable cv;
      bool in_cb            = false;
      bool allow_cb_exit    = false;
      bool cb_exited        = false;
      bool cb_off_main      = false;
      bool shutdown_started = false;
      bool shutdown_done    = false;

      auto sender = ctx->host_read_async_io(*obj, 0, buf.size(), buf.data());
      auto op     = cucascade::test::start_sender(
        std::move(sender) |
        stdexec::then(
          [ctx_copy = ctx, &mtx, &cv, &in_cb, &allow_cb_exit, &cb_exited, &cb_off_main, main_tid](
            std::size_t n) mutable {
            cb_off_main = (std::this_thread::get_id() != main_tid);
            ctx_copy->shutdown();
            {
              std::lock_guard<std::mutex> lk(mtx);
              in_cb = true;
            }
            cv.notify_all();
            if (cb_off_main) {
              std::unique_lock<std::mutex> lk(mtx);
              cv.wait_for(lk, std::chrono::seconds{5}, [&] { return allow_cb_exit; });
            }
            ctx_copy.reset();
            {
              std::lock_guard<std::mutex> lk(mtx);
              cb_exited = true;
            }
            cv.notify_all();
            return n;
          }));

      {
        std::unique_lock<std::mutex> lk(mtx);
        REQUIRE(cv.wait_for(lk, std::chrono::seconds{10}, [&] { return in_cb; }));
      }
      if (cb_off_main) {
        ran_off_main = true;
        std::thread shutdown_thread([&] {
          {
            std::lock_guard<std::mutex> lk(mtx);
            shutdown_started = true;
          }
          cv.notify_all();
          ctx->shutdown();
          {
            std::lock_guard<std::mutex> lk(mtx);
            shutdown_done = true;
          }
          cv.notify_all();
        });
        {
          std::unique_lock<std::mutex> lk(mtx);
          REQUIRE(cv.wait_for(lk, std::chrono::seconds{5}, [&] { return shutdown_started; }));
          // Worker is still blocked inside the callback, so non-worker shutdown() must wait.
          CHECK_FALSE(shutdown_done);
          allow_cb_exit = true;
        }
        cv.notify_all();
        shutdown_thread.join();
        std::lock_guard<std::mutex> lk(mtx);
        CHECK(cb_exited);
        CHECK(shutdown_done);
      } else {
        ctx->shutdown();
      }
      ctx.reset();
    }
    REQUIRE(ran_off_main);
  }

  // 2. A-P0-4: 0-GPU kvikio_local_ioctx registers a borrow on lifetime_domain so
  //    memory_reservation_manager cannot stop the reaper while the context is still alive.
  {
    cucascade::memory::lifetime_domain domain;
    cucascade::io::uring::config cfg{};
    CHECK(domain.active_borrows() == 0);
    auto ctx = kvikio_local_ioctx::create(1, cfg, nullptr, &domain);
    CHECK(domain.active_borrows() == 1);
    ctx->start();
    ctx.reset();
    CHECK(domain.active_borrows() == 0);
    domain.drain_and_stop();
  }

  // 3. A-P0-2 & A-P1-1: fragmented slice validation (past-EOF chunk must never publish READY;
  //    pure-HOST gaps and overlapping/unsorted chunks must throw std::invalid_argument).
  {
    constexpr std::size_t chunk_sz = 65536;
    constexpr std::size_t file_sz  = chunk_sz + 4096;  // 1 full chunk + 4 KiB tail
    scratch_file const file{file_sz};
    cucascade::memory::numa_region_pinned_host_memory_resource upstream(0);
    cucascade::memory::fixed_size_host_memory_resource host_mr(
      0, upstream, chunk_sz * 8, chunk_sz * 8, chunk_sz, 4, 2);
    cucascade::io::uring::config cfg{};
    auto ctx = kvikio_local_ioctx::create(1, cfg, &host_mr, nullptr);
    ctx->start();
    auto obj = ctx->open_io_object(file.path);

    std::vector<std::uint8_t> c0_buf(chunk_sz, 0xAA);
    std::vector<std::uint8_t> c1_buf(chunk_sz, 0xBB);

    auto init_chunk = [](cucascade::io::cache::cached_chunk& ch,
                         std::uint8_t* ptr,
                         cucascade::io::cache::chunk_fill fill) {
      ch.data = ptr;
      REQUIRE(ch.state.merge_fill(fill));
    };

    // 3a. Pure-HOST fragmented slice with gap in L -> rejected with std::invalid_argument.
    {
      cucascade::io::cache::cached_chunk c0{0};
      cucascade::io::cache::cached_chunk c1{chunk_sz};
      init_chunk(c0, c0_buf.data(), cucascade::io::cache::chunk_fill::prefix_of(8));
      init_chunk(c1, c1_buf.data(), cucascade::io::cache::chunk_fill::whole());
      // c0 covers [0, 32768), c1 covers [chunk_sz, file_sz) -> gap [32768, chunk_sz)!
      std::atomic<int> cb_calls{0};
      bool cb_ok = true;
      prepared_io_slice s{range{0, file_sz},
                          host_buffer{std::vector<cucascade::io::cache::cached_chunk*>{&c0, &c1}}};
      s.on_complete = std::make_shared<prepared_io_completion>(
        [&](std::span<cucascade::io::cache::cached_chunk* const>, bool ok) noexcept {
          cb_calls.fetch_add(1, std::memory_order_relaxed);
          cb_ok = ok;
        });
      std::vector<prepared_io_slice> slices;
      slices.push_back(std::move(s));
      CHECK_THROWS_AS(cucascade::io::sync_wait(ctx->mixed_readv_async_io(*obj, std::move(slices))),
                      std::invalid_argument);
      CHECK(cb_calls.load() == 1);
      CHECK_FALSE(cb_ok);
    }

    // 3b. Overlapping / unsorted fragmented chunks -> rejected with std::invalid_argument.
    {
      cucascade::io::cache::cached_chunk c0{chunk_sz};
      cucascade::io::cache::cached_chunk c1{0};
      init_chunk(c0, c0_buf.data(), cucascade::io::cache::chunk_fill::whole());
      init_chunk(c1, c1_buf.data(), cucascade::io::cache::chunk_fill::whole());
      prepared_io_slice s{range{0, file_sz},
                          host_buffer{std::vector<cucascade::io::cache::cached_chunk*>{&c0, &c1}}};
      std::vector<prepared_io_slice> slices;
      slices.push_back(std::move(s));
      CHECK_THROWS_AS(cucascade::io::sync_wait(ctx->mixed_readv_async_io(*obj, std::move(slices))),
                      std::invalid_argument);
    }

    // 3c. A-P0-2: chunk 0 in-bounds + chunk 1 wholly past EOF -> chunk 0 completes true,
    //     chunk 1 completes false (NEVER published READY!).
    {
      cucascade::io::cache::cached_chunk c0{0};
      cucascade::io::cache::cached_chunk c1{2 * chunk_sz};
      init_chunk(c0, c0_buf.data(), cucascade::io::cache::chunk_fill::whole());
      init_chunk(c1, c1_buf.data(), cucascade::io::cache::chunk_fill::whole());
      bool c0_ok = false;
      bool c1_ok = true;
      int c0_cnt = 0;
      int c1_cnt = 0;
      prepared_io_slice s{range{0, chunk_sz},
                          host_buffer{std::vector<cucascade::io::cache::cached_chunk*>{&c0, &c1}}};
      s.on_complete = std::make_shared<prepared_io_completion>(
        [&](std::span<cucascade::io::cache::cached_chunk* const> chunks, bool ok) noexcept {
          for (auto* ch : chunks) {
            if (ch == &c0) {
              c0_ok = ok;
              ++c0_cnt;
            } else if (ch == &c1) {
              c1_ok = ok;
              ++c1_cnt;
            }
          }
        });
      std::vector<prepared_io_slice> slices;
      slices.push_back(std::move(s));
      REQUIRE(cucascade::io::sync_wait(ctx->mixed_readv_async_io(*obj, std::move(slices))) ==
              chunk_sz);
      CHECK(c0_cnt == 1);
      CHECK(c0_ok);
      CHECK(c1_cnt == 1);
      CHECK_FALSE(c1_ok);
      CHECK(holds_bytes(c0_buf.data(), 0, chunk_sz));
    }

    ctx->shutdown();
  }
}

TEST_CASE("kvikio_local_ioctx GPU device reads, dual-target subrange, streams, and errors",
          "[kvikio][uring][io][gpu]")
{
  if (!has_cuda_gpu()) { SKIP("no CUDA GPU available"); }

  // R09: non-portable single-GPU HOST MR must fail cleanly and roll back all borrowed blocks.
  {
    auto non_portable_rm    = make_single_gpu_rm(/*portable_host=*/false);
    auto* mr                = first_host_mr(*non_portable_rm);
    auto const avail_before = mr->get_available_memory();
    cucascade::io::uring::config cfg{};
    std::vector<kvikio_local_ioctx::device_group> groups{{0, {}, mr}};
    CHECK_THROWS(
      kvikio_local_ioctx::create(groups, 1, cfg, &non_portable_rm->get_lifetime_domain()));
    CHECK(non_portable_rm->get_lifetime_domain().active_borrows() == 0);
    CHECK(mr->get_available_memory() == avail_before);
  }

  auto rm  = make_single_gpu_rm(/*portable_host=*/true);
  auto* mr = first_host_mr(*rm);
  cucascade::io::uring::config cfg{};
  // R11: impossible CPU id {9999} must intersect to empty and warn rather than throw.
  std::vector<kvikio_local_ioctx::device_group> groups{{0, {9999}, mr}};
  auto ctx = kvikio_local_ioctx::create(groups, 2, cfg, &rm->get_lifetime_domain());
  ctx->set_attribution_role(io_attribution_role::scan_kvikio);
  ctx->start();

  CHECK(ctx->supports_device_read());
  CHECK(ctx->supports_host_to_device_read());
  CHECK(ctx->supports_device_range_read());
  CHECK(ctx->host_staging_bytes() ==
        2 * std::min<std::size_t>(64, (64UL << 20) / mr->get_block_size()) * mr->get_block_size());

  constexpr std::size_t file_bytes = (3UL << 20) + 513;
  scratch_file const file{file_bytes};
  auto obj = ctx->open_io_object(file.path);

  cudaStream_t stream1 = nullptr;
  cudaStream_t stream2 = nullptr;
  REQUIRE(cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking) == cudaSuccess);
  REQUIRE(cudaStreamCreateWithFlags(&stream2, cudaStreamNonBlocking) == cudaSuccess);

  void* d_buf1 = nullptr;
  void* d_buf2 = nullptr;
  REQUIRE(cudaMalloc(&d_buf1, 131072) == cudaSuccess);
  REQUIRE(cudaMalloc(&d_buf2, 131072) == cudaSuccess);

  // Pure device reads on null stream, cudaStreamLegacy, and cudaStreamPerThread (resolved by
  // `detail::resolve_default_streams` inside `kvikio_local_ioctx` for backend parity).
  {
    CHECK(cucascade::io::sync_wait(
            ctx->device_read_async_io(*obj,
                                      4096,
                                      65536,
                                      static_cast<std::uint8_t*>(d_buf1),
                                      ::cuda::stream_ref{cudaStream_t{nullptr}})) == 65536);
    std::vector<std::uint8_t> verify(65536);
    REQUIRE(cudaMemcpy(verify.data(), d_buf1, 65536, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(holds_bytes(verify.data(), 4096, 65536));

    CHECK(cucascade::io::sync_wait(
            ctx->device_read_async_io(*obj,
                                      8192,
                                      65536,
                                      static_cast<std::uint8_t*>(d_buf1),
                                      ::cuda::stream_ref{cudaStreamLegacy})) == 65536);
    REQUIRE(cudaMemcpy(verify.data(), d_buf1, 65536, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(holds_bytes(verify.data(), 8192, 65536));

    CHECK(cucascade::io::sync_wait(
            ctx->device_read_async_io(*obj,
                                      12288,
                                      65536,
                                      static_cast<std::uint8_t*>(d_buf1),
                                      ::cuda::stream_ref{cudaStreamPerThread})) == 65536);
    REQUIRE(cudaMemcpy(verify.data(), d_buf1, 65536, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(holds_bytes(verify.data(), 12288, 65536));
  }

  // R05: heterogeneous mixed_readv_async_io spanning two different streams + host slice.
  {
    std::vector<std::uint8_t> host_dst(16384, 0);
    std::vector<prepared_io_slice> slices;
    slices.emplace_back(range{0, 16384}, host_buffer{host_dst.data()});
    slices.emplace_back(
      range{16384, 65536},
      device_buffer{static_cast<std::uint8_t*>(d_buf1), ::cuda::stream_ref{stream1}, 0});
    slices.emplace_back(
      range{1UL << 20, 65536},
      device_buffer{static_cast<std::uint8_t*>(d_buf2), ::cuda::stream_ref{stream2}, 0});
    slices[0].priority = io_priority::low;
    slices[1].priority = io_priority::high;
    slices[2].priority = io_priority::high;

    CHECK(cucascade::io::sync_wait(ctx->mixed_readv_async_io(*obj, std::move(slices))) ==
          16384 + 65536 + 65536);
    CHECK(holds_bytes(host_dst.data(), 0, 16384));

    std::vector<std::uint8_t> v1(65536), v2(65536);
    REQUIRE(cudaMemcpy(v1.data(), d_buf1, 65536, cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(v2.data(), d_buf2, 65536, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(holds_bytes(v1.data(), 16384, 65536));
    CHECK(holds_bytes(v2.data(), 1UL << 20, 65536));
  }

  // R04: contiguous dual-target (HOST + DEVICE) slice verifies both targets & single on_complete.
  {
    void* raw_pinned = nullptr;
    REQUIRE(cudaHostAlloc(&raw_pinned, 65536, cudaHostAllocPortable) == cudaSuccess);
    std::unique_ptr<std::uint8_t, decltype(&cudaFreeHost)> host_dst(
      static_cast<std::uint8_t*>(raw_pinned), &cudaFreeHost);
    std::memset(host_dst.get(), 0, 65536);
    std::atomic<int> cb_calls{0};
    bool cb_ok = false;
    prepared_io_slice dual{
      range{32768, 65536},
      host_buffer{host_dst.get()},
      device_buffer{static_cast<std::uint8_t*>(d_buf1), ::cuda::stream_ref{stream1}, 0}};
    dual.on_complete = std::make_shared<prepared_io_completion>(
      [&cb_calls, &cb_ok](std::span<cucascade::io::cache::cached_chunk* const>, bool ok) noexcept {
        cb_calls.fetch_add(1, std::memory_order_relaxed);
        cb_ok = ok;
      });
    std::vector<prepared_io_slice> slices;
    slices.push_back(std::move(dual));
    CHECK(cucascade::io::sync_wait(ctx->mixed_readv_async_io(*obj, std::move(slices))) == 65536);
    CHECK(cb_calls.load() == 1);
    CHECK(cb_ok);
    CHECK(holds_bytes(host_dst.get(), 32768, 65536));
    std::vector<std::uint8_t> v(65536);
    REQUIRE(cudaMemcpy(v.data(), d_buf1, 65536, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(holds_bytes(v.data(), 32768, 65536));
  }

  // Dual-target (`HOST + DEVICE`) slice with pageable host memory is rejected with
  // `std::invalid_argument` and leaves the destination device buffer untouched.
  {
    REQUIRE(cudaMemset(d_buf1, 0xCC, 65536) == cudaSuccess);
    std::vector<std::uint8_t> pageable_host(65536, 0);
    prepared_io_slice dual_pageable{
      range{32768, 65536},
      host_buffer{pageable_host.data()},
      device_buffer{static_cast<std::uint8_t*>(d_buf1), ::cuda::stream_ref{stream1}, 0}};
    std::vector<prepared_io_slice> slices;
    slices.push_back(std::move(dual_pageable));
    CHECK_THROWS_AS(cucascade::io::sync_wait(ctx->mixed_readv_async_io(*obj, std::move(slices))),
                    std::invalid_argument);
    std::vector<std::uint8_t> v(65536);
    REQUIRE(cudaMemcpy(v.data(), d_buf1, 65536, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(std::all_of(v.begin(), v.end(), [](std::uint8_t b) { return b == 0xCC; }));
  }

  // R07 / R05 / A-P0-2: capturing CUDA stream translates KvikIO CudaError to
  // cucascade::cuda_status_error (retaining a valid HOST chunk on H2D failure per R05),
  // while a HOST I/O failure (post-open truncation) completes the chunk with ok=false.
  {
    CHECK_THROWS_AS(
      kvikio_local_ioctx::create(
        {kvikio_local_ioctx::device_group{-1, {}, mr}}, 1, cfg, &rm->get_lifetime_domain()),
      std::invalid_argument);

    REQUIRE(cudaStreamBeginCapture(stream1, cudaStreamCaptureModeRelaxed) == cudaSuccess);
    bool got_cuda_error = false;
    try {
      std::ignore = cucascade::io::sync_wait(ctx->device_read_async_io(
        *obj, 0, 4096, static_cast<std::uint8_t*>(d_buf1), ::cuda::stream_ref{stream1}));
    } catch (cucascade::cuda_status_error const& e) {
      got_cuda_error = true;
      CHECK((e.error_code() == cudaErrorStreamCaptureUnsupported ||
             e.error_code() == cudaErrorStreamCaptureInvalidated));
    }
    cudaGraph_t graph = nullptr;
    std::ignore       = cudaStreamEndCapture(stream1, &graph);
    if (graph != nullptr) { std::ignore = cudaGraphDestroy(graph); }
    std::ignore = cudaGetLastError();
    CHECK(got_cuda_error);

    REQUIRE(cudaStreamBeginCapture(stream1, cudaStreamCaptureModeRelaxed) == cudaSuccess);
    std::size_t const chunk_sz = mr->get_block_size();
    void* raw_h0               = nullptr;
    REQUIRE(cudaHostAlloc(&raw_h0, chunk_sz, cudaHostAllocPortable) == cudaSuccess);
    std::unique_ptr<std::uint8_t, decltype(&cudaFreeHost)> h0{static_cast<std::uint8_t*>(raw_h0),
                                                              &cudaFreeHost};
    std::memset(h0.get(), 0, chunk_sz);
    cucascade::io::cache::cached_chunk c0{0};
    c0.data = h0.get();
    REQUIRE(c0.state.merge_fill(cucascade::io::cache::chunk_fill::whole()));
    std::atomic<int> ready_true{0};
    std::atomic<int> ready_false{0};
    prepared_io_slice frag_dual{
      range{0, 65536},
      host_buffer{std::vector<cucascade::io::cache::cached_chunk*>{&c0}},
      device_buffer{static_cast<std::uint8_t*>(d_buf1), ::cuda::stream_ref{stream1}, 0}};
    frag_dual.on_complete = std::make_shared<prepared_io_completion>(
      [&ready_true, &ready_false](std::span<cucascade::io::cache::cached_chunk* const> chunks,
                                  bool ok) noexcept {
        for (auto* ch : chunks) {
          if (ch != nullptr) { (ok ? ready_true : ready_false).fetch_add(1); }
        }
      });
    std::vector<prepared_io_slice> fail_slices;
    fail_slices.push_back(std::move(frag_dual));
    bool got_frag_cuda_error = false;
    try {
      std::ignore =
        cucascade::io::sync_wait(ctx->mixed_readv_async_io(*obj, std::move(fail_slices)));
    } catch (cucascade::cuda_status_error const&) {
      got_frag_cuda_error = true;
    }
    graph       = nullptr;
    std::ignore = cudaStreamEndCapture(stream1, &graph);
    if (graph != nullptr) { std::ignore = cudaGraphDestroy(graph); }
    std::ignore = cudaGetLastError();
    CHECK(got_frag_cuda_error);
    // R05: HOST read succeeded before H2D capture failure, so KvikIO drains the stream and
    // publishes the valid HOST chunk READY while failing the overall request with CudaError.
    CHECK(ready_true.load() == 1);
    CHECK(ready_false.load() == 0);
    CHECK(holds_bytes(h0.get(), 0, chunk_sz));

    // A-P0-2: when HOST I/O itself fails on a fragmented dual-target slice (post-open truncation),
    // KvikIO does not emit MemoryKind::HOST and finalize() must complete the chunk with ok=false.
    scratch_file const trunc_file{chunk_sz};
    auto trunc_obj = ctx->open_io_object(trunc_file.path);
    REQUIRE(::truncate(trunc_file.path.c_str(), 0) == 0);
    void* raw_th0 = nullptr;
    REQUIRE(cudaHostAlloc(&raw_th0, chunk_sz, cudaHostAllocPortable) == cudaSuccess);
    std::unique_ptr<std::uint8_t, decltype(&cudaFreeHost)> th0{static_cast<std::uint8_t*>(raw_th0),
                                                               &cudaFreeHost};
    std::memset(th0.get(), 0xCC, chunk_sz);
    cucascade::io::cache::cached_chunk tc0{0};
    tc0.data = th0.get();
    REQUIRE(tc0.state.merge_fill(cucascade::io::cache::chunk_fill::whole()));
    std::atomic<int> trunc_true{0};
    std::atomic<int> trunc_false{0};
    prepared_io_slice trunc_dual{
      range{0, 65536},
      host_buffer{std::vector<cucascade::io::cache::cached_chunk*>{&tc0}},
      device_buffer{static_cast<std::uint8_t*>(d_buf1), ::cuda::stream_ref{stream1}, 0}};
    trunc_dual.on_complete = std::make_shared<prepared_io_completion>(
      [&trunc_true, &trunc_false](std::span<cucascade::io::cache::cached_chunk* const> chunks,
                                  bool ok) noexcept {
        for (auto* ch : chunks) {
          if (ch != nullptr) { (ok ? trunc_true : trunc_false).fetch_add(1); }
        }
      });
    std::vector<prepared_io_slice> trunc_slices;
    trunc_slices.push_back(std::move(trunc_dual));
    CHECK_THROWS(
      cucascade::io::sync_wait(ctx->mixed_readv_async_io(*trunc_obj, std::move(trunc_slices))));
    CHECK(trunc_true.load() == 0);
    CHECK(trunc_false.load() == 1);
  }

  // R12: conservation equation across host, device, and dual-target reads.
  auto const snap = ctx->attribution_snapshot();
  CHECK(snap.demand_host_bytes > 0);
  CHECK(snap.demand_device_bytes > 0);
  CHECK(snap.dual_target_bytes == 65536);
  CHECK(snap.scan_backend_bytes() == snap.demand_host_bytes + snap.prefetch_bytes +
                                       snap.demand_device_bytes + snap.dual_target_bytes);

  REQUIRE(cudaFree(d_buf1) == cudaSuccess);
  REQUIRE(cudaFree(d_buf2) == cudaSuccess);
  REQUIRE(cudaStreamDestroy(stream1) == cudaSuccess);
  REQUIRE(cudaStreamDestroy(stream2) == cudaSuccess);

  ctx->shutdown();
}

TEST_CASE("kvikio_local_ioctx armed fs_cache pure-hit drop and zero-alloc cache teardown (R01/R02)",
          "[kvikio][uring][io][gpu]")
{
  using namespace std::chrono_literals;
  if (!has_cuda_gpu()) { SKIP("no CUDA GPU available"); }

  auto rm  = make_single_gpu_rm(/*portable_host=*/true);
  auto* mr = first_host_mr(*rm);
  cucascade::io::uring::config cfg{};
  std::vector<kvikio_local_ioctx::device_group> groups{{0, {}, mr}};
  auto ctx = kvikio_local_ioctx::create(groups, 1, cfg, &rm->get_lifetime_domain());
  ctx->start();

  cucascade::io::cache::config cache_cfg{};
  cache_cfg.mode = cucascade::io::cache::cache_mode::cucs;
  cache_cfg.apply_mode();
  ctx->initialize_cache(*rm, cache_cfg, nullptr);
  REQUIRE(ctx->uses_fs_cache());

  auto const bytes = ctx->cache()->chunk_size();
  scratch_file const file{bytes};
  auto obj = ctx->open_io_object(file.path);
  rmm::cuda_stream stream;
  rmm::device_buffer destination(bytes, stream);
  auto* dst = static_cast<std::uint8_t*>(destination.data());

  // A plain demand read never materialises a missing generation. Advise and fill one
  // chunk, then release the reader and its handle before testing last-owner teardown.
  {
    auto admission =
      std::make_shared<cucascade::io::column_admission>(cucascade::io::column_admission_config{
        .budget_bytes = bytes, .chunk_bytes = bytes, .min_chunk_bytes = 1});
    cucascade::io::advising_reader reader{ctx, obj, admission};
    REQUIRE(reader.device_read_async(0, bytes, dst, stream).get() == bytes);
  }
  REQUIRE(ctx->cache()->claimed_bytes() == bytes);
  auto const ledger = ctx->attribution_ledger();
  auto const filled = ledger->snapshot();
  REQUIRE(filled.dual_target_bytes == bytes);
  REQUIRE(filled.cache_hit_bytes == 0);

  SECTION("the cache waiter drops the last owner after a device hit")
  {
    // The fill can signal its future just before dropping its own context reference.
    auto const deadline = std::chrono::steady_clock::now() + 10s;
    while (ctx.use_count() != 1 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    REQUIRE(ctx.use_count() == 1);
    cucascade::io::uring::test_hooks::reset_kvikio_counters();

    // Keep H2D pending until the continuation owns the only reference.
    cucascade::test::stream_gate gate{stream.value()};
    gate.arm();
    REQUIRE(gate.wait_entered(5s));
    gate.release_after(5s);
    auto hit_sender = ctx->device_read_async(*obj, 0, bytes, dst, stream);
    std::weak_ptr<kvikio_local_ioctx> weak_ctx{ctx};
    std::promise<bool> done;
    auto finished = done.get_future();
    auto hit_op   = cucascade::test::start_sender(
      std::move(hit_sender) |
      stdexec::then([owner = std::move(ctx),
                     done  = std::move(done),
                     bytes,
                     caller = std::this_thread::get_id()](std::size_t n) mutable {
        bool const ok = (n == bytes) && (std::this_thread::get_id() != caller);
        owner.reset();
        done.set_value(ok);
        return n;
      }));
    REQUIRE_FALSE(hit_op.is_done());
    gate.release();
    REQUIRE(finished.wait_for(10s) == std::future_status::ready);
    CHECK(finished.get());
    CHECK(hit_op.wait_get(10s) == bytes);
    auto const destroy_deadline = std::chrono::steady_clock::now() + 10s;
    while (!weak_ctx.expired() && std::chrono::steady_clock::now() < destroy_deadline) {
      std::this_thread::sleep_for(1ms);
    }
    REQUIRE(weak_ctx.expired());
    auto const after = ledger->snapshot();
    CHECK(after.cache_hit_bytes == bytes);
    CHECK(after.scan_backend_bytes() == filled.scan_backend_bytes());
    CHECK(cucascade::io::uring::test_hooks::kvikio_deferred_destroy_count() == 1);

    obj.reset();
    rm.reset();
  }

  SECTION("cache source allocation rejection is attributed exactly once")
  {
    ctx->set_attribution_role(io_attribution_role::scan_kvikio);
    auto& role        = cucascade::io::global_attribution_ledger(ctx->attribution_role());
    auto const before = role.snapshot();
    std::uint8_t byte = 0xaa;
    for (bool device : {false, true}) {
      cucascade::test::detail::started_state<std::size_t, cucascade::io::bytes_sender> state;
      std::size_t failed;
      {
        cucascade::test::scoped_allocation_counter alloc;
        alloc.fail_from(1);
        state.connect_and_start(device ? ctx->device_read_async(*obj, 0, 1, dst, stream)
                                       : ctx->host_read_async(*obj, 0, 1, &byte));
        state.wait_done();
        failed = alloc.failed();
      }
      CHECK(failed > 0);
      CHECK(state.status == cucascade::test::sender_status::error);
      CHECK(state.completions == 1);
    }
    CHECK(byte == 0xaa);
    for (auto delta : {ledger->snapshot() - filled, role.snapshot() - before}) {
      CHECK(delta.error_count == 2);
      CHECK(delta.canceled_count == 0);
      CHECK(delta.scan_backend_bytes() == 0);
      CHECK(delta.cache_hit_bytes == 0);
    }
  }

  SECTION("caller stop before provider shutdown is not a shutdown rejection")
  {
    // Bypass the cache so the child transport, rather than a warm hit, owns the DMA.
    cucascade::test::stream_gate gate{stream.value()};
    gate.arm();
    REQUIRE(gate.wait_entered(5s));
    gate.release_after(5s);
    auto read =
      cucascade::test::start_sender(ctx->device_read_async_io(*obj, 0, bytes, dst, stream));
    read.request_stop();
    auto close =
      cucascade::test::start_sender(ctx->host_read_async(*obj, 0, 0, nullptr) |
                                    stdexec::then([&](std::size_t) { ctx->shutdown(); }));
    REQUIRE(close.outcome_for(10s).ok());
    gate.release();
    CHECK(read.outcome_for(10s).is_stopped());
    ctx->shutdown();
    auto const delta = ledger->snapshot() - filled;
    CHECK(delta.canceled_count == 0);
    CHECK(delta.error_count == 0);
  }

  SECTION("stop during a warm DMA waits for drain and suppresses success")
  {
    cucascade::test::stream_gate gate{stream.value()};
    gate.arm();
    REQUIRE(gate.wait_entered(5s));
    gate.release_after(5s);
    auto hit = cucascade::test::start_sender(ctx->device_read_async(*obj, 0, bytes, dst, stream));
    hit.request_stop();
    CHECK_FALSE(hit.is_done());
    gate.release();
    REQUIRE(hit.outcome_for(10s).is_stopped());
    auto const delta = ledger->snapshot() - filled;
    CHECK(delta.cache_hit_bytes == 0);
    CHECK(delta.canceled_count == 0);
    CHECK(delta.error_count == 0);
  }

  SECTION("reentrant provider shutdown rejects deferred warm starts")
  {
    std::uint8_t host = 0xaa;
    auto late         = ctx->host_read_async(*obj, 0, 1, &host);
    auto late_device  = ctx->device_read_async(*obj, 0, bytes, dst, stream);
    auto close =
      cucascade::test::start_sender(ctx->host_read_async(*obj, 0, 0, nullptr) |
                                    stdexec::then([&](std::size_t) { ctx->shutdown(); }));
    REQUIRE(close.outcome_for(10s).ok());
    CHECK(cucascade::test::start_sender(std::move(late)).outcome_for(10s).is_stopped());
    CHECK(cucascade::test::start_sender(std::move(late_device)).outcome_for(10s).is_stopped());
    CHECK(host == 0xaa);
    auto const delta = ledger->snapshot() - filled;
    CHECK(delta.cache_hit_bytes == 0);
    CHECK(delta.canceled_count == 2);
    CHECK(delta.error_count == 0);
    ctx->shutdown();
    cucascade::test::check_closed_read_accounting(*ctx, *obj);
  }

  SECTION("shutdown waits for a pure device hit outside the transport")
  {
    cucascade::test::stream_gate gate{stream.value()};
    gate.arm();
    REQUIRE(gate.wait_entered(5s));
    gate.release_after(5s);
    auto hit = cucascade::test::start_sender(ctx->device_read_async(*obj, 0, bytes, dst, stream));
    REQUIRE_FALSE(hit.is_done());
    auto closed = std::async(std::launch::async, [&] { ctx->shutdown(); });
    CHECK(closed.wait_for(100ms) == std::future_status::timeout);
    gate.release();
    REQUIRE(closed.wait_for(10s) == std::future_status::ready);
    CHECK(hit.is_done());
    CHECK(hit.wait_get(10s) == bytes);
  }

  SECTION("hot reads validate context ownership and shutdown before cache lookup")
  {
    std::vector<std::uint8_t> host(bytes);
    REQUIRE(ctx->host_read(*obj, 0, bytes, host.data()) == bytes);
    auto const warm = ledger->snapshot();
    REQUIRE(warm.cache_hit_bytes == bytes);
    {
      auto other = kvikio_local_ioctx::create(1, cfg, nullptr, &rm->get_lifetime_domain());
      other->start();
      auto foreign = other->open_io_object(file.path);
      REQUIRE(foreign->identity_cache_key() == obj->identity_cache_key());
      CHECK_THROWS_AS(ctx->host_read(*foreign, 0, bytes, host.data()), std::invalid_argument);
    }
    ctx->shutdown();
    CHECK_THROWS_AS(ctx->host_read(*obj, 0, bytes, host.data()), std::system_error);
    CHECK_THROWS_AS(
      cucascade::test::sync_wait_for(ctx->device_read_async(*obj, 0, bytes, dst, stream), 10s),
      std::system_error);
    auto const rejected = ledger->snapshot() - warm;
    CHECK(rejected.error_count == 1);
    CHECK(rejected.canceled_count == 2);
    CHECK(rejected.cache_hit_bytes == 0);
    CHECK(rejected.scan_backend_bytes() == 0);

    REQUIRE(ctx->uses_fs_cache());
    REQUIRE(ctx->cache()->claimed_bytes() == bytes);
    auto const free_before  = mr->get_free_blocks();
    std::size_t allocations = 0;
    {
      cucascade::test::scoped_allocation_counter allocs;
      allocs.fail_from(1);
      ctx->shutdown_cache();
      allocations = allocs.count();
    }
    CHECK(allocations == 0);
    CHECK(mr->get_free_blocks() == free_before + 1);
  }
}

TEST_CASE("kvikio_local_ioctx GPU factory binds and validates lifetime_domain ownership (B02)",
          "[kvikio][uring][io][gpu]")
{
  using namespace std::chrono_literals;
  if (!has_cuda_gpu()) { SKIP("no CUDA GPU available"); }

  cucascade::io::uring::config cfg{};

  SECTION("omitting domain on manager-owned staging_mr automatically binds to manager domain")
  {
    auto rm  = make_single_gpu_rm(/*portable_host=*/true);
    auto* mr = first_host_mr(*rm);
    REQUIRE(mr->get_lifetime_domain() == &rm->get_lifetime_domain());

    auto const fallback_before = cucascade::memory::lifetime_domain::fallback().active_borrows();
    std::vector<kvikio_local_ioctx::device_group> groups{{0, {}, mr}};

    // Pass domain = nullptr: must bind to rm->get_lifetime_domain(), never fallback().
    auto ctx = kvikio_local_ioctx::create(groups, 1, cfg, nullptr);
    ctx->start();
    CHECK(rm->get_lifetime_domain().active_borrows() == 1);
    CHECK(cucascade::memory::lifetime_domain::fallback().active_borrows() == fallback_before);

    // Trigger deferred self-destruction from a worker callback and immediately
    // destroy rm: ~memory_reservation_manager() must drain the reaper and wait
    // for borrowed staging blocks to return before tearing down mr.
    scratch_file const file{4096};
    auto obj = ctx->open_io_object(file.path);
    std::vector<std::uint8_t> buf(4096, 0);
    auto sender = ctx->host_read_async_io(*obj, 0, buf.size(), buf.data());
    std::promise<bool> cb_done;
    auto cb_fut = cb_done.get_future();
    auto op     = cucascade::test::start_sender(
      std::move(sender) |
      stdexec::then([owner = std::move(ctx), done = std::move(cb_done)](std::size_t n) mutable {
        bool const ok = (n == 4096);
        owner.reset();
        done.set_value(ok);
        return n;
      }));
    REQUIRE(cb_fut.wait_for(10s) == std::future_status::ready);
    CHECK(cb_fut.get());
    CHECK(op.wait_get(10s) == 4096);
    obj.reset();
    rm.reset();  // Must drain manager domain cleanly without UAF.
    CHECK(cucascade::memory::lifetime_domain::fallback().active_borrows() == fallback_before);
  }

  SECTION("host-only cache infers the domain and rejects device hits before copying")
  {
    auto rm      = make_single_gpu_rm(/*portable_host=*/true);
    auto* mr     = first_host_mr(*rm);
    auto& domain = rm->get_lifetime_domain();
    cucascade::memory::lifetime_domain foreign;
    CHECK_THROWS_AS(kvikio_local_ioctx::create(1, cfg, mr, &foreign), std::invalid_argument);
    auto ctx = kvikio_local_ioctx::create(1, cfg, mr);
    CHECK(domain.active_borrows() == 1);
    ctx->start();
    REQUIRE_FALSE(ctx->supports_device_read());
    cucascade::io::cache::config cache_cfg{};
    cache_cfg.mode = cucascade::io::cache::cache_mode::cucs;
    cache_cfg.apply_mode();
    ctx->initialize_cache(*rm, cache_cfg, nullptr);
    auto const bytes = ctx->cache()->chunk_size();
    scratch_file const file{2 * bytes};
    auto obj = ctx->open_io_object(file.path);
    std::vector<std::uint8_t> host(bytes);
    {
      auto admission =
        std::make_shared<cucascade::io::column_admission>(cucascade::io::column_admission_config{
          .budget_bytes = bytes, .chunk_bytes = bytes, .min_chunk_bytes = 1});
      cucascade::io::advising_reader reader{ctx, obj, admission};
      REQUIRE(reader.host_read(0, bytes, host.data()) == bytes);
    }
    REQUIRE(ctx->cache()->claimed_bytes() == bytes);
    rmm::cuda_stream stream;
    rmm::device_buffer out(2 * bytes, stream);
    auto* dst = static_cast<std::uint8_t*>(out.data());
    REQUIRE(cudaMemsetAsync(dst, 0xcc, out.size(), stream.value()) == cudaSuccess);
    for (auto length : {bytes, 2 * bytes}) {
      auto const before = ctx->attribution_snapshot();
      try {
        std::ignore =
          cucascade::io::sync_wait(ctx->device_read_async(*obj, 0, length, dst, stream));
        FAIL("expected ENOTSUP on a host-only context");
      } catch (std::system_error const& e) {
        CHECK(e.code() == std::errc::not_supported);
      }
      auto const delta = ctx->attribution_snapshot() - before;
      CHECK(delta.error_count == 1);
      CHECK(delta.cache_hit_bytes == 0);
      std::uint8_t first{};
      REQUIRE(cudaMemcpyAsync(&first, dst, 1, cudaMemcpyDeviceToHost, stream.value()) ==
              cudaSuccess);
      stream.synchronize();
      CHECK(first == 0xcc);
    }
  }

  SECTION("mismatched domain or fallback() is rejected for manager-owned staging_mr")
  {
    auto rm  = make_single_gpu_rm(/*portable_host=*/true);
    auto* mr = first_host_mr(*rm);
    std::vector<kvikio_local_ioctx::device_group> groups{{0, {}, mr}};

    cucascade::memory::lifetime_domain foreign_domain;
    CHECK_THROWS_AS(kvikio_local_ioctx::create(groups, 1, cfg, &foreign_domain),
                    std::invalid_argument);
    CHECK_THROWS_AS(
      kvikio_local_ioctx::create(groups, 1, cfg, &cucascade::memory::lifetime_domain::fallback()),
      std::invalid_argument);
  }

  SECTION("standalone unmanaged staging_mr rejects null/fallback and accepts explicit domain")
  {
    auto rm            = make_single_gpu_rm(/*portable_host=*/true);
    auto* managed_mr   = first_host_mr(*rm);
    auto upstream      = managed_mr->get_upstream_resource();
    auto const bs      = managed_mr->get_block_size();
    auto const blocks  = std::max<std::size_t>(64, ((128UL << 20) + bs - 1) / bs);
    auto const cap     = bs * blocks;
    auto standalone_mr = std::make_unique<cucascade::memory::fixed_size_host_memory_resource>(
      0, upstream, cap, cap, bs, blocks, 1);
    REQUIRE(standalone_mr->get_lifetime_domain() == nullptr);

    std::vector<kvikio_local_ioctx::device_group> groups{{0, {}, standalone_mr.get()}};
    CHECK_THROWS_AS(kvikio_local_ioctx::create(groups, 1, cfg, nullptr), std::invalid_argument);
    CHECK_THROWS_AS(
      kvikio_local_ioctx::create(groups, 1, cfg, &cucascade::memory::lifetime_domain::fallback()),
      std::invalid_argument);

    // Check ownership before KvikIO probes GPU 1, including on single-GPU hosts.
    auto const managed_free    = managed_mr->get_free_blocks();
    auto const standalone_free = standalone_mr->get_free_blocks();
    std::vector<kvikio_local_ioctx::device_group> mixed{{0, {}, managed_mr},
                                                        {1, {}, standalone_mr.get()}};
    for (int order = 0; order < 2; ++order) {
      CHECK_THROWS_AS(kvikio_local_ioctx::create(mixed, 1, cfg), std::invalid_argument);
      CHECK(rm->get_lifetime_domain().active_borrows() == 0);
      CHECK(managed_mr->get_free_blocks() == managed_free);
      CHECK(standalone_mr->get_free_blocks() == standalone_free);
      std::swap(mixed[0], mixed[1]);
    }

    // Explicit dedicated domain drained before standalone_mr destruction succeeds cleanly.
    cucascade::memory::lifetime_domain explicit_domain;
    {
      auto ctx = kvikio_local_ioctx::create(groups, 1, cfg, &explicit_domain);
      ctx->start();
      CHECK(explicit_domain.active_borrows() == 1);
      ctx->shutdown();
    }
    explicit_domain.drain_and_stop();
    CHECK(explicit_domain.active_borrows() == 0);
    standalone_mr.reset();
  }
}

TEST_CASE(
  "kvikio_local_ioctx B-19 sustained OOM, unstarted drop, and allocation budget (CE-1/CE-2)",
  "[kvikio][uring][io]")
{
  using namespace std::chrono_literals;
  if (cucascade::test::run_in_child("CUCASCADE_KVIKIO_LOCAL_B19_CHILD", 25s)) { return; }
  scratch_file const file{4096};

  SECTION(
    "closed rejection under fail_from(1) never aborts, delivers with 0 extra allocs, "
    "and preserves canceled attribution")
  {
    auto ctx = kvikio_local_ioctx::create(1, {}, nullptr, nullptr);
    ctx->start();
    auto obj = ctx->open_io_object(file.path);
    ctx->shutdown();

    cucascade::test::check_rejected_read(*ctx, *obj, true);
    cucascade::test::check_closed_read_accounting(*ctx, *obj);
  }

  SECTION("the KvikIO driver code survives a failure to allocate its translated message")
  {
    auto const original = cucascade::io::uring::test_hooks::illegal_address_exception();
    std::exception_ptr translated;
    std::size_t failed;
    {
      cucascade::test::scoped_allocation_counter alloc;
      alloc.fail_from(1);
      translated = cucascade::io::uring::test_hooks::translate_exception(original);
      failed     = alloc.failed();
    }
    CHECK(failed > 0);
    REQUIRE(translated);
    try {
      std::rethrow_exception(translated);
    } catch (cucascade::cuda_status_error const& err) {
      CHECK(err.error_code() == cudaErrorIllegalAddress);
    }
  }

  SECTION("staged fail_from(k) on normal 1-byte read across call and start never aborts")
  {
    auto ctx = kvikio_local_ioctx::create(1, {}, nullptr, nullptr);
    ctx->start();
    auto obj = ctx->open_io_object(file.path);

    cucascade::test::check_kvikio_read_allocations(*ctx, *obj, byte_at(0));
    ctx->shutdown();
  }

  SECTION("dropping unstarted sender and connected-but-unstarted op submits zero I/O (CE-2)")
  {
    auto ctx = kvikio_local_ioctx::create(1, {}, nullptr, nullptr);
    ctx->start();
    auto obj = ctx->open_io_object(file.path);

    for (bool const connect_before_drop : {false, true}) {
      std::uint8_t byte = 0xee;
      int cb_calls      = 0;
      bool cb_ok        = true;
      std::vector<prepared_io_slice> slices;
      slices.emplace_back(range{0, 1}, host_buffer{&byte}).on_complete =
        std::make_shared<prepared_io_completion>([&](auto, bool ok) noexcept {
          ++cb_calls;
          cb_ok = ok;
        });

      struct noop_recv {
        using receiver_concept = stdexec::receiver_t;
        int* calls;
        void set_value(std::size_t) && noexcept { ++(*calls); }
        void set_error(std::exception_ptr) && noexcept { ++(*calls); }
        void set_stopped() && noexcept { ++(*calls); }
      };
      int recv_calls = 0;
      {
        auto sender = ctx->mixed_readv_async_io(*obj, std::move(slices));
        if (connect_before_drop) {
          auto op = stdexec::connect(std::move(sender), noop_recv{&recv_calls});
          (void)op;
        }
      }
      CHECK(recv_calls == 0);
      CHECK(cb_calls == 1);
      CHECK_FALSE(cb_ok);
      CHECK(byte == 0xee);
    }
    ctx->shutdown();
  }
}

TEST_CASE(
  "kvikio_local_ioctx dynamic staging reclaims idle blocks, refills on demand, and hits cache",
  "[kvikio][uring][io][gpu]")
{
  using namespace std::chrono_literals;
  if (!has_cuda_gpu()) { SKIP("no CUDA GPU available"); }

  cucascade::io::uring::test_hooks::scoped_kvikio_staging_idle_timeout const idle_guard{50};
  cucascade::io::uring::test_hooks::reset_kvikio_counters();

  auto rm                = make_single_gpu_rm(/*portable_host=*/true);
  auto* mr               = first_host_mr(*rm);
  auto const block_bytes = mr->get_block_size();
  auto const free_before = mr->get_available_memory();
  cucascade::io::uring::config cfg{};

  // Duplicate device IDs in device groups are rejected.
  std::vector<kvikio_local_ioctx::device_group> dup_groups{{0, {}, mr}, {0, {}, mr}};
  CHECK_THROWS_AS(kvikio_local_ioctx::create(dup_groups, 1, cfg), std::invalid_argument);
  CHECK(mr->get_available_memory() == free_before);

  std::vector<kvikio_local_ioctx::device_group> groups{{0, {}, mr}};
  auto ctx = kvikio_local_ioctx::create(groups, 2, cfg, &rm->get_lifetime_domain());
  ctx->start();
  CHECK(ctx->host_staging_bytes() > 0);
  CHECK(mr->get_available_memory() == free_before - ctx->host_staging_bytes());

  auto const wait_reclaim = [&](std::chrono::seconds timeout) {
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
      if (ctx->host_staging_bytes() == 0 && mr->get_available_memory() == free_before) {
        return true;
      }
      std::this_thread::sleep_for(5ms);
    }
    return ctx->host_staging_bytes() == 0 && mr->get_available_memory() == free_before;
  };

  REQUIRE(wait_reclaim(5s));
  CHECK(cucascade::io::uring::test_hooks::kvikio_staging_return_calls() >= 1);

  auto const read_bytes = 2 * block_bytes;
  scratch_file const file{read_bytes};
  auto obj = ctx->open_io_object(file.path);
  rmm::cuda_stream stream;
  rmm::device_buffer dst(read_bytes, stream);

  auto const allocs_before_refill = cucascade::io::uring::test_hooks::kvikio_staging_alloc_calls();
  REQUIRE(cucascade::io::sync_wait(ctx->device_read_async_io(
            *obj, 0, read_bytes, static_cast<std::uint8_t*>(dst.data()), stream)) == read_bytes);
  stream.synchronize();
  std::vector<std::uint8_t> verify(read_bytes, 0);
  REQUIRE(cudaMemcpy(verify.data(), dst.data(), read_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(holds_bytes(verify.data(), 0, read_bytes));
  CHECK(cucascade::io::uring::test_hooks::kvikio_staging_alloc_calls() > allocs_before_refill);

  // Subsequent single-block read on a warm 1-reactor context hits cache with zero upstream calls.
  ctx->shutdown();
  obj.reset();
  ctx.reset();
  CHECK(mr->get_available_memory() == free_before);

  {
    cucascade::io::uring::test_hooks::scoped_kvikio_staging_idle_timeout const long_idle{60000};
    auto warm_ctx = kvikio_local_ioctx::create(groups, 1, cfg, &rm->get_lifetime_domain());
    warm_ctx->start();
    auto warm_obj          = warm_ctx->open_io_object(file.path);
    auto const allocs_warm = cucascade::io::uring::test_hooks::kvikio_staging_alloc_calls();
    REQUIRE(cucascade::io::sync_wait(warm_ctx->device_read_async_io(
              *warm_obj, 0, block_bytes, static_cast<std::uint8_t*>(dst.data()), stream)) ==
            block_bytes);
    stream.synchronize();
    CHECK(cucascade::io::uring::test_hooks::kvikio_staging_alloc_calls() == allocs_warm);
    REQUIRE(warm_ctx->host_staging_bytes() > 0);
    REQUIRE(warm_ctx->reclaim_idle_staging());
    auto const deadline = std::chrono::steady_clock::now() + 3s;
    while (warm_ctx->staging_stats().pressure_reclaim_events == 0 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(5ms);
    }
    CHECK(warm_ctx->host_staging_bytes() == 0);
    auto const st = warm_ctx->staging_stats();
    CHECK(st.held_bytes == 0);
    CHECK(st.peak_held_bytes > 0);
    CHECK(st.pressure_reclaim_events >= 1);
    CHECK(st.reclaimed_bytes > 0);
    warm_ctx->shutdown();
  }
  CHECK(mr->get_available_memory() == free_before);
}
