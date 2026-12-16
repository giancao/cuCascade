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

#include "utils/test_memory_resources.hpp"

#include <cucascade/error.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/cache/types.hpp>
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

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <latch>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace {

using cucascade::io::device_buffer;
using cucascade::io::host_buffer;
using cucascade::io::io_attribution_role;
using cucascade::io::io_config;
using cucascade::io::io_priority;
using cucascade::io::local_read_provider_type;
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
  REQUIRE(cucascade::io::kvikio_local_reads_available());

  constexpr std::size_t bytes = (2UL << 20) + 123;
  scratch_file const file{bytes};

  cucascade::io::uring::config cfg{};
  auto ctx = kvikio_local_ioctx::create(2, cfg, nullptr, nullptr);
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

  std::vector<std::uint8_t> buf(bytes, 0);
  CHECK(ctx->host_read(*obj, 13, bytes - 13, buf.data()) == bytes - 13);
  CHECK(holds_bytes(buf.data(), 13, bytes - 13));
  CHECK(ctx->host_read(*obj, bytes - 10, 50, buf.data()) == 10);
  CHECK(holds_bytes(buf.data(), bytes - 10, 10));
  CHECK(ctx->host_read(*obj, bytes + 10, 64, buf.data()) == 0);

  std::vector<std::uint8_t> async_buf(65536, 0);
  CHECK(std::move(ctx->host_read_async(*obj, 4096, 65536, async_buf.data())).get() == 65536);
  CHECK(holds_bytes(async_buf.data(), 4096, 65536));

  // R08: explicit read-only contract.
  CHECK_THROWS_AS(ctx->open_io_object_for_write(file.path), not_implemented_error);
  CHECK_THROWS_AS(ctx->host_write(*obj, 0, 16, async_buf.data()), not_implemented_error);
  CHECK_THROWS_AS(std::move(ctx->host_write_async(*obj, 0, 16, async_buf.data())).get(),
                  not_implemented_error);
  CHECK_THROWS_AS(ctx->flush(*obj), not_implemented_error);
  CHECK_THROWS_AS(std::move(ctx->flush_async(*obj)).get(), not_implemented_error);

  // R09: 0-GPU host-only context rejects device read with ENOTSUP.
  std::uint8_t dummy = 0;
  try {
    std::ignore = std::move(ctx->device_read_async_io(
                              *obj, 0, 64, &dummy, ::cuda::stream_ref{cudaStream_t{nullptr}}))
                    .get();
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
  CHECK(snap.error_count == 1);

  ctx->shutdown();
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
    std::ignore = std::move(ctx->host_read_async_io(*obj, 0, buf.size(), buf.data())).get();
    FAIL("expected operation_canceled on post-shutdown host_read_async_io");
  } catch (std::system_error const& e) {
    CHECK(e.code() == std::errc::operation_canceled);
  }
}

TEST_CASE("kvikio_local_ioctx defers worker/inline self-destruction without deadlocking (R01/R02)",
          "[kvikio][uring][io]")
{
  scratch_file const file{1UL << 20};
  kvikio_local_ioctx::test_hooks::reset_counters();

  {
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
      ctx = kvikio_local_ioctx::create(groups, 1, cfg, dom);
      CHECK(ctx->host_staging_bytes() > 0);
    } else {
      ctx = kvikio_local_ioctx::create(1, cfg, nullptr, dom);
    }
    ctx->start();

    auto obj = ctx->open_io_object(file.path);
    std::vector<std::uint8_t> buf(65536, 0);
    std::latch done{1};
    bool ok = false;

    auto fut = ctx->host_read_async_io(*obj, 4096, buf.size(), buf.data());
    // Move the SOLE shared_ptr to ctx into the inline callback so it drops on the
    // KvikIO worker thread!
    std::move(fut).install_callback([captured_ctx = std::move(ctx), &done, &ok](
                                      cucascade::exec::try_t<std::size_t>&& res) mutable noexcept {
      ok = res.has_value() && res.value() == 65536;
      captured_ctx.reset();
      done.count_down();
    });

    REQUIRE(ctx == nullptr);
    done.wait();
    CHECK(ok);
    CHECK(holds_bytes(buf.data(), 4096, buf.size()));
    CHECK(kvikio_local_ioctx::test_hooks::deferred_destroy_count() >= 1);

    // Destroying rm here must wait for deferred teardown and staging block return (R02).
    rm.reset();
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

  // Pure device reads on null stream, cudaStreamPerThread, and named non-blocking stream.
  {
    CHECK(std::move(ctx->device_read_async_io(*obj,
                                              4096,
                                              65536,
                                              static_cast<std::uint8_t*>(d_buf1),
                                              ::cuda::stream_ref{cudaStream_t{nullptr}}))
            .get() == 65536);
    std::vector<std::uint8_t> verify(65536);
    REQUIRE(cudaMemcpy(verify.data(), d_buf1, 65536, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(holds_bytes(verify.data(), 4096, 65536));

    CHECK(std::move(ctx->device_read_async_io(*obj,
                                              8192,
                                              65536,
                                              static_cast<std::uint8_t*>(d_buf1),
                                              ::cuda::stream_ref{cudaStreamPerThread}))
            .get() == 65536);
    REQUIRE(cudaMemcpy(verify.data(), d_buf1, 65536, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(holds_bytes(verify.data(), 8192, 65536));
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

    CHECK(std::move(ctx->mixed_readv_async_io(*obj, std::move(slices))).get() ==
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
    std::vector<std::uint8_t> host_dst(65536, 0);
    std::atomic<int> cb_calls{0};
    bool cb_ok = false;
    prepared_io_slice dual{
      range{32768, 65536},
      host_buffer{host_dst.data()},
      device_buffer{static_cast<std::uint8_t*>(d_buf1), ::cuda::stream_ref{stream1}, 0}};
    dual.on_complete = std::make_shared<prepared_io_completion>(
      [&cb_calls, &cb_ok](std::span<cucascade::io::cache::cached_chunk* const>, bool ok) noexcept {
        cb_calls.fetch_add(1, std::memory_order_relaxed);
        cb_ok = ok;
      });
    std::vector<prepared_io_slice> slices;
    slices.push_back(std::move(dual));
    CHECK(std::move(ctx->mixed_readv_async_io(*obj, std::move(slices))).get() == 65536);
    CHECK(cb_calls.load() == 1);
    CHECK(cb_ok);
    CHECK(holds_bytes(host_dst.data(), 32768, 65536));
    std::vector<std::uint8_t> v(65536);
    REQUIRE(cudaMemcpy(v.data(), d_buf1, 65536, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(holds_bytes(v.data(), 32768, 65536));
  }

  // R07: capturing CUDA stream translates KvikIO CudaError to cucascade::cuda_status_error.
  {
    REQUIRE(cudaStreamBeginCapture(stream1, cudaStreamCaptureModeRelaxed) == cudaSuccess);
    bool got_cuda_error = false;
    try {
      std::ignore =
        std::move(ctx->device_read_async_io(
                    *obj, 0, 4096, static_cast<std::uint8_t*>(d_buf1), ::cuda::stream_ref{stream1}))
          .get();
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
