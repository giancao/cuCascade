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

// End-to-end local read-path tests for kvikio_local_ioctx + fs_cache + datasource.

#include "cache_test_fixture.hpp"
#include "utils/cuda_test_utils.hpp"
#include "utils/sender_test_helpers.hpp"

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/cudf/disk_io_context.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/config.hpp>
#include <cucascade/io/datasource_factory.hpp>
#include <cucascade/io/io_attribution.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/uring/kvikio_local_ioctx.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using cucascade::io::datasource;
using cucascade::io::io_attribution_role;
using cucascade::io::io_provider_type;
using cucascade::test::advise;
using cucascade::test::identity_cache_config;

namespace {

[[nodiscard]] std::uint8_t byte_at(std::size_t offset) noexcept
{
  return static_cast<std::uint8_t>((offset * 2654435761ULL) >> 11);
}

[[nodiscard]] bool holds_file_bytes(std::uint8_t const* data, std::size_t offset, std::size_t size)
{
  for (std::size_t i = 0; i < size; ++i) {
    if (data[i] != byte_at(offset + i)) { return false; }
  }
  return true;
}

class scratch_file {
 public:
  explicit scratch_file(std::size_t bytes, std::optional<char> constant_fill = std::nullopt)
    : _path((std::filesystem::temp_directory_path() /
             ("cucascade_kvikio_cudf_" + std::to_string(::getpid()) + "_" +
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
    std::filesystem::remove(_path + ".new", ec);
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

[[nodiscard]] std::unique_ptr<cucascade::memory::memory_reservation_manager>
portable_identity_memory(double host_reservation_fraction = 1.0,
                         std::size_t host_capacity        = std::size_t{256} << 20)
{
  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(std::size_t{2} << 30)
    .set_reservation_fraction_per_gpu(0.75)
    .set_gpu_memory_resource_factory(cucascade::test::make_shared_current_device_resource)
    .set_per_numa_region_capacity(host_capacity)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(host_reservation_fraction)
    .set_host_portability(true);
  return std::make_unique<cucascade::memory::memory_reservation_manager>(builder.build());
}

struct kvikio_factory_fixture {
  explicit kvikio_factory_fixture(bool with_cache,
                                  io_provider_type provider = io_provider_type::kvikio)
    : memory(portable_identity_memory())
  {
    cucascade::io::io_config config;
    config.provider         = provider;
    config.uring_n_reactors = 2;
    context                 = cucascade::io::make_uring_ioctx_factory(*memory)(config);
    REQUIRE(context != nullptr);
    context->start();
    if (with_cache) {
      context->initialize_cache(*memory, identity_cache_config(), nullptr);
      REQUIRE(context->uses_fs_cache());
    }
  }
  ~kvikio_factory_fixture()
  {
    if (context != nullptr) {
      context->shutdown_cache();
      context->shutdown();
    }
  }
  kvikio_factory_fixture(kvikio_factory_fixture const&)            = delete;
  kvikio_factory_fixture& operator=(kvikio_factory_fixture const&) = delete;

  std::unique_ptr<cucascade::memory::memory_reservation_manager> memory;
  std::shared_ptr<cucascade::io::ioctx> context;
};

}  // namespace

TEST_CASE("kvikio local provider serves both host and device reads via factory (R10/R12)",
          "[kvikio][uring][cudf]")
{
  constexpr std::size_t bytes = (3UL << 20) + 123;
  scratch_file const file{bytes};
  kvikio_factory_fixture fixture{/*with_cache=*/false, io_provider_type::kvikio};
  auto& context = *fixture.context;
  CHECK(context.attribution_role() == io_attribution_role::scan_kvikio);

  auto const object = context.open_io_object(file.path());
  std::vector<std::uint8_t> host(bytes);
  CHECK(context.host_read(*object, 5, bytes - 5, host.data()) == bytes - 5);
  CHECK(holds_file_bytes(host.data(), 5, bytes - 5));

  void* device = nullptr;
  REQUIRE(cudaMalloc(&device, 131072) == cudaSuccess);
  auto const stream = ::cuda::stream_ref{cudaStream_t{nullptr}};
  CHECK(cucascade::io::sync_wait(context.device_read_async_io(
          *object, 8192, 131072, static_cast<std::uint8_t*>(device), stream)) == 131072);
  std::vector<std::uint8_t> back(131072);
  REQUIRE(cudaMemcpy(back.data(), device, back.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(holds_file_bytes(back.data(), 8192, 131072));
  REQUIRE(cudaFree(device) == cudaSuccess);

  auto const snap = context.attribution_snapshot();
  CHECK(snap.demand_host_bytes == bytes - 5);
  CHECK(snap.demand_device_bytes == 131072);
  CHECK(snap.scan_backend_bytes() == (bytes - 5) + 131072);
}

TEST_CASE("kvikio local provider dual-target fs_cache fill, reuse, and identity invalidation",
          "[kvikio][uring][cache][cudf]")
{
  kvikio_factory_fixture fixture{/*with_cache=*/true, io_provider_type::kvikio};
  auto& cache      = *fixture.context->cache();
  auto const chunk = cache.chunk_size();
  // Span > 2 chunks with unaligned head & tail to exercise merged multi-chunk dual-target
  // slices with strict device_range subrange and EOF capacity.
  auto const bytes = 2 * chunk + 12345;
  scratch_file const file{bytes};

  // 1. Demand device read with prepared chunks triggers dual-target HOST+DEVICE fill!
  auto obj1 = fixture.context->open_io_object(file.path());
  datasource ds1{fixture.context, obj1};
  advise(ds1, bytes);

  std::size_t const req_off  = 333;
  std::size_t const req_size = bytes - req_off;
  void* d_out                = nullptr;
  REQUIRE(cudaMalloc(&d_out, req_size) == cudaSuccess);
  auto fut = ds1.device_read_async(req_off,
                                   req_size,
                                   static_cast<std::uint8_t*>(d_out),
                                   ::cuda::stream_ref{cudaStream_t{nullptr}});
  REQUIRE(fut.get() == req_size);

  std::vector<std::uint8_t> verify(req_size);
  REQUIRE(cudaMemcpy(verify.data(), d_out, req_size, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(holds_file_bytes(verify.data(), req_off, req_size));

  auto const after_fill = fixture.context->attribution_snapshot();
  CHECK(after_fill.dual_target_bytes == req_size);
  CHECK(after_fill.dual_target_merged_slices >= 1);
  CHECK(after_fill.dual_target_strict_subrange_slices >= 1);
  CHECK(after_fill.cache_hit_bytes == 0);
  CHECK(cache.claimed_bytes() > 0);

  // 2. Re-open unchanged path: strong identity hits fs_cache with 0 new backend bytes!
  auto obj2 = fixture.context->open_io_object(file.path());
  datasource ds2{fixture.context, obj2};
  auto fut2 = ds2.device_read_async(req_off,
                                    req_size,
                                    static_cast<std::uint8_t*>(d_out),
                                    ::cuda::stream_ref{cudaStream_t{nullptr}});
  REQUIRE(fut2.get() == req_size);
  REQUIRE(cudaMemcpy(verify.data(), d_out, req_size, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(holds_file_bytes(verify.data(), req_off, req_size));

  auto const after_hit = fixture.context->attribution_snapshot();
  CHECK(after_hit.scan_backend_bytes() == after_fill.scan_backend_bytes());
  CHECK(after_hit.cache_hit_bytes == req_size);

  // 3. Atomic file replacement: new open sees new bytes, old open still reads original inode!
  {
    std::string const tmp = file.path() + ".new";
    std::vector<char> replacement(bytes, 'Z');
    std::ofstream out(tmp, std::ios::binary);
    out.write(replacement.data(), static_cast<std::streamsize>(replacement.size()));
    out.close();
    REQUIRE(out);
    std::filesystem::rename(tmp, file.path());
  }

  auto obj3 = fixture.context->open_io_object(file.path());
  CHECK(obj3->identity_cache_key() != obj1->identity_cache_key());
  std::vector<std::uint8_t> new_host(4096, 0);
  CHECK(fixture.context->host_read(*obj3, 0, 4096, new_host.data()) == 4096);
  CHECK(std::ranges::all_of(new_host,
                            [](std::uint8_t b) { return b == static_cast<std::uint8_t>('Z'); }));

  std::vector<std::uint8_t> old_host(4096, 0);
  CHECK(fixture.context->host_read_io(*obj1, 0, 4096, old_host.data()) == 4096);
  CHECK(holds_file_bytes(old_host.data(), 0, 4096));

  REQUIRE(cudaFree(d_out) == cudaSuccess);
}

TEST_CASE("mixed hit and miss count one failed cache copy even if the backend succeeds",
          "[kvikio][uring][cache][cudf]")
{
  bool const fail_backend = GENERATE(false, true);
  kvikio_factory_fixture fixture{true};
  auto& cache      = *fixture.context->cache();
  auto const chunk = cache.chunk_size();
  scratch_file const file{2 * chunk};
  auto obj = fixture.context->open_io_object(file.path());
  datasource reader{fixture.context, obj};
  advise(reader, chunk);
  rmm::cuda_stream stream;
  rmm::device_buffer out(2 * chunk, stream);
  auto* dst = static_cast<std::uint8_t*>(out.data());
  REQUIRE(reader.device_read_async(0, chunk, dst, stream).get() == chunk);
  auto const before = fixture.context->attribution_snapshot();
  REQUIRE(before.dual_target_bytes == chunk);
  auto const role   = fixture.context->attribution_role();
  auto const global = cucascade::io::global_attribution_snapshot(role);

  // Reject only the copy of the warm first chunk. The second uses KvikIO.
  int device;
  REQUIRE(cudaGetDevice(&device) == cudaSuccess);
  cucascade::io::cache::fs_cache_test_access::detach_copy_lane(cache, stream.value(), device);
  if (fail_backend) { std::filesystem::resize_file(file.path(), chunk); }
  CHECK_THROWS(
    cucascade::io::sync_wait(fixture.context->device_read_async(*obj, 0, 2 * chunk, dst, stream)));
  auto const delta = fixture.context->attribution_snapshot() - before;
  CHECK(delta.cache_hit_bytes == 0);
  CHECK(delta.scan_backend_bytes() == (fail_backend ? 0 : chunk));
  CHECK(delta.error_count == 1);
  CHECK((cucascade::io::global_attribution_snapshot(role) - global).error_count == 1);
}

TEST_CASE("kvikio local provider file truncated after open fails cache fill cleanly",
          "[kvikio][uring][cache][cudf]")
{
  auto fixture     = std::make_unique<kvikio_factory_fixture>(true, io_provider_type::kvikio);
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
  CHECK_THROWS(reader->host_read(chunk, chunk, data.data()));

  REQUIRE(cucascade::io::sync_wait(
            fixture->context->host_read_async_io(*object, 0, chunk / 2, data.data())) == chunk / 2);
  CHECK(holds_file_bytes(data.data(), 0, chunk / 2));

  reader.reset();
  fixture.reset();
}

TEST_CASE("native dual-target telemetry symmetry and DISK spill isolation alongside kvikio",
          "[kvikio][uring][cache][cudf]")
{
  // A-P2-2: native provider also counts dual_target_strict_subrange_slices symmetrically.
  {
    kvikio_factory_fixture native_fix{/*with_cache=*/true, io_provider_type::native};
    auto const chunk = native_fix.context->cache()->chunk_size();
    auto const bytes = 2 * chunk + 12345;
    scratch_file const file{bytes};

    auto obj = native_fix.context->open_io_object(file.path());
    datasource ds{native_fix.context, obj};
    advise(ds, bytes);

    std::size_t const req_off  = 333;
    std::size_t const req_size = bytes - req_off;
    void* d_out                = nullptr;
    REQUIRE(cudaMalloc(&d_out, req_size) == cudaSuccess);
    REQUIRE(ds.device_read_async(req_off,
                                 req_size,
                                 static_cast<std::uint8_t*>(d_out),
                                 ::cuda::stream_ref{cudaStream_t{nullptr}})
              .get() == req_size);
    REQUIRE(cudaFree(d_out) == cudaSuccess);

    auto const snap = native_fix.context->attribution_snapshot();
    CHECK(snap.dual_target_bytes == req_size);
    CHECK(snap.dual_target_merged_slices >= 1);
    CHECK(snap.dual_target_strict_subrange_slices >= 1);
  }

  // B-P2-5 & A-P1-5: DISK spill context stays native writable uring_ioctx with disk_spill role
  // and attributes host_read_uncached alongside a kvikio scan context.
  {
    kvikio_factory_fixture kv_fix{/*with_cache=*/false, io_provider_type::kvikio};
    auto disk_ctx = cucascade::make_disk_io_context();
    REQUIRE(disk_ctx != nullptr);
    CHECK(disk_ctx->supports_write());
    CHECK(disk_ctx->attribution_role() == io_attribution_role::disk_spill);
    CHECK(kv_fix.context->attribution_role() == io_attribution_role::scan_kvikio);
    CHECK_FALSE(kv_fix.context->supports_write());

    scratch_file const spill_file{4096};
    auto spill_obj = disk_ctx->open_io_object(spill_file.path());
    std::vector<std::uint8_t> hdr(128, 0);
    REQUIRE(disk_ctx->host_read_uncached(*spill_obj, 0, hdr.size(), hdr.data()) == hdr.size());
    CHECK(holds_file_bytes(hdr.data(), 0, hdr.size()));

    auto const disk_snap = disk_ctx->attribution_snapshot();
    CHECK(disk_snap.disk_spill_read_bytes == hdr.size());
    CHECK(disk_snap.host_read_io_calls == 1);
    CHECK(disk_snap.host_read_io_bytes == hdr.size());
    disk_ctx->shutdown();
  }
}

TEST_CASE("fs_cache default streams hold pins and future until event completion (B01)",
          "[kvikio][uring][cache][cudf]")
{
  using namespace std::chrono_literals;
  auto fixture     = std::make_unique<kvikio_factory_fixture>(true, io_provider_type::kvikio);
  auto& cache      = *fixture->context->cache();
  auto const chunk = cache.chunk_size();
  scratch_file const file{chunk};
  auto obj = fixture->context->open_io_object(file.path());

  rmm::cuda_stream setup_stream;
  rmm::device_buffer out(chunk, setup_stream);
  auto* dst = static_cast<std::uint8_t*>(out.data());
  {
    datasource reader{fixture->context, obj};
    advise(reader, chunk);
    REQUIRE(reader.device_read_async(0, chunk, dst, setup_stream).get() == chunk);
  }
  REQUIRE(cudaMemsetAsync(dst, 0xCC, chunk, setup_stream.value()) == cudaSuccess);
  setup_stream.synchronize();

  auto const chunks =
    cucascade::io::cache::fs_cache_test_access::materialised_chunks(cache, *obj, 0, chunk);
  REQUIRE(chunks.size() == 1);

  // PTDS varies by thread and legacy varies by CUDA context. Both must
  // retire by their own event, even if the calling translation unit uses PTDS.
  auto const stream = GENERATE(cudaStreamPerThread, cudaStreamLegacy);
  using access      = cucascade::io::cache::fs_cache_test_access;
  struct reset_override {
    cucascade::io::cache::fs_cache& cache;
    ~reset_override() { access::set_event_query_override(cache, cudaSuccess); }
  } reset{cache};
  access::set_event_query_override(cache, cudaErrorInvalidValue);
  cucascade::test::stream_gate gate{stream};
  gate.arm();
  gate.release_after(5s);
  REQUIRE(gate.wait_entered(5s));
  auto op = cucascade::test::start_sender(
    fixture->context->device_read_async(*obj, 0, chunk, dst, ::cuda::stream_ref{stream}));
  std::this_thread::sleep_for(150ms);
  CHECK_FALSE(op.is_done());
  CHECK(chunks[0]->state.get_pin_count() >= 1);

  // A callback lane keyed only by the sentinel would retire at this point.
  // No event query has yet proved completion to the cache.
  gate.release();
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  std::this_thread::sleep_for(50ms);
  CHECK_FALSE(op.is_done());
  CHECK(chunks[0]->state.get_pin_count() >= 1);
  access::set_event_query_override(cache, cudaSuccess);
  REQUIRE(op.wait_get(5s) == chunk);
  CHECK(chunks[0]->state.get_pin_count() == 0);
  std::vector<std::uint8_t> verify(chunk, 0);
  REQUIRE(cudaMemcpy(verify.data(), dst, chunk, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(holds_file_bytes(verify.data(), 0, chunk));
}
