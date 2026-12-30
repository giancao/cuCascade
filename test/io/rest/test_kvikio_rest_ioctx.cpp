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

#include "loopback_range_server.hpp"
#include "utils/cuda_test_utils.hpp"
#include "utils/test_memory_resources.hpp"

#include <cucascade/cuda/stream.hpp>
#include <cucascade/io/advising_reader.hpp>
#include <cucascade/io/cache/config.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/config.hpp>
#include <cucascade/io/datasource_factory.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/object_store_config.hpp>
#include <cucascade/io/rest/config.hpp>
#include <cucascade/io/rest/footer_types.hpp>
#include <cucascade/io/rest/kvikio_rest_ioctx.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/lifetime_domain.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>

#include <catch2/catch_all.hpp>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using cucascade::io::io_attribution_role;
using cucascade::io::io_config;
using cucascade::io::io_context_registry;
using cucascade::io::io_context_type;
using cucascade::io::io_priority;
using cucascade::io::io_provider_type;
using cucascade::io::not_implemented_error;
using cucascade::io::object_changed_error;
using cucascade::io::object_store_config;
using cucascade::io::open_hint;
using cucascade::io::slice;
using cucascade::io::rest::footer_resolve_result;
using cucascade::io::rest::kvikio_rest_ioctx;
using cucascade::test::key_response_script;
using cucascade::test::listed_object;
using cucascade::test::loopback_range_server;
using cucascade::test::loopback_tls;
using cucascade::test::range_fault_policy;
using cucascade::test::scripted_response;
namespace tls = cucascade::io::tls;
namespace pki = cucascade::test::tls;
using namespace std::chrono_literals;

[[nodiscard]] std::uint8_t byte_at(std::size_t off) noexcept
{
  return static_cast<std::uint8_t>((off * 2654435761ULL) >> 11);
}

[[nodiscard]] std::vector<std::uint8_t> make_payload(std::size_t bytes)
{
  std::vector<std::uint8_t> out(bytes);
  for (std::size_t i = 0; i < bytes; ++i) {
    out[i] = byte_at(i);
  }
  return out;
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

[[nodiscard]] object_store_config make_os_config(
  std::string endpoint,
  object_store_config::signing_mode mode = object_store_config::signing_mode::presigned)
{
  object_store_config os{};
  os.endpoint        = std::move(endpoint);
  os.region          = "us-east-1";
  os.access_key      = "AKIAIOSFODNN7EXAMPLE";
  os.secret_key      = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";
  os.s3_signing_mode = mode;
  return os;
}

[[nodiscard]] cucascade::io::rest::config make_fast_rest_config()
{
  cucascade::io::rest::config cfg{};
  cfg.pin_to_irq_cpus     = false;
  cfg.max_connections     = 8;
  cfg.queue_depth         = 64;
  cfg.connect_timeout     = 5000ms;
  cfg.request_timeout_s   = 10;
  cfg.retry_backoff_base  = 10ms;
  cfg.retry_jitter        = 5ms;
  cfg.max_retry_attempts  = 2;
  cfg.footer_probe_bytes  = 4096;
  return cfg;
}

[[nodiscard]] std::unique_ptr<cucascade::memory::memory_reservation_manager> make_single_gpu_rm(
  std::size_t host_capacity = std::size_t{256} << 20)
{
  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(std::size_t{1} << 30)
    .set_reservation_fraction_per_gpu(0.75)
    .set_gpu_memory_resource_factory(cucascade::test::make_shared_current_device_resource)
    .set_per_numa_region_capacity(host_capacity)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(1.0)
    .set_host_portability(true);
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

TEST_CASE("kvikio_rest_ioctx host-only reads, open hints, warmup, and lifecycle contracts",
          "[kvikio][rest][io]")
{
  REQUIRE(cucascade::io::kvikio_available());

  constexpr std::size_t obj_bytes = (256UL << 10) + 333;
  range_fault_policy fault{};
  fault.successful_head_etag = "\"strong-etag-v1\"";
  fault.successful_get_etag  = "\"strong-etag-v1\"";
  loopback_range_server server{make_payload(obj_bytes), fault};

  cucascade::memory::lifetime_domain domain;
  auto cfg = make_fast_rest_config();
  auto os  = make_os_config(server.endpoint(), object_store_config::signing_mode::presigned);

  auto ctx = kvikio_rest_ioctx::create(2, cfg, os, nullptr, &domain);
  ctx->set_attribution_role(io_attribution_role::scan_kvikio);

  // Lazy start contract: parked context holds 0 staging and rejects I/O until start().
  CHECK(ctx->type() == io_context_type::restful);
  CHECK(ctx->supports("s3://bucket/a.parquet"));
  CHECK(ctx->supports("http://127.0.0.1/a.parquet"));
  CHECK_FALSE(ctx->supports("/tmp/local.parquet"));
  CHECK(ctx->supports_vector_host_read());
  CHECK(ctx->prefers_bulk_io());
  CHECK_FALSE(ctx->supports_device_read());
  CHECK_FALSE(ctx->supports_host_to_device_read());
  CHECK_FALSE(ctx->supports_device_range_read());
  CHECK_FALSE(ctx->supports_write());
  CHECK_FALSE(ctx->supports_device_write());
  CHECK(ctx->host_staging_bytes() == 0);
  CHECK(kvikio_rest_ioctx::planned_host_staging_bytes(2, cfg, nullptr) == 0);
  CHECK_THROWS_AS(ctx->open_io_object("s3://bucket/a.parquet"), std::logic_error);

  // Warmup before start is a silent no-op.
  ctx->warmup("s3://bucket");

  ctx->start();
  ctx->start();  // idempotent
  CHECK(ctx->host_staging_bytes() == 0);

  // Plain HEAD open + strong ETag identity.
  auto obj = ctx->open_io_object("s3://bucket/file.parquet");
  REQUIRE(obj != nullptr);
  CHECK(obj->size() == obj_bytes);
  CHECK(obj->validation_tag() == "\"strong-etag-v1\"");
  CHECK(obj->validation_tag_is_strong());
  CHECK(obj->identity().kind == cucascade::io::identity_kind::object_tag);
  CHECK(server.head_count() == 1);

  // Known-size open costs zero HEAD requests.
  auto obj_known = ctx->open_io_object("s3://bucket/file.parquet", obj_bytes);
  REQUIRE(obj_known != nullptr);
  CHECK(obj_known->size() == obj_bytes);
  CHECK(server.head_count() == 1);

  // Footer probe open captures trailing window and serves tail reads with zero extra GETs.
  auto const gets_before_probe = server.get_count();
  auto obj_probe = ctx->open_io_object("s3://bucket/probed.parquet", open_hint::parquet_footer_probe);
  REQUIRE(obj_probe != nullptr);
  CHECK(obj_probe->size() == obj_bytes);
  CHECK(obj_probe->retained_bytes() == cfg.footer_probe_bytes);
  CHECK(obj_probe->host_read_is_local(obj_bytes - 1024, 1024));
  CHECK(server.get_count() == gets_before_probe + 1);

  std::vector<std::uint8_t> tail(1024, 0);
  REQUIRE(ctx->host_read(*obj_probe, obj_bytes - 1024, 1024, tail.data()) == 1024);
  CHECK(holds_bytes(tail.data(), obj_bytes - 1024, 1024));
  CHECK(server.get_count() == gets_before_probe + 1);  // served locally from stash

  // Synchronous + vectored async host reads + attribution conservation.
  auto const before_attr = ctx->attribution_snapshot();
  std::vector<std::uint8_t> h1(16384, 0);
  REQUIRE(ctx->host_read(*obj, 123, h1.size(), h1.data()) == h1.size());
  CHECK(holds_bytes(h1.data(), 123, h1.size()));

  std::vector<std::uint8_t> h2(8192, 0);
  std::vector<std::uint8_t> h3(12288, 0);
  std::vector<slice> slices{
    slice{4096, h2.size(), h2.data()},
    slice{100000, h3.size(), h3.data()},
  };
  REQUIRE(ctx->host_readv_async_io(*obj, slices, io_priority::high).get() == h2.size() + h3.size());
  CHECK(holds_bytes(h2.data(), 4096, h2.size()));
  CHECK(holds_bytes(h3.data(), 100000, h3.size()));

  auto const delta = ctx->attribution_snapshot() - before_attr;
  CHECK(delta.demand_host_bytes == h1.size() + h2.size() + h3.size());
  CHECK(delta.scan_backend_bytes() == h1.size() + h2.size() + h3.size());

  // Device read on a 0-GPU host-only context fails with ENOTSUP.
  std::uint8_t dummy = 0;
  try {
    std::ignore =
      ctx->device_read_async(*obj, 0, 64, &dummy, ::cuda::stream_ref{cudaStream_t{nullptr}}).get();
    FAIL("expected ENOTSUP on device read for host-only kvikio_rest_ioctx");
  } catch (std::system_error const& e) {
    CHECK(e.code() == std::errc::not_supported);
  }

  // Read-only write contract.
  CHECK_THROWS_AS(ctx->open_io_object_for_write("s3://bucket/w.parquet"), not_implemented_error);

  // Stats snapshot reflects completed requests.
  auto const st = ctx->stats();
  CHECK(st.heads >= 1);
  CHECK(st.gets >= 1);
  CHECK(st.get_bytes > 0);

  // Shutdown contract: post-shutdown calls fail with operation_canceled and start() throws.
  ctx->shutdown();
  CHECK_THROWS_AS(ctx->start(), std::logic_error);
  try {
    std::ignore = ctx->open_io_object("s3://bucket/after_close.parquet");
    FAIL("expected operation_canceled after shutdown");
  } catch (std::system_error const& e) {
    CHECK(e.code() == std::errc::operation_canceled);
  }
  try {
    std::ignore = ctx->host_read(*obj, 0, 64, h1.data());
    FAIL("expected operation_canceled on host_read after shutdown");
  } catch (std::system_error const& e) {
    CHECK(e.code() == std::errc::operation_canceled);
  }

  // Foreign io_object must still throw std::invalid_argument even after shutdown.
  auto ctx2 = kvikio_rest_ioctx::create(1, cfg, os, nullptr, &domain);
  ctx2->start();
  auto obj2 = ctx2->open_io_object("s3://bucket/file.parquet", obj_bytes);
  CHECK_THROWS_AS(ctx->host_read_io(*obj2, 0, 0, h1.data()), std::invalid_argument);
  CHECK_THROWS_AS(std::move(ctx->mixed_readv_async_io(*obj2, {})).get(), std::invalid_argument);
  CHECK_THROWS_AS(ctx2->host_read_io(*obj, 0, 0, h1.data()), std::invalid_argument);
  CHECK_THROWS_AS(std::move(ctx2->mixed_readv_async_io(*obj, {})).get(), std::invalid_argument);
  ctx2->shutdown();
}

TEST_CASE("kvikio_rest_ioctx polymorphic control plane: LIST and resolve_footer_objects",
          "[kvikio][rest][io]")
{
  constexpr std::size_t obj_bytes = 65536;
  range_fault_policy fault{};
  fault.successful_get_etag  = "\"etag-list-1\"";
  fault.successful_head_etag = "\"etag-list-1\"";
  std::vector<listed_object> listed{
    listed_object{"dir/a.parquet", obj_bytes},
    listed_object{"dir/b.parquet", obj_bytes},
    listed_object{"dir/c.parquet", obj_bytes},
  };
  loopback_range_server server{make_payload(obj_bytes), fault, listed};

  cucascade::memory::lifetime_domain domain;
  auto cfg = make_fast_rest_config();
  cfg.footer_probe_bytes = 4096;
  auto os  = make_os_config(server.endpoint(), object_store_config::signing_mode::header);

  std::shared_ptr<cucascade::io::ioctx> base_ctx =
    kvikio_rest_ioctx::create(2, cfg, os, nullptr, &domain);
  base_ctx->start();

  // Polymorphic ioctx control plane (no downcast to rest_ioctx / kvikio_rest_ioctx).
  CHECK(base_ctx->list_max_matches() == cfg.list_max_matches);

  auto const entries = base_ctx->list_objects("test-bucket", "dir/");
  REQUIRE(entries.size() == 3);
  CHECK(entries[0].key == "dir/a.parquet");
  CHECK(entries[1].key == "dir/b.parquet");
  CHECK(entries[2].key == "dir/c.parquet");

  std::size_t paged_seen = 0;
  base_ctx->list_objects_paged(
    "test-bucket",
    "dir/",
    10,
    [&](cucascade::io::rest::s3::list_objects_v2_page const& page) {
      paged_seen += page.entries.size();
      return true;
    });
  CHECK(paged_seen == 3);

  std::vector<std::string> paths{
    "s3://test-bucket/dir/a.parquet",
    "s3://test-bucket/dir/b.parquet",
    "s3://test-bucket/dir/c.parquet",
  };
  std::size_t delivered = 0;
  base_ctx->resolve_footer_objects(paths, [&](footer_resolve_result res) {
    REQUIRE(res.error == nullptr);
    REQUIRE(res.object != nullptr);
    CHECK(res.object->size() == obj_bytes);
    CHECK(res.object->retained_bytes() == 0);  // stashless long-lived handle
    REQUIRE(res.footer != nullptr);
    CHECK(res.footer->size() == cfg.footer_probe_bytes);
    CHECK(res.window_lo == obj_bytes - cfg.footer_probe_bytes);
    CHECK(holds_bytes(res.footer->data(), res.window_lo, res.footer->size()));
    CHECK(base_ctx->footer_stash_reserved_bytes() > 0);
    // Dropping res.footer immediately releases the KvikIO stash-budget lease.
    res.footer.reset();
    ++delivered;
  });
  CHECK(delivered == paths.size());
  CHECK(base_ctx->footer_stash_reserved_bytes() == 0);
  CHECK(base_ctx->footer_stash_reserved_peak_bytes() >= cfg.footer_probe_bytes);

  base_ctx->shutdown();
}

TEST_CASE("kvikio_rest_ioctx translates 412 ObjectChangedError and isolates weak ETags",
          "[kvikio][rest][io]")
{
  constexpr std::size_t obj_bytes = 32768;
  std::unordered_map<std::string, key_response_script> scripts;
  // Strong ETag at HEAD, then 412 Precondition Failed on the subsequent GET.
  scripts["changed.parquet"] = key_response_script{
    .gets  = {scripted_response{.status = 412, .etag = "\"v2\""}},
    .heads = {scripted_response{.status = 0, .etag = "\"v1\""}},
  };
  // Weak ETag at HEAD -> per-open cache isolation.
  scripts["weak.parquet"] = key_response_script{
    .gets  = {},
    .heads = {scripted_response{.status = 0, .etag = "W/\"weak-1\""}},
  };

  loopback_range_server server{make_payload(obj_bytes), range_fault_policy{}, {}, scripts};

  cucascade::memory::lifetime_domain domain;
  auto cfg = make_fast_rest_config();
  auto os  = make_os_config(server.endpoint());
  auto ctx = kvikio_rest_ioctx::create(1, cfg, os, nullptr, &domain);
  ctx->start();

  auto changed_obj = ctx->open_io_object("s3://bucket/changed.parquet");
  CHECK(changed_obj->validation_tag_is_strong());
  CHECK(changed_obj->validation_tag() == "\"v1\"");

  std::vector<std::uint8_t> buf(4096, 0);
  try {
    std::ignore = ctx->host_read(*changed_obj, 0, buf.size(), buf.data());
    FAIL("expected cucascade::io::object_changed_error on 412");
  } catch (object_changed_error const& e) {
    CHECK(e.object_path() == "s3://bucket/changed.parquet");
    CHECK(e.expected_tag() == "\"v1\"");
  }

  auto weak_a = ctx->open_io_object("s3://bucket/weak.parquet");
  auto weak_b = ctx->open_io_object("s3://bucket/weak.parquet");
  CHECK_FALSE(weak_a->validation_tag_is_strong());
  CHECK(weak_a->raw_file_cache_id() != weak_b->raw_file_cache_id());

  ctx->shutdown();
}

TEST_CASE("kvikio_rest_ioctx HTTPS end-to-end with test PKI CA verification", "[kvikio][rest][io]")
{
  constexpr std::size_t obj_bytes = 65536;
  auto const& bundle              = pki::default_pki();
  loopback_range_server server{
    make_payload(obj_bytes), range_fault_policy{}, {}, {}, loopback_tls{.enabled = true}};

  cucascade::memory::lifetime_domain domain;
  auto cfg         = make_fast_rest_config();
  cfg.tls.ca_blob  = bundle.ca.cert_pem;
  cfg.tls.verify   = true;
  auto os          = make_os_config(server.endpoint());

  auto ctx = kvikio_rest_ioctx::create(1, cfg, os, nullptr, &domain);
  ctx->start();

  auto obj = ctx->open_io_object("s3://bucket/tls.parquet");
  std::vector<std::uint8_t> dst(obj_bytes, 0);
  REQUIRE(ctx->host_read(*obj, 0, dst.size(), dst.data()) == obj_bytes);
  CHECK(holds_bytes(dst.data(), 0, obj_bytes));
  ctx->shutdown();
}

TEST_CASE("kvikio_rest_ioctx GPU staging lifecycle, fs_cache, contention warning, and factory",
          "[kvikio][rest][io][gpu]")
{
  if (!has_cuda_gpu()) { SKIP("no CUDA GPU available"); }

  auto rm                  = make_single_gpu_rm(std::size_t{64} << 20);
  auto* host_mr            = first_host_mr(*rm);
  std::size_t const block_bytes = host_mr->get_block_size();
  std::size_t const obj_bytes   = 6 * block_bytes;
  range_fault_policy fault{};
  fault.successful_head_etag = "\"gpu-etag-1\"";
  fault.successful_get_etag  = "\"gpu-etag-1\"";
  loopback_range_server server{make_payload(obj_bytes), fault};
  auto const free_before = host_mr->get_available_memory();

  // 1. Lazy staging borrow + exact planned_host_staging_bytes + staging contention warning.
  struct captured_logs {
    std::mutex mtx;
    std::vector<std::string> warnings;
  };
  auto logs       = std::make_shared<captured_logs>();
  auto prev_level = cucascade::log::get_min_level();
  cucascade::log::set_sink(
    cucascade::log::make_sink([logs](cucascade::log::record const& rec) {
      if (rec.lvl >= cucascade::log::level::warn) {
        std::lock_guard lock(logs->mtx);
        logs->warnings.emplace_back(rec.message);
      }
    }),
    cucascade::log::level::warn);
  struct log_guard {
    cucascade::log::level prev;
    ~log_guard()
    {
      cucascade::log::clear_sink();
      cucascade::log::set_min_level(prev);
    }
  } reset_log{prev_level};

  {
    auto cfg                 = make_fast_rest_config();
    cfg.staging_budget_bytes = block_bytes;  // deliberately tiny: 1 block per reactor to force wait
    cfg.min_segment_bytes    = block_bytes;
    cfg.max_segment_bytes    = block_bytes;
    cfg.max_connections      = 8;
    auto os                  = make_os_config(server.endpoint());

    std::size_t const planned =
      kvikio_rest_ioctx::planned_host_staging_bytes(1, cfg, host_mr);
    REQUIRE(planned == block_bytes);

    auto ctx = kvikio_rest_ioctx::create(1, cfg, os, host_mr, &rm->get_lifetime_domain());
    ctx->set_attribution_role(io_attribution_role::scan_kvikio);
    CHECK(ctx->host_staging_bytes() == 0);
    CHECK(host_mr->get_available_memory() == free_before);

    ctx->start();
    CHECK(ctx->host_staging_bytes() == planned);
    CHECK(host_mr->get_available_memory() == free_before - planned);

    auto obj = ctx->open_io_object("s3://bucket/gpu.parquet");
    void* d_buf = nullptr;
    REQUIRE(cudaMalloc(&d_buf, obj_bytes) == cudaSuccess);
    struct cuda_free_guard {
      void* p;
      ~cuda_free_guard()
      {
        if (p != nullptr) { std::ignore = cudaFree(p); }
      }
    } d_guard{d_buf};

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
    struct stream_guard {
      cudaStream_t s;
      ~stream_guard()
      {
        if (s != nullptr) { std::ignore = cudaStreamDestroy(s); }
      }
    } s_guard{stream};

    // Single contiguous pure-device read larger than 1 staging block expands into multiple
    // physical GET segments in staging_wait, exercising staging reuse & staging_waits.
    auto const before_attr = ctx->attribution_snapshot();
    REQUIRE(ctx
              ->device_read_async_io(
                *obj, 0, obj_bytes, static_cast<std::uint8_t*>(d_buf), ::cuda::stream_ref{stream})
              .get() == obj_bytes);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    std::vector<std::uint8_t> host_verify(obj_bytes, 0);
    REQUIRE(cudaMemcpy(host_verify.data(), d_buf, obj_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(holds_bytes(host_verify.data(), 0, obj_bytes));

    auto const delta = ctx->attribution_snapshot() - before_attr;
    CHECK(delta.demand_device_bytes == obj_bytes);
    CHECK(delta.scan_backend_bytes() == obj_bytes);

    auto const st = ctx->stats();
    CHECK(st.h2d_copies >= 6);
    CHECK(st.staging_waits > 0);

    // Multi-slice device_readv_async_io also works cleanly on the same context.
    std::vector<slice> dev_slices{
      slice{0, block_bytes / 2, static_cast<std::uint8_t*>(d_buf)},
      slice{block_bytes, block_bytes / 2, static_cast<std::uint8_t*>(d_buf) + block_bytes / 2},
    };
    REQUIRE(ctx->device_readv_async_io(*obj, dev_slices, ::cuda::stream_ref{stream}).get() ==
            block_bytes);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(cudaMemcpy(host_verify.data(), d_buf, block_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    CHECK(holds_bytes(host_verify.data(), 0, block_bytes / 2));
    CHECK(holds_bytes(host_verify.data() + block_bytes / 2, block_bytes, block_bytes / 2));

    ctx->shutdown();
  }

  // Every borrowed staging block must be returned when kvikio_rest_ioctx is destroyed.
  CHECK(host_mr->get_available_memory() == free_before);

  // Verify the staging contention warning fired once with actionable guidance.
  {
    std::lock_guard lock(logs->mtx);
    auto const count =
      std::count_if(logs->warnings.begin(), logs->warnings.end(), [](std::string const& m) {
        return m.find("staging_budget_bytes") != std::string::npos &&
               m.find("staging wait") != std::string::npos;
      });
    CHECK(count == 1);
  }

  // 2. Unified io_context_registry / make_rest_ioctx_factory wiring + dual-target fs_cache
  //    fill and cross-open strong-ETag cache hit path.
  {
    io_config io_cfg{};
    io_cfg.provider                  = io_provider_type::kvikio;
    io_cfg.rest_n_reactors           = 1;
    io_cfg.rest                      = make_fast_rest_config();
    io_cfg.rest.staging_budget_bytes = 2 * block_bytes;
    io_cfg.object_store              = make_os_config(server.endpoint());

    io_context_registry reg{io_cfg, *rm};
    auto ctx = reg.make_ioctx(io_context_type::restful);
    REQUIRE(ctx != nullptr);
    CHECK(ctx->attribution_role() == io_attribution_role::scan_kvikio);
    CHECK(dynamic_cast<kvikio_rest_ioctx*>(ctx.get()) != nullptr);

    ctx->start();
    cucascade::io::cache::config cache_cfg{};
    cache_cfg.mode     = cucascade::io::cache::cache_mode::cucs;
    cache_cfg.eviction = cucascade::io::cache::eviction_policy::lru;
    cache_cfg.apply_mode();
    ctx->initialize_cache(*rm, cache_cfg, nullptr);
    REQUIRE(ctx->uses_fs_cache());

    void* d_cache = nullptr;
    REQUIRE(cudaMalloc(&d_cache, block_bytes) == cudaSuccess);
    struct cuda_free_guard {
      void* p;
      ~cuda_free_guard()
      {
        if (p != nullptr) { std::ignore = cudaFree(p); }
      }
    } d_guard{d_cache};
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
    struct stream_guard {
      cudaStream_t s;
      ~stream_guard()
      {
        if (s != nullptr) { std::ignore = cudaStreamDestroy(s); }
      }
    } s_guard{stream};

    auto obj1      = ctx->open_io_object("s3://bucket/cached.parquet");
    auto admission = std::make_shared<cucascade::io::column_admission>(
      cucascade::io::column_admission_config{
        .budget_bytes = 4 * block_bytes, .chunk_bytes = block_bytes, .min_chunk_bytes = 1});

    auto const gets_before = server.get_count();
    {
      cucascade::io::advising_reader reader{ctx, obj1, admission};
      REQUIRE(reader
                .device_read_async(
                  0, block_bytes, static_cast<std::uint8_t*>(d_cache), ::cuda::stream_ref{stream})
                .get() == block_bytes);
      REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    }
    std::vector<std::uint8_t> first(block_bytes, 0);
    REQUIRE(cudaMemcpy(first.data(), d_cache, block_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(holds_bytes(first.data(), 0, block_bytes));

    auto const gets_after_fill = server.get_count();
    CHECK(gets_after_fill > gets_before);
    auto const after_fill = ctx->attribution_snapshot();
    CHECK(after_fill.dual_target_bytes == block_bytes);
    CHECK(after_fill.scan_backend_bytes() == block_bytes);

    // Re-open the same strong-ETag object and read through fs_cache: zero extra network GETs!
    auto obj2 = ctx->open_io_object("s3://bucket/cached.parquet");
    CHECK(obj2->identity_cache_key() == obj1->identity_cache_key());
    std::vector<std::uint8_t> second(block_bytes, 0);
    REQUIRE(ctx->host_read(*obj2, 0, block_bytes, second.data()) == block_bytes);
    CHECK(holds_bytes(second.data(), 0, block_bytes));
    CHECK(server.get_count() == gets_after_fill);
    CHECK(ctx->attribution_snapshot().cache_hit_bytes == block_bytes);

    ctx->shutdown_cache();
    ctx->shutdown();
  }

  // 3. Native provider wiring keeps scan_native role.
  {
    io_config io_cfg{};
    io_cfg.provider        = io_provider_type::native;
    io_cfg.rest_n_reactors = 1;
    io_cfg.rest            = make_fast_rest_config();
    io_cfg.object_store    = make_os_config(server.endpoint());

    io_context_registry reg{io_cfg, *rm};
    auto ctx = reg.make_ioctx(io_context_type::restful);
    REQUIRE(ctx != nullptr);
    CHECK(ctx->attribution_role() == io_attribution_role::scan_native);
    CHECK(dynamic_cast<kvikio_rest_ioctx*>(ctx.get()) == nullptr);
  }
}
