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

#include "io/cache/controlled_reactor.hpp"
#include "io/uring/kvikio_test_hooks.hpp"
#include "log/log_test_utils.hpp"
#include "loopback_range_server.hpp"
#include "utils/allocation_counter.hpp"
#include "utils/child_test_runner.hpp"
#include "utils/cuda_test_utils.hpp"
#include "utils/hardware_requirements.hpp"
#include "utils/kvikio_allocation_checks.hpp"
#include "utils/sender_test_helpers.hpp"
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

#include <cuda_runtime.h>

#include <catch2/catch_all.hpp>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <semaphore>
#include <span>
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

// Only create() wires the owning domain and deferred deleter.
template <typename T>
concept bypasses_factory = requires(cucascade::io::rest::config const& cfg) {
  T({}, 1, cfg, {}, nullptr, 0, nullptr, false);
};
static_assert(!bypasses_factory<kvikio_rest_ioctx>);

[[nodiscard]] std::uint8_t byte_at(std::size_t off) noexcept
{
  return static_cast<std::uint8_t>(((off * 2654435761ULL) >> 11) ^ (off >> 19));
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
  cfg.pin_to_irq_cpus    = false;
  cfg.max_connections    = 8;
  cfg.queue_depth        = 64;
  cfg.connect_timeout    = 5000ms;
  cfg.request_timeout_s  = 10;
  cfg.retry_backoff_base = 10ms;
  cfg.retry_jitter       = 5ms;
  cfg.max_retry_attempts = 2;
  cfg.footer_probe_bytes = 4096;
  return cfg;
}

[[nodiscard]] std::unique_ptr<cucascade::memory::memory_reservation_manager> make_single_gpu_rm(
  std::size_t host_capacity   = std::size_t{256} << 20,
  bool portable               = true,
  double reservation_fraction = 1.0)
{
  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(std::size_t{1} << 30)
    .set_reservation_fraction_per_gpu(0.75)
    .set_gpu_memory_resource_factory(cucascade::test::make_shared_current_device_resource)
    .set_per_numa_region_capacity(host_capacity)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(reservation_fraction)
    .set_host_portability(portable);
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
  auto obj_probe =
    ctx->open_io_object("s3://bucket/probed.parquet", open_hint::parquet_footer_probe);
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
  REQUIRE(cucascade::io::sync_wait(ctx->host_readv_async_io(*obj, slices, io_priority::high)) ==
          h2.size() + h3.size());
  CHECK(holds_bytes(h2.data(), 4096, h2.size()));
  CHECK(holds_bytes(h3.data(), 100000, h3.size()));

  auto const delta = ctx->attribution_snapshot() - before_attr;
  CHECK(delta.demand_host_bytes == h1.size() + h2.size() + h3.size());
  CHECK(delta.scan_backend_bytes() == h1.size() + h2.size() + h3.size());

  // Device read on a 0-GPU host-only context fails with ENOTSUP.
  std::uint8_t dummy = 0;
  try {
    std::ignore = cucascade::io::sync_wait(
      ctx->device_read_async(*obj, 0, 64, &dummy, ::cuda::stream_ref{cudaStream_t{nullptr}}));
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
  CHECK_THROWS_AS(cucascade::io::sync_wait(ctx->mixed_readv_async_io(*obj2, {})),
                  std::invalid_argument);
  CHECK_THROWS_AS(ctx2->host_read_io(*obj, 0, 0, h1.data()), std::invalid_argument);
  CHECK_THROWS_AS(cucascade::io::sync_wait(ctx2->mixed_readv_async_io(*obj, {})),
                  std::invalid_argument);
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
  auto cfg               = make_fast_rest_config();
  cfg.footer_probe_bytes = 4096;
  auto os = make_os_config(server.endpoint(), object_store_config::signing_mode::header);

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
    "test-bucket", "dir/", 10, [&](cucascade::io::rest::s3::list_objects_v2_page const& page) {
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

  // Fail the last allocation before the first callback (the wrapper for the footer lease).
  auto resolve = [&](std::size_t fail_at) {
    std::size_t first  = 0;
    std::size_t count  = 0;
    std::size_t errors = 0;
    {
      cucascade::test::scoped_allocation_counter alloc;
      alloc.fail_at(fail_at);
      base_ctx->resolve_footer_objects(paths, [&](footer_resolve_result res) {
        if (count++ == 0) { first = alloc.count(); }
        if (res.error) {
          ++errors;
          CHECK_FALSE(res.object);
          CHECK_FALSE(res.footer);
          CHECK_THROWS_AS(std::rethrow_exception(res.error), std::bad_alloc);
        }
      });
    }
    CHECK(count == paths.size());
    CHECK(errors == (fail_at ? 1 : 0));
    CHECK(base_ctx->footer_stash_reserved_bytes() == 0);
    return first;
  };
  auto const lease_alloc = resolve(0);
  REQUIRE(lease_alloc > 0);
  resolve(lease_alloc);
  base_ctx->shutdown();
}

TEST_CASE("kvikio callbacks can request shutdown without waiting on themselves",
          "[kvikio][rest][io]")
{
  if (cucascade::test::run_in_child("CUCASCADE_KVIKIO_REENTRY_CHILD", 25s)) { return; }
  loopback_range_server server{make_payload(8192), {}, {listed_object{"key", 8192}}};
  cucascade::memory::lifetime_domain domain;
  auto const os = make_os_config(server.endpoint());
  auto start    = [&] {
    auto ctx = kvikio_rest_ioctx::create(1, make_fast_rest_config(), os, nullptr, &domain);
    ctx->start();
    return ctx;
  };
  auto ctx          = start();
  auto obj          = ctx->open_io_object("s3://bucket/key", 8192);
  std::size_t calls = 0;
  ctx->list_objects_paged("bucket", "", 1, [&](auto const&) {
    ++calls;
    ctx->shutdown();
    return false;
  });
  CHECK(calls == 1);
  ctx->shutdown();

  std::uint8_t byte{};
  std::vector<cucascade::io::prepared_io_slice> slices;
  bool succeeded = true;
  // After the final callback even the error/value result must be delivered without allocating
  // (keep `alloc` alive through `sync_wait` consumption, CE-4).
  auto submit = [&](std::size_t offset, cucascade::test::scoped_allocation_counter& alloc) {
    auto& slice =
      slices.emplace_back(cucascade::io::range{offset, 1}, cucascade::io::host_buffer{&byte});
    slice.on_complete =
      std::make_shared<cucascade::io::prepared_io_completion>([&](auto, bool ok) noexcept {
        ++calls;
        succeeded = ok;
        ctx->shutdown();
        alloc.fail_from(alloc.count() + 1);
      });
    return ctx->mixed_readv_async_io(*obj, std::move(slices));
  };
  auto const canceled = ctx->attribution_snapshot().canceled_count;
  {
    cucascade::test::scoped_allocation_counter alloc;
    auto sender = submit(0, alloc);
    bool threw  = false;
    try {
      std::ignore = cucascade::io::sync_wait(std::move(sender));
    } catch (std::system_error const&) {
      threw = true;
    }
    alloc.fail_from(0);
    CHECK(threw);
  }
  CHECK(ctx->attribution_snapshot().canceled_count == canceled + 1);
  CHECK(calls == 2);
  CHECK_FALSE(succeeded);

  ctx = start();
  obj = ctx->open_io_object("s3://bucket/key", 8192);
  slices.clear();
  {
    cucascade::test::scoped_allocation_counter alloc;
    auto sender     = submit(8192, alloc);
    auto const read = cucascade::io::sync_wait(std::move(sender));
    alloc.fail_from(0);
    CHECK(read == 0);
  }
  CHECK(calls == 3);
  CHECK_FALSE(succeeded);
  ctx->shutdown();

  ctx = start();
  std::vector<std::string> paths{"s3://bucket/key"};
  cucascade::io::rest::shared_byte_span lease;
  ctx->resolve_footer_objects(paths, [&](footer_resolve_result result) {
    ++calls;
    lease = std::move(result.footer);
    ctx->shutdown();
    ctx.reset();
  });
  CHECK(calls == 4);
  ctx = start();
  try {
    ctx->list_objects_paged("bucket", "", 1, [&](auto const&) -> bool {
      ctx->shutdown();
      throw std::out_of_range("list sink");
    });
    FAIL("expected the original sink exception");
  } catch (std::out_of_range const& e) {
    CHECK(std::string_view{e.what()} == "list sink");
  }
  ctx->shutdown();

  ctx = start();
  paths.emplace_back("s3://bucket/second");
  std::array<int, 2> seen{};
  try {
    ctx->resolve_footer_objects(paths, [&](footer_resolve_result result) {
      ++seen.at(result.index);
      ctx->shutdown();
      throw std::out_of_range(calls++ == 4 ? "first result" : "sibling");
    });
    FAIL("expected the first callback exception");
  } catch (std::out_of_range const& e) {
    CHECK(std::string_view{e.what()} == "first result");
  }
  CHECK(seen == std::array<int, 2>{1, 1});
  ctx->shutdown();
  CHECK(ctx->footer_stash_reserved_bytes() == 0);
  ctx.reset();
  domain.drain_and_stop();
  REQUIRE(lease);
  CHECK(holds_bytes(lease->data(), 4096, lease->size()));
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

  auto const url = server.endpoint() + "/bucket/changed.parquet?X-Amz-Signature=sentinel";
  auto direct    = ctx->open_io_object(url);
  try {
    std::ignore = ctx->host_read(*direct, 0, buf.size(), buf.data());
    FAIL("expected object_changed_error for the signed URL");
  } catch (object_changed_error const& e) {
    CHECK(e.object_path() == url);
    CHECK(std::string_view{e.what()}.find("sentinel") == std::string_view::npos);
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
  auto cfg        = make_fast_rest_config();
  cfg.tls.ca_blob = bundle.ca.cert_pem;
  cfg.tls.verify  = true;
  auto os         = make_os_config(server.endpoint());

  auto ctx = kvikio_rest_ioctx::create(1, cfg, os, nullptr, &domain);
  ctx->start();

  auto obj = ctx->open_io_object("s3://bucket/tls.parquet");
  std::vector<std::uint8_t> dst(obj_bytes, 0);
  REQUIRE(ctx->host_read(*obj, 0, dst.size(), dst.data()) == obj_bytes);
  CHECK(holds_bytes(dst.data(), 0, obj_bytes));
  ctx->shutdown();

  // object_store_config::ca_bundle_path overrides cfg.tls.ca_file (matches rest_ioctx factory).
  auto const ca_path = std::filesystem::temp_directory_path() /
                       ("cucascade_kvikio_ca_" + std::to_string(::getpid()) + ".pem");
  struct file_cleanup {
    std::filesystem::path p;
    ~file_cleanup()
    {
      std::error_code ec;
      std::filesystem::remove(p, ec);
    }
  } cleanup{ca_path};
  {
    std::ofstream out(ca_path);
    REQUIRE(out);
    out << bundle.ca.cert_pem;
  }
  auto override_cfg          = make_fast_rest_config();
  override_cfg.tls.ca_file   = "/nonexistent/cucascade_stale_ca.pem";
  override_cfg.tls.verify    = true;
  auto override_os           = make_os_config(server.endpoint());
  override_os.ca_bundle_path = ca_path.string();
  override_os.tls_verify     = true;
  auto override_ctx = kvikio_rest_ioctx::create(1, override_cfg, override_os, nullptr, &domain);
  override_ctx->start();
  auto override_obj = override_ctx->open_io_object("s3://bucket/tls_override.parquet");
  std::vector<std::uint8_t> dst2(obj_bytes, 0);
  REQUIRE(override_ctx->host_read(*override_obj, 0, dst2.size(), dst2.data()) == obj_bytes);
  CHECK(holds_bytes(dst2.data(), 0, obj_bytes));
  override_ctx->shutdown();
}

TEST_CASE("kvikio_rest_ioctx GPU staging lifecycle, fs_cache, contention warning, and factory",
          "[kvikio][rest][io][gpu]")
{
  if (!has_cuda_gpu()) { CUCASCADE_SKIP_MISSING_HARDWARE("no CUDA GPU available"); }

  {
    auto local               = make_single_gpu_rm(std::size_t{64} << 20, /*portable=*/false);
    auto* pool               = first_host_mr(*local);
    auto const before        = pool->get_available_memory();
    auto cfg                 = make_fast_rest_config();
    cfg.staging_budget_bytes = pool->get_block_size();
    auto ctx                 = kvikio_rest_ioctx::create(1, cfg, {}, pool);
    CHECK_THROWS_AS(ctx->start(), std::invalid_argument);
    CHECK(pool->get_available_memory() == before);
  }

  auto rm                       = make_single_gpu_rm(std::size_t{64} << 20);
  auto* host_mr                 = first_host_mr(*rm);
  std::size_t const block_bytes = host_mr->get_block_size();
  std::size_t const obj_bytes   = 6 * block_bytes;
  range_fault_policy fault{};
  fault.successful_head_etag = "\"gpu-etag-1\"";
  fault.successful_get_etag  = "\"gpu-etag-1\"";
  loopback_range_server server{make_payload(obj_bytes), fault};
  auto const free_before = host_mr->get_available_memory();

  // 1. Lazy staging borrow + exact planned_host_staging_bytes + staging contention warning.
  auto logs = std::make_shared<cucascade::test::recording_sink>();
  {
    cucascade::test::scoped_sink const capture{logs, cucascade::log::level::warn};
    auto cfg                 = make_fast_rest_config();
    cfg.staging_budget_bytes = block_bytes;  // deliberately tiny: 1 block per reactor to force wait
    cfg.min_segment_bytes    = block_bytes;
    cfg.max_segment_bytes    = block_bytes;
    cfg.max_connections      = 8;
    auto os                  = make_os_config(server.endpoint());

    auto tiny                 = cfg;
    tiny.staging_budget_bytes = block_bytes - 1;
    CHECK_THROWS_AS(kvikio_rest_ioctx::planned_host_staging_bytes(1, tiny, host_mr),
                    std::invalid_argument);
    CHECK_THROWS_AS(kvikio_rest_ioctx::create(1, tiny, os, host_mr), std::invalid_argument);
    std::size_t const planned = kvikio_rest_ioctx::planned_host_staging_bytes(1, cfg, host_mr);
    REQUIRE(planned == block_bytes);

    unsigned returns           = 0;
    std::size_t free_on_return = 0;
    auto ctx = kvikio_rest_ioctx::create(1, cfg, os, host_mr, &rm->get_lifetime_domain());
    cucascade::exec::invocable<void() noexcept> observer = [&]() noexcept {
      ++returns;
      free_on_return = host_mr->get_available_memory();
    };
    kvikio_rest_ioctx::staging_usage usage;
    {
      cucascade::test::scoped_allocation_counter counter;
      counter.fail_at(1);
      usage = kvikio_rest_ioctx::staging_usage{*ctx};
      kvikio_rest_ioctx::on_staging_release(*ctx, std::move(observer));
    }
    CHECK_THROWS_AS(kvikio_rest_ioctx::on_staging_release(*ctx, []() noexcept {}),
                    std::logic_error);
    ctx->set_attribution_role(io_attribution_role::scan_kvikio);
    CHECK(ctx->host_staging_bytes() == 0);
    CHECK(usage.bytes() == 0);
    CHECK(host_mr->get_available_memory() == free_before);

    {
      auto pressure = host_mr->allocate_multiple_blocks(free_before);
      REQUIRE(pressure);
      CHECK_THROWS_AS(ctx->start(), std::bad_alloc);
      CHECK(usage.bytes() == 0);
      CHECK(returns == 0);
    }
    ctx->start();
    CHECK(returns == 0);
    CHECK_THROWS_AS(kvikio_rest_ioctx::on_staging_release(*ctx, []() noexcept {}),
                    std::logic_error);
    CHECK(ctx->host_staging_bytes() == planned);
    CHECK(usage.bytes() == planned);
    CHECK(host_mr->get_available_memory() == free_before - planned);

    auto obj    = ctx->open_io_object("s3://bucket/gpu.parquet");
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

    // Exhaust remaining HOST pool blocks so dynamic refill hits POOL_EXHAUSTED and
    // multi-segment pure-device read exercises local staging reuse & staging_waits.
    auto const before_attr = ctx->attribution_snapshot();
    {
      auto pressure = host_mr->allocate_multiple_blocks(free_before - planned);
      REQUIRE(pressure);
      REQUIRE(
        cucascade::io::sync_wait(ctx->device_read_async_io(
          *obj, 0, obj_bytes, static_cast<std::uint8_t*>(d_buf), ::cuda::stream_ref{stream})) ==
        obj_bytes);
      REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    }

    std::vector<std::uint8_t> host_verify(obj_bytes, 0);
    REQUIRE(cudaMemcpy(host_verify.data(), d_buf, obj_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    CHECK(holds_bytes(host_verify.data(), 0, obj_bytes));
    CHECK_FALSE(holds_bytes(host_verify.data(), block_bytes, block_bytes));

    auto const delta = ctx->attribution_snapshot() - before_attr;
    CHECK(delta.demand_device_bytes == obj_bytes);
    CHECK(delta.scan_backend_bytes() == obj_bytes);

    // Completion can wake us before the reactor publishes its latest counters.
    auto const deadline = std::chrono::steady_clock::now() + 5s;
    auto st             = ctx->stats();
    while (st.h2d_copies < 6 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
      st = ctx->stats();
    }
    REQUIRE(st.h2d_copies == 6);
    CHECK(st.staging_waits > 0);

    // The GET may complete before CUDA validates the dual-target host buffer.
    REQUIRE(cudaMemset(d_buf, 0xCC, block_bytes) == cudaSuccess);
    std::vector<cucascade::io::prepared_io_slice> dual;
    dual.emplace_back(cucascade::io::range{0, block_bytes},
                      cucascade::io::host_buffer{host_verify.data()},
                      cucascade::io::device_buffer{
                        static_cast<std::uint8_t*>(d_buf), ::cuda::stream_ref{stream}, 0});
    CHECK_THROWS_AS(cucascade::io::sync_wait(ctx->mixed_readv_async_io(*obj, std::move(dual))),
                    std::invalid_argument);
    CHECK(ctx->stats().h2d_copies == st.h2d_copies);
    REQUIRE(cudaMemcpy(host_verify.data(), d_buf, block_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    CHECK(std::all_of(
      host_verify.begin(), host_verify.begin() + block_bytes, [](auto b) { return b == 0xCC; }));

    // Multi-slice device_readv_async_io also works cleanly on the same context.
    std::vector<slice> dev_slices{
      slice{0, block_bytes / 2, static_cast<std::uint8_t*>(d_buf)},
      slice{block_bytes, block_bytes / 2, static_cast<std::uint8_t*>(d_buf) + block_bytes / 2},
    };
    REQUIRE(cucascade::io::sync_wait(ctx->device_readv_async_io(
              *obj, dev_slices, ::cuda::stream_ref{stream})) == block_bytes);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(cudaMemcpy(host_verify.data(), d_buf, block_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    CHECK(holds_bytes(host_verify.data(), 0, block_bytes / 2));
    CHECK(holds_bytes(host_verify.data() + block_bytes / 2, block_bytes, block_bytes / 2));

    ctx->shutdown();
    obj.reset();
    ctx.reset();
    CHECK(returns == 1);
    CHECK(free_on_return == free_before);
    CHECK(usage.bytes() == 0);
  }

  // Every borrowed staging block must be returned when kvikio_rest_ioctx is destroyed.
  CHECK(host_mr->get_available_memory() == free_before);

  // Verify the staging contention warning fired once with actionable guidance.
  {
    auto const warnings = logs->messages();
    auto const count    = std::count_if(warnings.begin(), warnings.end(), [](std::string const& m) {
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
    auto* transport = dynamic_cast<kvikio_rest_ioctx*>(ctx.get());
    REQUIRE(transport != nullptr);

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

    auto obj1 = ctx->open_io_object("s3://bucket/cached.parquet");
    auto admission =
      std::make_shared<cucascade::io::column_admission>(cucascade::io::column_admission_config{
        .budget_bytes = 4 * block_bytes, .chunk_bytes = block_bytes, .min_chunk_bytes = 1});

    auto const gets_before = server.get_count();
    {
      cucascade::io::advising_reader reader{ctx, obj1, admission};
      cucascade::test::stream_gate gate{stream};
      gate.arm();
      REQUIRE(gate.wait_entered(5s));
      gate.release_after(10s);
      auto fill = reader.device_read_async(
        0, block_bytes, static_cast<std::uint8_t*>(d_cache), ::cuda::stream_ref{stream});
      auto const deadline = std::chrono::steady_clock::now() + 5s;
      while (transport->stats().get_bytes < block_bytes &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
      }
      CHECK(transport->stats().get_bytes == block_bytes);
      CHECK(transport->stats().h2d_copies == 0);
      CHECK(ctx->cache()->reclaim(cucascade::io::cache::reclaim_mode::forced) == 0);
      gate.release();
      REQUIRE(fill.get() == block_bytes);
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

    auto const idle_deadline = std::chrono::steady_clock::now() + 5s;
    while (ctx.use_count() != 1 && std::chrono::steady_clock::now() < idle_deadline) {
      std::this_thread::yield();
    }
    REQUIRE(ctx.use_count() == 1);
    // A cached device read can outlive the datasource. The last routing reference
    // must not look idle to an opener whose next action will unblock this stream.
    cucascade::test::stream_gate gate{stream};
    gate.arm();
    REQUIRE(gate.wait_entered(5s));
    gate.release_after(5s);
    auto hit = cucascade::test::start_sender(ctx->device_read_async(
      *obj2, 0, block_bytes, static_cast<std::uint8_t*>(d_cache), ::cuda::stream_ref{stream}));
    std::weak_ptr<cucascade::io::ioctx> active{ctx};
    CHECK(ctx.use_count() > 1);
    ctx.reset();
    CHECK_FALSE(active.expired());
    gate.release();
    REQUIRE(hit.wait_get(10s) == block_bytes);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    CHECK(server.get_count() == gets_after_fill);
    auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!active.expired() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    CHECK(active.expired());
  }

  // 3. Native provider wiring keeps scan_native role and reports 0 planned staging bytes.
  {
    io_config io_cfg{};
    io_cfg.provider        = io_provider_type::native;
    io_cfg.rest_n_reactors = 1;
    io_cfg.rest            = make_fast_rest_config();
    io_cfg.object_store    = make_os_config(server.endpoint());

    CHECK(cucascade::io::planned_rest_host_staging_bytes(io_cfg, *rm) == 0);
    io_context_registry reg{io_cfg, *rm};
    auto ctx = reg.make_ioctx(io_context_type::restful);
    REQUIRE(ctx != nullptr);
    CHECK(ctx->attribution_role() == io_attribution_role::scan_native);
    CHECK(dynamic_cast<kvikio_rest_ioctx*>(ctx.get()) == nullptr);
  }

  // 4. Auto-sized (rest_n_reactors == 0) planned_rest_host_staging_bytes matches actual
  //    host_staging_bytes() after start() for both pin_to_irq_cpus = true and false.
  for (bool const pin_irq : {true, false}) {
    io_config io_cfg{};
    io_cfg.provider                  = io_provider_type::kvikio;
    io_cfg.rest_n_reactors           = 0;
    io_cfg.rest                      = make_fast_rest_config();
    io_cfg.rest.staging_budget_bytes = block_bytes;
    io_cfg.rest.pin_to_irq_cpus      = pin_irq;
    io_cfg.object_store              = make_os_config(server.endpoint());

    std::size_t const planned = cucascade::io::planned_rest_host_staging_bytes(io_cfg, *rm);
    CHECK(planned > 0);
    CHECK(planned == kvikio_rest_ioctx::planned_host_staging_bytes(0, io_cfg.rest, host_mr));
    io_context_registry reg{io_cfg, *rm};
    auto ctx = reg.make_ioctx(io_context_type::restful);
    REQUIRE(ctx != nullptr);
    ctx->start();
    CHECK(ctx->host_staging_bytes() == planned);
    ctx->shutdown();
  }
}

TEST_CASE("KvikIO HTTP holds ready targets until the sibling GET settles", "[kvikio][rest][io]")
{
  if (cucascade::test::run_in_child("CUCASCADE_KVIKIO_TERMINAL_CHILD", 25s)) { return; }
  auto control = std::make_shared<cucascade::test::range_response_control>();
  scripted_response held;
  held.body = cucascade::test::response_body_policy{.hold_after_bytes = 0, .control = control};
  key_response_script responses;
  responses.gets = {scripted_response{}, held};
  loopback_range_server server{make_payload(16384), {}, {}, {{"batch", responses}}};
  auto cfg              = make_fast_rest_config();
  cfg.min_segment_bytes = cfg.max_segment_bytes = 4096;
  cfg.max_connections                           = 1;
  cfg.stall_time_s                              = 0;
  cucascade::memory::lifetime_domain domain;
  auto ctx = kvikio_rest_ioctx::create(1, cfg, make_os_config(server.endpoint()), nullptr, &domain);
  ctx->start();
  auto obj = ctx->open_io_object("s3://bucket/batch", 16384);
  std::array<std::uint8_t, 8192> data{};
  std::atomic<int> valid{0};
  std::atomic<int> failed{0};
  std::vector<cucascade::io::prepared_io_slice> slices;
  for (std::size_t i = 0; i < 2; ++i) {
    auto& piece       = slices.emplace_back(cucascade::io::range{i * 8192, 4096},
                                      cucascade::io::host_buffer{data.data() + i * 4096});
    piece.on_complete = std::make_shared<cucascade::io::prepared_io_completion>(
      [&](auto, bool success) noexcept { ++(success ? valid : failed); });
  }
  auto op = cucascade::test::start_sender(ctx->mixed_readv_async_io(*obj, std::move(slices)));
  cucascade::test::response_release_guard release{control};
  // Even a timeout must drain the job before the borrowed stack buffers and counters die.
  auto const held_second           = control->wait_for_holds(1, 5s);
  auto const bytes_before_shutdown = ctx->stats().get_bytes;
  auto const early_valid           = valid.load();
  auto const early_failed          = failed.load();
  ctx->shutdown();
  REQUIRE(held_second);
  REQUIRE(bytes_before_shutdown == 4096);
  CHECK(early_valid == 0);
  CHECK(early_failed == 0);
  CHECK_THROWS_AS(op.wait_get(10s), std::system_error);
  CHECK(valid.load() == 1);
  CHECK(failed.load() == 1);
}

TEST_CASE("kvikio REST shutdown cancels a stalled cache fill before draining", "[kvikio][rest][io]")
{
  if (!has_cuda_gpu()) { CUCASCADE_SKIP_MISSING_HARDWARE("requires a CUDA device"); }
  if (cucascade::test::run_in_child("CUCASCADE_KVIKIO_STALLED_FILL_CHILD", 25s)) { return; }
  auto rm          = make_single_gpu_rm();
  auto* mr         = first_host_mr(*rm);
  auto const bytes = mr->get_block_size();
  auto control     = std::make_shared<cucascade::test::range_response_control>();
  range_fault_policy fault{};
  fault.successful_head_etag = fault.successful_get_etag = R"("v1")";
  scripted_response held;
  held.body = cucascade::test::response_body_policy{.hold_after_bytes = 0, .control = control};
  key_response_script responses;
  responses.gets = {held};
  loopback_range_server server{make_payload(bytes), fault, {}, {{"stalled", responses}}};
  auto cfg                 = make_fast_rest_config();
  cfg.stall_time_s         = 0;
  cfg.staging_budget_bytes = bytes;
  auto ctx                 = kvikio_rest_ioctx::create(
    1, cfg, make_os_config(server.endpoint()), nullptr, mr->get_lifetime_domain());
  ctx->start();
  cucascade::io::cache::config cache_cfg{};
  cache_cfg.mode = cucascade::io::cache::cache_mode::cucs;
  cache_cfg.apply_mode();
  ctx->initialize_cache(*rm, cache_cfg, nullptr);
  REQUIRE(ctx->uses_fs_cache());
  auto obj = ctx->open_io_object("s3://bucket/stalled");
  auto admission =
    std::make_shared<cucascade::io::column_admission>(cucascade::io::column_admission_config{
      .budget_bytes = bytes, .chunk_bytes = bytes, .min_chunk_bytes = 1});
  cucascade::io::advising_reader reader{ctx, obj, admission};
  std::vector<std::uint8_t> dst(bytes);
  {
    auto ok = ctx->open_io_object("s3://bucket/ok");
    cucascade::io::advising_reader cached{ctx, ok, admission};
    REQUIRE(cached.host_read_async(0, bytes, dst.data()).get() == bytes);
    CHECK(holds_bytes(dst.data(), 0, bytes));
    auto const gets = server.get_count();
    REQUIRE(cached.host_read_async(0, bytes, dst.data()).get() == bytes);
    CHECK(server.get_count() == gets);
    CHECK(ctx->host_staging_bytes() == 0);
  }
  auto const before = ctx->attribution_snapshot();
  auto fill         = reader.host_read_async(0, bytes, dst.data());
  cucascade::test::response_release_guard release{control};
  REQUIRE(control->wait_for_holds(1, 5s));
  ctx->shutdown();
  CHECK_THROWS_AS(fill.get(), std::system_error);
  CHECK(ctx->attribution_snapshot().canceled_count == 1);
  CHECK((ctx->attribution_snapshot() - before).scan_backend_bytes() == 0);
}

TEST_CASE("kvikio_rest_ioctx B-19 sustained OOM on constructed, closed, and normal reads (CE-1)",
          "[kvikio][rest][io]")
{
  if (cucascade::test::run_in_child("CUCASCADE_KVIKIO_REST_B19_CHILD", 25s)) { return; }
  loopback_range_server server{make_payload(8192)};
  cucascade::memory::lifetime_domain domain;
  auto const os = make_os_config(server.endpoint());

  SECTION("a constructed context rejects foreign objects before checking lifecycle")
  {
    auto other_ctx = kvikio_rest_ioctx::create(1, make_fast_rest_config(), os, nullptr, &domain);
    other_ctx->start();
    auto foreign_obj = other_ctx->open_io_object("s3://bucket/key", 8192);

    auto ctx = kvikio_rest_ioctx::create(1, make_fast_rest_config(), os, nullptr, &domain);
    CHECK_THROWS_AS(ctx->open_io_object("s3://bucket/key", 8192), std::logic_error);

    // A constructed context cannot open an object of its own.
    cucascade::test::check_rejected_read(*ctx, *foreign_obj, false);
    ctx->start();
    auto obj = ctx->open_io_object("s3://bucket/key", 8192);
    ctx->shutdown();
    other_ctx->shutdown();
    cucascade::test::check_rejected_read(*ctx, *obj, true);
    cucascade::test::check_closed_read_accounting(*ctx, *obj);
    foreign_obj.reset();
    other_ctx.reset();
    obj.reset();
    ctx.reset();
    domain.drain_and_stop();
  }

  SECTION("staged fail_from(k) on normal REST read across call and start")
  {
    auto ctx = kvikio_rest_ioctx::create(1, make_fast_rest_config(), os, nullptr, &domain);
    ctx->start();
    auto obj = ctx->open_io_object("s3://bucket/key", 8192);

    cucascade::test::check_kvikio_read_allocations(*ctx, *obj, byte_at(0));
    ctx->shutdown();
    ctx.reset();
    domain.drain_and_stop();
  }
}

TEST_CASE("kvikio_rest_ioctx dynamic staging grows, reclaims idle blocks, and retains connections",
          "[kvikio][rest][io][gpu]")
{
  if (!has_cuda_gpu()) { CUCASCADE_SKIP_MISSING_HARDWARE("no CUDA GPU available"); }

  cucascade::io::uring::test_hooks::scoped_kvikio_staging_idle_timeout const idle_guard{50};
  cucascade::io::uring::test_hooks::reset_kvikio_counters();

  auto rm                       = make_single_gpu_rm(std::size_t{64} << 20);
  auto* host_mr                 = first_host_mr(*rm);
  std::size_t const block_bytes = host_mr->get_block_size();
  std::size_t const obj_bytes   = 6 * block_bytes;
  auto const free_before        = host_mr->get_available_memory();

  loopback_range_server server{make_payload(obj_bytes)};
  auto cfg                 = make_fast_rest_config();
  cfg.staging_budget_bytes = block_bytes;
  cfg.min_segment_bytes    = block_bytes;
  cfg.max_segment_bytes    = block_bytes;
  cfg.max_connections      = 8;
  cfg.fan_out              = 1;
  cfg.conn_max_age         = std::chrono::seconds{60};
  auto const os            = make_os_config(server.endpoint());

  unsigned returns           = 0;
  std::size_t free_on_return = 0;
  auto ctx = kvikio_rest_ioctx::create(1, cfg, os, host_mr, &rm->get_lifetime_domain());
  kvikio_rest_ioctx::staging_usage const usage{*ctx};
  kvikio_rest_ioctx::on_staging_release(*ctx, [&]() noexcept {
    ++returns;
    free_on_return = host_mr->get_available_memory();
  });
  CHECK(usage.bytes() == 0);

  ctx->start();
  CHECK(ctx->host_staging_bytes() == block_bytes);
  CHECK(usage.bytes() == block_bytes);
  CHECK(host_mr->get_available_memory() == free_before - block_bytes);

  auto const wait_reclaim = [&](std::chrono::seconds timeout) {
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
      if (ctx->host_staging_bytes() == 0 && usage.bytes() == 0 &&
          host_mr->get_available_memory() == free_before) {
        return true;
      }
      std::this_thread::sleep_for(5ms);
    }
    return ctx->host_staging_bytes() == 0 && usage.bytes() == 0 &&
           host_mr->get_available_memory() == free_before;
  };

  REQUIRE(wait_reclaim(5s));
  CHECK(returns == 0);
  CHECK(cucascade::io::uring::test_hooks::kvikio_staging_return_calls() >= 1);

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

  auto obj               = ctx->open_io_object("s3://bucket/dynamic.parquet", obj_bytes);
  auto const allocs_pre  = cucascade::io::uring::test_hooks::kvikio_staging_alloc_calls();
  auto const returns_pre = cucascade::io::uring::test_hooks::kvikio_staging_return_calls();

  // Dynamic refill from 0 held blocks grows on demand with zero staging waits.
  REQUIRE(cucascade::io::sync_wait(ctx->device_read_async_io(
            *obj, 0, obj_bytes, static_cast<std::uint8_t*>(d_buf), ::cuda::stream_ref{stream})) ==
          obj_bytes);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

  std::vector<std::uint8_t> verify(obj_bytes, 0);
  REQUIRE(cudaMemcpy(verify.data(), d_buf, obj_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(holds_bytes(verify.data(), 0, obj_bytes));
  CHECK(cucascade::io::uring::test_hooks::kvikio_staging_alloc_calls() > allocs_pre);
  CHECK(ctx->stats().staging_waits == 0);

  auto const conns_after_first = server.accepted_connection_count();
  REQUIRE(conns_after_first >= 1);

  // Idle reclaim returns all blocks while retaining live keep-alive connections.
  REQUIRE(wait_reclaim(5s));
  CHECK(returns == 0);
  CHECK(cucascade::io::uring::test_hooks::kvikio_staging_return_calls() > returns_pre);

  // Subsequent 1-block pure-device read reuses an existing TCP connection (no new accept).
  REQUIRE(cucascade::io::sync_wait(ctx->device_read_async_io(
            *obj, 0, block_bytes, static_cast<std::uint8_t*>(d_buf), ::cuda::stream_ref{stream})) ==
          block_bytes);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  REQUIRE(cudaMemcpy(verify.data(), d_buf, block_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(holds_bytes(verify.data(), 0, block_bytes));
  CHECK(server.accepted_connection_count() == conns_after_first);

  // Terminal teardown fires observer once after every block is returned.
  ctx->shutdown();
  obj.reset();
  ctx.reset();
  CHECK(returns == 1);
  CHECK(free_on_return == free_before);
  CHECK(usage.bytes() == 0);
  CHECK(host_mr->get_available_memory() == free_before);
}

TEST_CASE(
  "kvikio_rest_ioctx pressure-aware idle staging reclaim, explicit reclaim, and fs_cache "
  "eviction avoidance",
  "[kvikio][rest][io][gpu][cache]")
{
  if (!has_cuda_gpu()) { SKIP("no CUDA GPU available"); }

  // Keep the normal idle timeout very long so only explicit or pressure reclaim can fire.
  cucascade::io::uring::test_hooks::scoped_kvikio_staging_idle_timeout const long_idle{60000};

  constexpr std::size_t k_host_cap = std::size_t{20} << 20;
  auto rm       = make_single_gpu_rm(k_host_cap, /*portable=*/true, /*reservation_fraction=*/0.85);
  auto* host_mr = first_host_mr(*rm);
  auto const block_bytes = host_mr->get_block_size();
  REQUIRE(block_bytes == (std::size_t{1} << 20));
  auto const free_before = host_mr->get_available_memory();

  std::size_t const obj_bytes = 6 * block_bytes;
  loopback_range_server server{make_payload(obj_bytes)};
  auto cfg                 = make_fast_rest_config();
  cfg.staging_budget_bytes = 2 * block_bytes;
  cfg.min_segment_bytes    = block_bytes;
  cfg.max_segment_bytes    = block_bytes;
  cfg.max_connections      = 4;
  cfg.fan_out              = 1;
  auto const os            = make_os_config(server.endpoint());

  auto ctx = kvikio_rest_ioctx::create(1, cfg, os, host_mr, &rm->get_lifetime_domain());
  ctx->start();
  REQUIRE(ctx->host_staging_bytes() == 2 * block_bytes);

  auto const wait_reclaimed = [&](std::uint64_t previous) {
    auto const deadline = std::chrono::steady_clock::now() + 3s;
    while (ctx->staging_stats().pressure_reclaim_events <= previous &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(5ms);
    }
    return ctx->staging_stats().pressure_reclaim_events > previous &&
           ctx->host_staging_bytes() == 0;
  };

  SECTION("a zero cache budget uses the minimum pressure threshold")
  {
    cucascade::io::cache::config zero{};
    zero.min_prefetching_budget_fraction = 0.0;
    zero.eviction_threshold_fraction     = 0.0;
    ctx->initialize_cache(*rm, zero, nullptr);
    REQUIRE(ctx->cache() != nullptr);
    REQUIRE(wait_reclaimed(0));
    CHECK(ctx->cache()->counters().staging_reclaim_nudges == 0);
  }

  SECTION("explicit pressure reaches staging even with dispose-on-idle caching")
  {
    cucascade::io::cache::config idle{};
    idle.dispose_on_idle = true;
    ctx->initialize_cache(*rm, idle, nullptr);
    REQUIRE(ctx->cache() != nullptr);
    ctx->cache()->evict(1);
    auto const deadline = std::chrono::steady_clock::now() + 3s;
    while (ctx->cache()->counters().staging_reclaim_nudges == 0 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(5ms);
    }
    REQUIRE(wait_reclaimed(0));
    CHECK(ctx->cache()->counters().staging_reclaim_nudges == 1);
  }

  SECTION("explicit, calibrated and cache-triggered reclaim")
  {
    // 1. Explicit reclaim_idle_staging() drains idle blocks immediately under a 60 s idle timeout.
    REQUIRE(ctx->reclaim_idle_staging());
    REQUIRE(wait_reclaimed(0));
    {
      auto const st = ctx->staging_stats();
      CHECK(st.held_bytes == 0);
      CHECK(st.peak_held_bytes >= 2 * block_bytes);
      CHECK(st.pressure_reclaim_events >= 1);
      CHECK(st.reclaimed_bytes >= 2 * block_bytes);
    }

    // 20 MiB * 0.85 reservation limit * 0.50 threshold rounds down to an 8 MiB budget.
    // Auto-calibration must trigger at 7.6 MiB. Using the physical limit would give 9.5 MiB.
    cucascade::io::cache::config cache_cfg{};
    cache_cfg.min_prefetching_budget_fraction = 0.0;
    cache_cfg.eviction_threshold_fraction     = 0.50;
    cache_cfg.eviction_batch_fraction         = 0.50;
    ctx->initialize_cache(*rm, cache_cfg, /*topology_index=*/nullptr);
    REQUIRE(ctx->cache() != nullptr);
    REQUIRE(ctx->cache()->is_armed());

    void* d_buf = nullptr;
    REQUIRE(cudaMalloc(&d_buf, 2 * block_bytes) == cudaSuccess);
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

    auto obj = ctx->open_io_object("s3://bucket/pressure.parquet", obj_bytes);

    // 2. Proactive pressure reclaim (Layer 1): refill 2 MiB staging, then occupy 6 MiB externally
    //    so total HOST usage (8 MiB) crosses the auto-calibrated 7.6 MiB threshold.
    REQUIRE(
      cucascade::io::sync_wait(ctx->device_read_async_io(
        *obj, 0, 2 * block_bytes, static_cast<std::uint8_t*>(d_buf), ::cuda::stream_ref{stream})) ==
      2 * block_bytes);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(ctx->host_staging_bytes() >= block_bytes);
    auto const pressure_before = ctx->staging_stats().pressure_reclaim_events;
    {
      auto ext = host_mr->allocate_multiple_blocks(6 * block_bytes);
      REQUIRE(wait_reclaimed(pressure_before));
      CHECK(ctx->staging_stats().pressure_reclaim_events > pressure_before);
    }

    // 3. Active fs_cache eviction avoidance (Layer 2): disable proactive threshold (0.95) so only
    //    fs_cache::evict_loop's explicit reclaim_idle_staging() nudge can relieve pressure.
    ctx->set_staging_pressure_threshold(0.95);
    REQUIRE(
      cucascade::io::sync_wait(ctx->device_read_async_io(
        *obj, 0, 2 * block_bytes, static_cast<std::uint8_t*>(d_buf), ::cuda::stream_ref{stream})) ==
      2 * block_bytes);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    std::size_t const held_before_cache = ctx->host_staging_bytes();
    REQUIRE(held_before_cache >= block_bytes);

    // Populate 4 MiB into fs_cache and drop the reader so chunks are eligible for eviction.
    auto admission =
      std::make_shared<cucascade::io::column_admission>(cucascade::io::column_admission_config{
        .budget_bytes = 6 * block_bytes, .chunk_bytes = block_bytes, .min_chunk_bytes = 1});
    {
      cucascade::io::advising_reader reader{ctx, obj, admission};
      std::vector<std::uint8_t> h_buf(4 * block_bytes, 0);
      REQUIRE(reader.host_read(0, 4 * block_bytes, h_buf.data()) == 4 * block_bytes);
    }
    REQUIRE(ctx->cache()->claimed_bytes() == 4 * block_bytes);

    // The eviction request is enqueued before the fifth chunk is allocated. Cross the
    // threshold before enqueue so a fast evictor sees pressure in either order.
    REQUIRE(held_before_cache == 2 * block_bytes);
    auto const before_nudge = ctx->staging_stats().pressure_reclaim_events;
    {
      auto ext = host_mr->allocate_multiple_blocks(3 * block_bytes);
      {
        cucascade::io::advising_reader wake_reader{ctx, obj, admission};
        std::vector<std::uint8_t> h_tail(block_bytes, 0);
        REQUIRE(wake_reader.host_read(5 * block_bytes, block_bytes, h_tail.data()) == block_bytes);
      }
      REQUIRE(wait_reclaimed(before_nudge));
      auto const deadline = std::chrono::steady_clock::now() + 2s;
      while (ctx->cache()->counters().evictions_avoided_by_staging_reclaim == 0 &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(5ms);
      }
      auto const c = ctx->cache()->counters();
      CHECK(c.staging_reclaim_nudges >= 1);
      CHECK(c.evictions_avoided_by_staging_reclaim >= 1);
      CHECK(c.evictions == 0);
      CHECK(c.evictions_with_staging_held == 0);
      CHECK(c.peak_staging_bytes_at_eviction == 0);
      CHECK(ctx->cache()->summary().find("staging_pressure[") != std::string::npos);
      CHECK(ctx->cache()->claimed_bytes() == 5 * block_bytes);
    }

    // 4. An explicit eviction cannot wait for a busy device transfer. Keep its
    // staging leased until the evictor reports one contended sweep.
    cucascade::test::stream_gate gate{stream};
    gate.arm();
    REQUIRE(gate.wait_entered(5s));
    gate.release_after(10s);
    auto busy           = cucascade::test::start_sender(ctx->device_read_async_io(
      *obj, 0, block_bytes, static_cast<std::uint8_t*>(d_buf), ::cuda::stream_ref{stream}));
    auto const deadline = std::chrono::steady_clock::now() + 3s;
    while (ctx->host_staging_bytes() == 0 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    ctx->cache()->evict(1);
    // The evictor publishes the count and peak independently.
    auto contended = ctx->cache()->counters();
    while ((contended.evictions_with_staging_held == 0 ||
            contended.peak_staging_bytes_at_eviction < block_bytes) &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(5ms);
      contended = ctx->cache()->counters();
    }
    gate.release();
    REQUIRE(busy.wait_get(10s) == block_bytes);
    CHECK(contended.evictions_with_staging_held == 1);
    CHECK(contended.peak_staging_bytes_at_eviction >= block_bytes);
    ctx->shutdown_cache();
    ctx->shutdown();
    obj.reset();
    ctx.reset();
    CHECK(host_mr->get_available_memory() == free_before);
  }
}

TEST_CASE("cache evictor releases its last backend owner in a deferred scope",
          "[kvikio][rest][io][gpu][cache]")
{
  if (!has_cuda_gpu()) { SKIP("no CUDA GPU available"); }
  using reactor = cucascade::test::controlled_reactor;
  struct probe final : cucascade::io::templated_ioctx<reactor> {
    probe() : templated_ioctx(1, [] { return std::make_unique<reactor>(); }) {}
    ~probe() override { pre_destroy(); }
    io_context_type type() const noexcept override { return io_context_type::restful; }
    bool supports_deferred_destroy() const noexcept override { return true; }
    std::size_t host_staging_bytes() const noexcept override
    {
      entered.release();
      proceed.try_acquire_for(5s);
      return 0;
    }
    mutable std::binary_semaphore entered{0}, proceed{0};
  };
  auto rm = make_single_gpu_rm(std::size_t{20} << 20);
  std::binary_semaphore released{0};
  bool deferred = false;
  // Observe the last release without risking an actual self-join on a failing implementation.
  probe backend;
  auto owner = std::shared_ptr<probe>(&backend, [&](probe*) noexcept {
    deferred = cucascade::io::detail::in_defer_destroy_scope();
    released.release();
  });
  owner->initialize_cache(*rm, {}, nullptr);
  REQUIRE(owner->cache() != nullptr);
  owner->cache()->evict(1);
  REQUIRE(backend.entered.try_acquire_for(3s));
  owner.reset();
  backend.proceed.release();
  REQUIRE(released.try_acquire_for(3s));
  CHECK(deferred);
}
