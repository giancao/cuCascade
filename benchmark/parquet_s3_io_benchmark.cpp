/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Standalone S3 parquet range-read I/O benchmark.  The S3 analogue of
// parquet_io_benchmark: it uses hybrid_scan to find the column-chunk byte
// ranges a column projection touches, then times only the reads of those
// ranges into a destination tier (host or device) — no parquet decode.
//
// Read paths:
//   rest        – the native cucascade::io REST backend: rest_ioctx's rest_reactor
//                 workers, each driving one io_uring HTTP/1.1 transport
//                 (uring_transport; kTLS when the kernel accepts the keys, else the
//                 built-in user-space TLS record layer) whose ranged GETs are
//                 authorized via AWS-SDK presigned URLs.  host reads go through the
//                 vector-I/O primitive (host_read_ranges_async_io); device reads
//                 through device_read_async (reactor-staged: the reactor streams
//                 each range network->pinned-bounce->device on its own slots).
//   kvikio_rest – the KvikIO-backed REST backend (kvikio_rest_ioctx), built when
//                 CUCASCADE_ENABLE_KVIKIO=ON, using the same host_readv_async_io /
//                 device_read_async entry points and SigV4 credentials resolved from
//                 the AWS SDK credential provider chain (env vars or EC2 IAM role).
// All async operations are collected first and synchronized at the end.
//
// Credentials / region / endpoint come from the standard AWS environment
// (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN,
// AWS_DEFAULT_REGION, AWS_REGION, AWS_ENDPOINT_URL) or the default AWS SDK
// credential chain (including EC2 IMDSv2 IAM instance profiles).

#include "concurrent_sender_batch.hpp"
#include "parquet_metadata_compat.hpp"

#include <cucascade/io/config.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/object_store_config.hpp>
#include <cucascade/io/rest/authorizer.hpp>
#ifdef CUCASCADE_ENABLE_KVIKIO
#include <cucascade/io/rest/kvikio_rest_ioctx.hpp>
#endif
#include <cucascade/io/rest/rest_ioctx.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/lifetime_domain.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <cudf/io/datasource.hpp>
#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/types.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <aws/core/Aws.h>
#include <aws/core/auth/AWSCredentialsProviderChain.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/s3/S3Client.h>
#include <aws/s3/model/ListObjectsV2Request.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// 4 columns used by the classic TPC-H lineitem aggregations (Q1, Q6, …).
static const std::vector<std::string> COLUMNS = {
  "l_orderkey",
  "l_extendedprice",
  "l_discount",
  "l_shipdate",
};

enum class Backend { rest, kvikio_rest };
enum class Dest { host, device };

static Backend parse_backend(std::string_view s)
{
  if (s == "rest") return Backend::rest;
  if (s == "kvikio_rest") return Backend::kvikio_rest;
  throw std::invalid_argument(std::string("unknown backend: ") + std::string(s) +
                              "  (expected: rest | kvikio_rest)");
}

static char const* ktls_mode_name(cucascade::io::tls::ktls_mode mode) noexcept
{
  switch (mode) {
    case cucascade::io::tls::ktls_mode::prefer: return "prefer";
    case cucascade::io::tls::ktls_mode::require: return "require";
    case cucascade::io::tls::ktls_mode::disable: return "disable";
  }
  return "unknown";
}

static Dest parse_dest(std::string_view s)
{
  if (s == "host") return Dest::host;
  if (s == "device") return Dest::device;
  throw std::invalid_argument(std::string("unknown dest: ") + std::string(s) +
                              "  (expected: host | device)");
}

static void usage(char const* prog)
{
  std::cerr
    << "usage: " << prog
    << " <bucket> <prefix> <rest|kvikio_rest> <host|device> <num_rows> [n_threads] [key=value "
       "...]\n"
    << "  bucket            – S3 bucket name (no scheme)\n"
    << "  prefix            – key prefix to list ('-' for the whole bucket); only\n"
    << "                      keys ending in .parquet are read\n"
    << "  rest|kvikio_rest  – native REST reactor or KvikIO HTTP/S3 reactor\n"
    << "                      (host=vector-io, device=host->device)\n"
    << "  host|device       – destination tier the ranges are read into\n"
    << "  num_rows          – rows to read (0 = all)\n"
    << "  n_threads         – reader threads / REST reactors (default 2)\n"
    << "\n"
    << "REST config overrides (key=value, any order after num_rows):\n"
    << "  n_threads=<N>             reader threads / REST reactors\n"
    << "  max_connections=<N>       max concurrent in-flight connections per reactor (def 64)\n"
    << "  ktls=<prefer|require|disable>  kTLS policy (def prefer)\n"
    << "  wait_mode=<epoll|uring>   reactor wait mode (def epoll)\n"
    << "  staging_budget_bytes=<N>  initial pinned bytes per KvikIO reactor (>0, def 64 MiB)\n"
    << "  min_segment_bytes=<N>     minimum segment split size in bytes\n"
    << "  max_segment_bytes=<N>     maximum segment split size in bytes\n"
    << "  fan_out=<N>               max reactors spanned by one large GET\n"
    << "  tls_verify=<true|false>   verify TLS peer/host certificate (def true)\n"
    << "  signing_mode=<presigned|header>  SigV4 mode for kvikio_rest (def presigned)\n"
    << "\n"
    << "credentials/region/endpoint via the AWS environment or EC2 IMDSv2 IAM role:\n"
    << "AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN,\n"
    << "AWS_DEFAULT_REGION / AWS_REGION, AWS_ENDPOINT_URL, AWS_CA_BUNDLE\n";
}

// Apply a "key=value" REST config override.  n_threads lives outside the
// rest::config, so it is threaded through separately.  Returns false for an
// unknown key so the caller can report it and exit.
static bool apply_override(std::string const& key,
                           std::string const& val,
                           cucascade::io::rest::config& cfg,
                           cucascade::io::object_store_config& os_cfg,
                           size_t& n_threads)
{
  auto ull = [&val] { return static_cast<std::size_t>(std::stoull(val)); };
  if (key == "n_threads") {
    n_threads = ull();
    if (!n_threads) throw std::invalid_argument("n_threads must be positive");
  } else if (key == "max_connections") {
    cfg.max_connections = ull();
  } else if (key == "ktls") {
    if (val == "prefer") {
      cfg.tls.ktls = cucascade::io::tls::ktls_mode::prefer;
    } else if (val == "require") {
      cfg.tls.ktls = cucascade::io::tls::ktls_mode::require;
    } else if (val == "disable") {
      cfg.tls.ktls = cucascade::io::tls::ktls_mode::disable;
    } else {
      throw std::invalid_argument("unknown ktls mode: " + val +
                                  " (expected: prefer | require | disable)");
    }
  } else if (key == "wait_mode") {
    if (val == "epoll") {
      cfg.wait_mode = cucascade::io::rest::reactor_wait_mode::epoll;
    } else if (val == "uring") {
      cfg.wait_mode = cucascade::io::rest::reactor_wait_mode::uring;
    } else {
      throw std::invalid_argument("unknown wait_mode: " + val + " (expected: epoll | uring)");
    }
  } else if (key == "staging_budget_bytes") {
    cfg.staging_budget_bytes = ull();
  } else if (key == "min_segment_bytes") {
    cfg.min_segment_bytes = ull();
  } else if (key == "max_segment_bytes") {
    cfg.max_segment_bytes = ull();
  } else if (key == "fan_out") {
    cfg.fan_out = ull();
  } else if (key == "tls_verify") {
    if (val == "true" || val == "1") {
      os_cfg.tls_verify = true;
      cfg.tls.verify    = true;
    } else if (val == "false" || val == "0") {
      os_cfg.tls_verify = false;
      cfg.tls.verify    = false;
    } else {
      throw std::invalid_argument("unknown tls_verify: " + val + " (expected: true | false)");
    }
  } else if (key == "signing_mode") {
    if (!cucascade::io::string_to_enum(val, os_cfg.s3_signing_mode)) {
      throw std::invalid_argument("unknown signing_mode: " + val +
                                  " (expected: presigned | header)");
    }
  } else {
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// AWS SDK helpers
// ---------------------------------------------------------------------------

/// RAII around Aws::InitAPI / ShutdownAPI.
struct aws_api {
  Aws::SDKOptions options;
  aws_api() { Aws::InitAPI(options); }
  ~aws_api() { Aws::ShutdownAPI(options); }
  aws_api(aws_api const&)            = delete;
  aws_api& operator=(aws_api const&) = delete;
};

static std::string resolve_aws_region()
{
  if (char const* region = std::getenv("AWS_DEFAULT_REGION");
      region != nullptr && region[0] != '\0') {
    return region;
  }
  if (char const* region = std::getenv("AWS_REGION"); region != nullptr && region[0] != '\0') {
    return region;
  }
  return {};
}

/// Client configuration from the AWS environment.  AWS_ENDPOINT_URL (e.g. a
/// MinIO endpoint) switches the client to endpoint-override + path-style
/// addressing.
static std::shared_ptr<Aws::S3::S3Client> make_s3_client(
  cucascade::io::object_store_config const& os_cfg)
{
  Aws::Client::ClientConfiguration cfg;
  if (auto const region = resolve_aws_region(); !region.empty()) { cfg.region = region; }
  cfg.verifySSL = os_cfg.tls_verify;
  if (char const* ca = std::getenv("AWS_CA_BUNDLE"); ca != nullptr && ca[0] != '\0') {
    cfg.caFile = ca;
  }
  bool use_virtual_addressing = true;
  if (char const* ep = std::getenv("AWS_ENDPOINT_URL"); ep != nullptr && ep[0] != '\0') {
    std::string endpoint{ep};
    if (endpoint.rfind("http://", 0) == 0) {
      cfg.scheme = Aws::Http::Scheme::HTTP;
      endpoint   = endpoint.substr(std::strlen("http://"));
    } else if (endpoint.rfind("https://", 0) == 0) {
      cfg.scheme = Aws::Http::Scheme::HTTPS;
      endpoint   = endpoint.substr(std::strlen("https://"));
    }
    cfg.endpointOverride   = endpoint;
    use_virtual_addressing = false;  // custom endpoints (MinIO, …) are path-style
  }
  return std::make_shared<Aws::S3::S3Client>(
    cfg, Aws::Client::AWSAuthV4Signer::PayloadSigningPolicy::Never, use_virtual_addressing);
}

#ifdef CUCASCADE_ENABLE_KVIKIO
/// Build an object_store_config from AWS env vars plus the AWS SDK default
/// credential provider chain (so EC2 IMDSv2 IAM roles work automatically).
static cucascade::io::object_store_config make_object_store_config(
  cucascade::io::object_store_config os_cfg)
{
  os_cfg.region = resolve_aws_region();
  if (os_cfg.region.empty()) { os_cfg.region = "us-east-1"; }
  if (char const* ep = std::getenv("AWS_ENDPOINT_URL"); ep != nullptr && ep[0] != '\0') {
    os_cfg.endpoint = ep;
  } else {
    os_cfg.endpoint = "https://s3." + os_cfg.region + ".amazonaws.com";
  }
  if (char const* ca = std::getenv("AWS_CA_BUNDLE"); ca != nullptr && ca[0] != '\0') {
    os_cfg.ca_bundle_path = ca;
  }
  Aws::Auth::DefaultAWSCredentialsProviderChain provider;
  auto const creds = provider.GetAWSCredentials();
  if (!creds.IsEmpty()) {
    os_cfg.access_key    = creds.GetAWSAccessKeyId();
    os_cfg.secret_key    = creds.GetAWSSecretKey();
    os_cfg.session_token = creds.GetSessionToken();
  }
  return os_cfg;
}
#endif

/// List every key under @p prefix ending in ".parquet", sorted.
static std::vector<std::string> list_parquet_objects(Aws::S3::S3Client& client,
                                                     std::string const& bucket,
                                                     std::string const& prefix)
{
  std::vector<std::string> keys;
  Aws::S3::Model::ListObjectsV2Request req;
  req.SetBucket(bucket.c_str());
  if (!prefix.empty()) { req.SetPrefix(prefix.c_str()); }

  bool more = true;
  while (more) {
    auto outcome = client.ListObjectsV2(req);
    if (!outcome.IsSuccess()) {
      throw std::runtime_error("ListObjectsV2 failed for bucket '" + bucket +
                               "': " + outcome.GetError().GetMessage());
    }
    auto const& result = outcome.GetResult();
    for (auto const& obj : result.GetContents()) {
      std::string key = obj.GetKey();
      if (key.size() >= 8 && key.compare(key.size() - 8, 8, ".parquet") == 0) {
        keys.push_back(std::move(key));
      }
    }
    more = result.GetIsTruncated();
    if (more) { req.SetContinuationToken(result.GetNextContinuationToken()); }
  }
  std::sort(keys.begin(), keys.end());
  return keys;
}

/// cucascade::io::rest::request_authorizer backed by the AWS SDK presigner.
/// Presigned URLs carry the auth in the query string, so no headers are
/// returned; the REST reactor appends its Range header without invalidating
/// the signature.
class awssdk_presigned_authorizer final : public cucascade::io::rest::request_authorizer {
 public:
  explicit awssdk_presigned_authorizer(std::shared_ptr<Aws::S3::S3Client> client)
    : _client(std::move(client))
  {
  }

  [[nodiscard]] cucascade::io::rest::authorized_request authorize(
    cucascade::io::rest::object_ref const& obj,
    cucascade::io::rest::request_method method,
    std::chrono::seconds timeout) override
  {
    auto const http_method = method == cucascade::io::rest::request_method::GET
                               ? Aws::Http::HttpMethod::HTTP_GET
                               : Aws::Http::HttpMethod::HTTP_HEAD;
    long long const ttl    = timeout.count() > 0 ? timeout.count() : 60;
    auto url               = _client->GeneratePresignedUrl(
      obj.bucket.c_str(), obj.key.c_str(), http_method, static_cast<uint64_t>(ttl));
    return {std::string(url.c_str(), url.size()), {}};
  }

 private:
  std::shared_ptr<Aws::S3::S3Client> _client;
};

// ---------------------------------------------------------------------------

// One coalesced column-chunk byte range in a specific object.
struct coalesced_range {
  size_t obj_idx;
  size_t offset;
  size_t size;
};

int main(int argc, char** argv)
try {
  if (argc < 6) {
    usage(argv[0]);
    return 1;
  }

  std::string const bucket = argv[1];
  std::string prefix       = argv[2];
  if (prefix == "-") { prefix.clear(); }

  Backend backend;
  Dest dest;
  try {
    backend = parse_backend(argv[3]);
    dest    = parse_dest(argv[4]);
  } catch (std::invalid_argument const& e) {
    std::cerr << e.what() << "\n";
    usage(argv[0]);
    return 1;
  }

  if (backend == Backend::kvikio_rest && !cucascade::io::kvikio_available()) {
    std::cerr << "kvikio_rest backend requires a cuCascade build with CUCASCADE_ENABLE_KVIKIO=ON\n";
    return 1;
  }

  long long num_rows_arg = std::stoll(argv[5]);
  if (num_rows_arg < 0) {
    std::cerr << "num_rows must be >= 0\n";
    return 1;
  }
  size_t num_rows = static_cast<size_t>(num_rows_arg);  // 0 means all

  // Everything after num_rows is either a bare positional n_threads (kept for
  // backward compatibility) or a "key=value" REST config override, any order.
  size_t n_threads = 2;
  cucascade::io::rest::config rest_cfg;
  cucascade::io::object_store_config os_cfg;
  try {
    for (int i = 6; i < argc; ++i) {
      std::string const tok = argv[i];
      auto const eq         = tok.find('=');
      if (eq == std::string::npos) {
        long long const v = std::stoll(tok);
        if (v <= 0) {
          std::cerr << "n_threads must be > 0\n";
          return 1;
        }
        n_threads = static_cast<size_t>(v);
      } else if (!apply_override(
                   tok.substr(0, eq), tok.substr(eq + 1), rest_cfg, os_cfg, n_threads)) {
        std::cerr << "unknown config key: " << tok.substr(0, eq) << "\n";
        usage(argv[0]);
        return 1;
      }
    }
  } catch (std::exception const& e) {
    std::cerr << "bad argument value: " << e.what() << "\n";
    return 1;
  }

  aws_api api;
  auto s3_client = make_s3_client(os_cfg);

  auto keys = list_parquet_objects(*s3_client, bucket, prefix);
  if (keys.empty()) {
    std::cerr << "no .parquet objects under s3://" << bucket << "/" << prefix << "\n";
    return 1;
  }

  std::cout << "Backend: " << argv[3] << "\n"
            << "Dest   : " << argv[4] << "\n"
            << "Bucket : " << bucket << "\n"
            << "Objects: " << keys.size() << "\n";
  for (auto const& k : keys)
    std::cout << "  s3://" << bucket << "/" << k << "\n";
  std::cout << "Rows   : " << (num_rows == 0 ? "all" : std::to_string(num_rows)) << "\n"
            << "Threads: " << n_threads << "\n"
            << "Columns: ";
  for (auto const& c : COLUMNS)
    std::cout << c << "  ";
  std::cout << "\n\n";

  cudaFree(nullptr);

  rmm::mr::cuda_async_memory_resource async_mr;
  rmm::mr::set_current_device_resource(::cuda::mr::any_resource<::cuda::mr::device_accessible>{
    rmm::device_async_resource_ref{async_mr}});

  auto time_ms = [](auto fn) -> double {
    auto t0 = std::chrono::high_resolution_clock::now();
    fn();
    return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0)
      .count();
  };

  // -- Backend / staging setup (untimed) --------------------------------------

  // Host staging pool for the REST reactor's bounce slots (rest and kvikio_rest
  // paths).  Native device_read_async draws 1 MiB bounce blocks per in-flight
  // connection; kvikio_rest_ioctx borrows staging_budget_bytes (default 64 MiB)
  // per reactor up front in start().
  constexpr size_t CHUNKS_PER_SLAB =
    cucascade::memory::fixed_size_host_memory_resource::default_pool_size;
  constexpr size_t BLOCK_BYTES = size_t{1} << 20;
  size_t const default_blocks  = 20 * CHUNKS_PER_SLAB;
  size_t const per_reactor_staging_bytes =
    rest_cfg.staging_budget_bytes == 0 ? (size_t{64} << 20) : rest_cfg.staging_budget_bytes;
  size_t const kvikio_staging_blocks =
    backend == Backend::kvikio_rest
      ? n_threads * ((per_reactor_staging_bytes + BLOCK_BYTES - 1) / BLOCK_BYTES)
      : 0;
  size_t const needed_blocks =
    std::max(n_threads * rest_cfg.max_connections, kvikio_staging_blocks) + CHUNKS_PER_SLAB;
  size_t const pool_blocks   = std::max(default_blocks, needed_blocks);
  size_t const n_slabs       = (pool_blocks + CHUNKS_PER_SLAB - 1) / CHUNKS_PER_SLAB;
  size_t const POOL_CAPACITY = n_slabs * CHUNKS_PER_SLAB * BLOCK_BYTES;

  cucascade::memory::numa_region_pinned_host_memory_resource upstream(0, /*make_portable=*/true);
  cucascade::memory::fixed_size_host_memory_resource host_mr(0,                // device_id
                                                             upstream,         // upstream allocator
                                                             POOL_CAPACITY,    // mem_limit
                                                             POOL_CAPACITY,    // capacity
                                                             BLOCK_BYTES,      // block_size = 1 MiB
                                                             CHUNKS_PER_SLAB,  // pool_size
                                                             1);               // initial_pools
  cucascade::memory::lifetime_domain domain;

  // One io_object per object on the REST ioctx.
  std::shared_ptr<cucascade::io::ioctx> io_ctx;
  std::shared_ptr<cucascade::io::rest::rest_ioctx> native_ctx;
#ifdef CUCASCADE_ENABLE_KVIKIO
  std::shared_ptr<cucascade::io::rest::kvikio_rest_ioctx> kvikio_ctx;
#endif
  std::vector<std::shared_ptr<cucascade::io::io_object>> io_objects;

  {
    std::cout << "REST   : backend=" << argv[3] << "  n_reactors=" << n_threads
              << "  max_connections=" << rest_cfg.max_connections
              << "  ktls=" << ktls_mode_name(rest_cfg.tls.ktls) << "\n";
    if (backend == Backend::rest) {
      if (rest_cfg.tls.ca_file.empty()) {
        if (char const* ca = std::getenv("AWS_CA_BUNDLE"); ca != nullptr && ca[0] != '\0') {
          rest_cfg.tls.ca_file = ca;
        }
      }
      auto authorizer = std::make_shared<awssdk_presigned_authorizer>(s3_client);
      auto rest_ctx   = std::make_shared<cucascade::io::rest::rest_reactor::reactor_context>(
        std::move(rest_cfg), std::move(authorizer), &host_mr);
      native_ctx =
        std::make_shared<cucascade::io::rest::rest_ioctx>(n_threads, std::move(rest_ctx));
      io_ctx = native_ctx;
    } else {
#ifdef CUCASCADE_ENABLE_KVIKIO
      auto resolved_os = make_object_store_config(std::move(os_cfg));
      kvikio_ctx       = cucascade::io::rest::kvikio_rest_ioctx::create(
        n_threads, rest_cfg, resolved_os, &host_mr, &domain);
      io_ctx = kvikio_ctx;
#else
      throw std::runtime_error("kvikio_rest backend requires CUCASCADE_ENABLE_KVIKIO=ON");
#endif
    }
    io_ctx->start();
    io_objects.reserve(keys.size());
    for (auto const& key : keys)
      io_objects.push_back(io_ctx->open_io_object("s3://" + bucket + "/" + key));
  }

  auto object_size      = [&](size_t obj_idx) -> size_t { return io_objects[obj_idx]->size(); };
  auto host_read_footer = [&](size_t obj_idx, size_t offset, size_t size, uint8_t* dst) {
    io_ctx->host_read(*io_objects[obj_idx], offset, size, dst);
  };

  auto scan_opts = cudf::io::parquet_reader_options::builder().column_names(COLUMNS).build();

  // Per-object (untimed): probe the footer through the backend's own reads, then
  // run hybrid_scan to collect the byte ranges the selected columns touch.  The
  // num_rows budget is consumed in object order.
  std::vector<coalesced_range> ranges;
  size_t total_range_bytes = 0;
  int64_t accumulated_rows = 0;

  for (size_t obj_idx = 0; obj_idx < keys.size(); ++obj_idx) {
    std::vector<uint8_t> footer_buf;
    {
      auto file_size = object_size(obj_idx);
      cudf::io::parquet::file_ender_s ender{};
      host_read_footer(
        obj_idx, file_size - sizeof(ender), sizeof(ender), reinterpret_cast<uint8_t*>(&ender));
      footer_buf.resize(ender.footer_len);
      host_read_footer(
        obj_idx, file_size - sizeof(ender) - ender.footer_len, ender.footer_len, footer_buf.data());
    }

    cudf::io::parquet::experimental::hybrid_scan_reader scanner{
      {footer_buf.data(), footer_buf.size()}, scan_opts};
    auto const metadata_holder = scanner.parquet_metadata();
    auto const& file_metadata  = cucascade::bench::file_metadata(metadata_holder);

    std::vector<cudf::size_type> selected_row_groups;
    if (num_rows == 0) {
      selected_row_groups = scanner.all_row_groups(scan_opts);
    } else if (accumulated_rows < static_cast<int64_t>(num_rows)) {
      for (cudf::size_type i = 0;
           i < static_cast<cudf::size_type>(file_metadata.row_groups.size()) &&
           accumulated_rows < static_cast<int64_t>(num_rows);
           ++i) {
        selected_row_groups.push_back(i);
        accumulated_rows += file_metadata.row_groups[static_cast<size_t>(i)].num_rows;
      }
    }

    auto byte_ranges = scanner.all_column_chunks_byte_ranges(selected_row_groups, scan_opts);
    std::sort(byte_ranges.begin(), byte_ranges.end(), [](auto const& a, auto const& b) {
      return a.offset() < b.offset();
    });
    std::vector<cudf::io::text::byte_range_info> coalesced;
    coalesced.reserve(byte_ranges.size());
    for (auto const& br : byte_ranges) {
      if (br.size() <= 0) continue;
      if (!coalesced.empty()) {
        auto& back       = coalesced.back();
        int64_t back_end = back.offset() + back.size();
        if (br.offset() <= back_end) {
          int64_t br_end = br.offset() + br.size();
          if (br_end > back_end)
            back = cudf::io::text::byte_range_info{back.offset(), br_end - back.offset()};
          continue;
        }
      }
      coalesced.push_back(br);
    }

    for (auto const& br : coalesced) {
      ranges.push_back(
        coalesced_range{obj_idx, static_cast<size_t>(br.offset()), static_cast<size_t>(br.size())});
      total_range_bytes += static_cast<size_t>(br.size());
    }
  }

  if (ranges.empty()) {
    std::cerr << "hybrid scan produced no byte ranges\n";
    return 1;
  }

  std::cout << "Hybrid scan: " << ranges.size() << " byte range(s), " << std::fixed
            << std::setprecision(2) << static_cast<double>(total_range_bytes) / (1024.0 * 1024.0)
            << " MiB total\n\n";

  // Per-range destination buffers (untimed).  host → pinned; device → rmm.
  // The REST reactor-staged device_read_async manages its own host bounce slots
  // internally, so no caller-supplied staging buffer is needed.
  rmm::cuda_stream alloc_stream;
  std::vector<uint8_t*> dsts(ranges.size(), nullptr);
  std::vector<void*> host_bufs;              // owned pinned allocations (host dest only)
  std::vector<rmm::device_buffer> dev_bufs;  // owned device allocations
  bool const need_stage = false;

  if (dest == Dest::host) {
    host_bufs.reserve(ranges.size());
    for (size_t i = 0; i < ranges.size(); ++i) {
      void* p = upstream.allocate_sync(ranges[i].size);
      host_bufs.push_back(p);
      dsts[i] = static_cast<uint8_t*>(p);
    }
  } else {
    dev_bufs.reserve(ranges.size());
    for (size_t i = 0; i < ranges.size(); ++i) {
      dev_bufs.emplace_back(ranges[i].size, alloc_stream);
      dsts[i] = static_cast<uint8_t*>(dev_bufs[i].data());
    }
    alloc_stream.synchronize();
    if (need_stage) {
      host_bufs.reserve(ranges.size());
      for (size_t i = 0; i < ranges.size(); ++i)
        host_bufs.push_back(upstream.allocate_sync(ranges[i].size));
    }
  }

  // Settle delay so the reactors finish spinning up before the timed run.
  std::this_thread::sleep_for(std::chrono::milliseconds(1200));

  size_t const n_threads_eff = std::min(n_threads, ranges.size());
  std::cout << "Read   : " << n_threads_eff << " worker thread(s)\n\n";

  // -- Timed run --------------------------------------------------------------
  //
  // Partition the coalesced ranges into contiguous [lo, hi) slices, one per
  // worker.  Each worker starts its reads then blocks on
  // them at the end, so the region measures overlapped in-flight I/O.

  double ms = time_ms([&] {
    cucascade::bench::read_in_parallel(ranges.size(), n_threads_eff, [&](size_t lo, size_t hi) {
      using cucascade::bench::concurrent_sender_batch;
      rmm::cuda_stream stream;

      if (dest == Dest::host) {
        // Vector I/O: one host_readv_async_io per object, over that object's
        // slices.  Slice vectors must outlive the in-flight operations.
        std::vector<std::vector<cucascade::io::slice>> seg_sets;
        size_t cur_obj = SIZE_MAX;
        for (size_t i = lo; i < hi; ++i) {
          auto const& r = ranges[i];
          if (r.obj_idx != cur_obj) {
            seg_sets.emplace_back();
            cur_obj = r.obj_idx;
          }
          seg_sets.back().push_back(cucascade::io::slice{r.offset, r.size, dsts[i]});
        }
        concurrent_sender_batch batch(seg_sets.size());
        size_t set = 0;
        cur_obj    = SIZE_MAX;
        for (size_t i = lo; i < hi; ++i) {
          if (ranges[i].obj_idx != cur_obj) {
            cur_obj              = ranges[i].obj_idx;
            auto& seg            = seg_sets[set];
            std::size_t expected = 0;
            for (auto const& slice : seg) {
              expected += slice.size();
            }
            batch.start(set,
                        expected,
                        io_ctx->host_readv_async_io(*io_objects[cur_obj],
                                                    std::span<cucascade::io::slice const>(seg)));
            ++set;
          }
        }
        batch.wait();
      } else {
        // Reactor-staged device read: one device_read_async per range (the
        // reactor manages its own pinned bounce slots).
        concurrent_sender_batch batch(hi - lo);
        for (size_t i = lo; i < hi; ++i) {
          auto const& r = ranges[i];
          batch.start(
            i - lo,
            r.size,
            io_ctx->device_read_async(*io_objects[r.obj_idx], r.offset, r.size, dsts[i], stream));
        }
        batch.wait();
        stream.synchronize();
      }
    });
  });

  double const gib   = static_cast<double>(total_range_bytes) / (1024.0 * 1024.0 * 1024.0);
  double const gib_s = gib / (ms / 1000.0);
  std::cout << std::fixed << std::setprecision(1) << ms << " ms  " << std::setprecision(2) << gib_s
            << " GiB/s\n";

  cucascade::io::rest::transport_stats st{};
  if (native_ctx) {
    st = native_ctx->stats();
  }
#ifdef CUCASCADE_ENABLE_KVIKIO
  else if (kvikio_ctx) {
    st = kvikio_ctx->stats();
  }
#endif
  std::cout << "Stats  : gets=" << st.gets << "  get_bytes=" << st.get_bytes
            << "  h2d_copies=" << st.h2d_copies << "  staging_waits=" << st.staging_waits
            << "  retries=" << st.retries << "  ktls_sessions=" << st.ktls_sessions
            << "  userspace_tls=" << st.userspace_tls_sessions
            << "  ktls_fallbacks=" << st.ktls_fallbacks << "  reused=" << st.reused << "\n";

  for (size_t i = 0; i < host_bufs.size(); ++i)
    upstream.deallocate_sync(host_bufs[i], ranges[i].size);

  io_objects.clear();
  if (io_ctx) {
    io_ctx->shutdown();
    io_ctx.reset();
  }
  native_ctx.reset();
#ifdef CUCASCADE_ENABLE_KVIKIO
  kvikio_ctx.reset();
#endif
  return 0;
} catch (std::exception const& e) {
  std::cerr << "benchmark failed: " << e.what() << '\n';
  return 1;
}
