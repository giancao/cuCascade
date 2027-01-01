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

// Compiled with -Dkvikio=cucascade_kvikio (cmake/kvikio_private.cmake): every `kvikio`
// reference below, and in KvikIO's headers, names the private static copy.

#include "io/detail/kvikio_adapter.hpp"

#include <cucascade/error.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/config.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/rest/kvikio_rest_ioctx.hpp>
#include <cucascade/io/rest/rest_ioctx.hpp>
#include <cucascade/io/rest/rest_reactor.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_context.hpp>

#include <stdexec/execution.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace cucascade::io::rest {

namespace kx      = kvikio::experimental;
namespace adapter = cucascade::io::detail::kvikio_adapter;

namespace {

constexpr char const* k_tag                        = "kvikio_rest_ioctx";
constexpr std::uint64_t k_staging_warn_sample_mask = 63U;  // check every 64 pure-device batches
constexpr std::uint64_t k_staging_warn_live_waits  = 8U;   // warn mid-run on sustained waits

// A callback may request shutdown before throwing. Preserve its own exception
// through the transport's cancellation sweep, even if it looks like a close error.
template <typename Callback, typename Arg>
decltype(auto) invoke_control_callback(std::exception_ptr& first,
                                       Callback const& callback,
                                       Arg&& arg)
{
  io::detail::defer_destroy_scope const guard;
  try {
    return callback(std::forward<Arg>(arg));
  } catch (...) {
    if (!first) { first = std::current_exception(); }
    throw;
  }
}

[[nodiscard]] bool has_ascii_prefix_ci(std::string_view value, std::string_view prefix) noexcept
{
  if (value.size() < prefix.size()) { return false; }
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    auto const a = static_cast<unsigned char>(value[i]);
    auto const b = static_cast<unsigned char>(prefix[i]);
    if (std::tolower(a) != std::tolower(b)) { return false; }
  }
  return true;
}

[[nodiscard]] kx::TlsVersionBound to_kvikio_tls_version(tls::version_bound v) noexcept
{
  switch (v) {
    case tls::version_bound::tls1_2: return kx::TlsVersionBound::TLS_1_2;
    case tls::version_bound::tls1_3: return kx::TlsVersionBound::TLS_1_3;
  }
  return kx::TlsVersionBound::TLS_1_2;
}

[[nodiscard]] kx::KtlsMode to_kvikio_ktls(tls::ktls_mode mode) noexcept
{
  switch (mode) {
    case tls::ktls_mode::prefer: return kx::KtlsMode::PREFER;
    case tls::ktls_mode::require: return kx::KtlsMode::REQUIRE;
    case tls::ktls_mode::disable: return kx::KtlsMode::DISABLE;
  }
  return kx::KtlsMode::PREFER;
}

[[nodiscard]] kx::HttpTlsUserSpaceRx to_kvikio_fallback_rx(tls::user_space_rx rx) noexcept
{
  switch (rx) {
    case tls::user_space_rx::record_layer: return kx::HttpTlsUserSpaceRx::RECORD_LAYER;
    case tls::user_space_rx::library: return kx::HttpTlsUserSpaceRx::LIBRARY;
  }
  return kx::HttpTlsUserSpaceRx::RECORD_LAYER;
}

[[nodiscard]] kx::HttpRecvPlacement to_kvikio_placement(tls::recv_placement p) noexcept
{
  switch (p) {
    case tls::recv_placement::automatic: return kx::HttpRecvPlacement::AUTOMATIC;
    case tls::recv_placement::inline_: return kx::HttpRecvPlacement::INLINE;
    case tls::recv_placement::iowq: return kx::HttpRecvPlacement::IOWQ;
  }
  return kx::HttpRecvPlacement::AUTOMATIC;
}

[[nodiscard]] kx::HttpWaitMode to_kvikio_wait_mode(reactor_wait_mode mode) noexcept
{
  switch (mode) {
    case reactor_wait_mode::epoll: return kx::HttpWaitMode::EPOLL;
    case reactor_wait_mode::uring: return kx::HttpWaitMode::URING;
  }
  return kx::HttpWaitMode::EPOLL;
}

[[nodiscard]] kx::HttpTlsOptions to_kvikio_tls(config const& cfg, object_store_config const& os)
{
  tls::config eff = cfg.effective_tls();
  if (!os.ca_bundle_path.empty()) { eff.ca_file = os.ca_bundle_path; }
  if (!os.tls_verify) { eff.verify = false; }

  kx::HttpTlsOptions out{};
  out.min_version = to_kvikio_tls_version(eff.min_version);
  if (eff.max_version.has_value()) { out.max_version = to_kvikio_tls_version(*eff.max_version); }
  out.ktls                       = to_kvikio_ktls(eff.ktls);
  out.fallback_rx                = to_kvikio_fallback_rx(eff.fallback_rx);
  out.recv_placement             = to_kvikio_placement(eff.placement);
  out.expect_no_pad              = eff.expect_no_pad;
  out.verify                     = eff.verify;
  out.ca_file                    = eff.ca_file;
  out.ca_dir                     = eff.ca_dir;
  out.ca_blob                    = eff.ca_blob;
  out.ciphersuites               = eff.ciphersuites;
  out.cipher_list                = eff.cipher_list;
  out.groups                     = eff.groups;
  out.sni_override               = eff.sni_override;
  out.alpn_http11                = eff.alpn_http11;
  out.session_cache              = eff.session_cache;
  out.session_cache_per_endpoint = eff.session_cache_per_endpoint;
  out.max_connection_bytes       = eff.max_connection_bytes;
  out.allow_tls13_without_rekey  = eff.allow_tls13_without_rekey;
  out.client_cert_file           = eff.client_cert_file;
  out.client_key_file            = eff.client_key_file;
  out.keylog_env                 = eff.keylog_env;
  return out;
}

[[nodiscard]] std::shared_ptr<kx::RequestAuthorizer> make_kvikio_authorizer(
  object_store_config const& os)
{
  bool const any_set =
    !os.endpoint.empty() || !os.region.empty() || !os.access_key.empty() || !os.secret_key.empty();
  if (!any_set) { return nullptr; }
  if (os.endpoint.empty() || os.region.empty() || os.access_key.empty() || os.secret_key.empty()) {
    throw credential_error(
      "kvikio_rest_ioctx: incomplete object_store_config "
      "(endpoint, region, access_key, secret_key are all required for S3)");
  }

  kx::S3Credentials creds{};
  creds.access_key_id     = os.access_key;
  creds.secret_access_key = os.secret_key;
  creds.session_token     = os.session_token;

  try {
    switch (os.s3_signing_mode) {
      case object_store_config::signing_mode::header:
        return std::make_shared<kx::SigV4HeaderAuthorizer>(
          std::move(creds), os.region, os.endpoint);
      case object_store_config::signing_mode::presigned:
        return std::make_shared<kx::SigV4PresignedAuthorizer>(
          std::move(creds), os.region, os.endpoint);
    }
  } catch (kx::CredentialError const& e) {
    throw credential_error(e.what());
  }
  throw std::invalid_argument("kvikio_rest_ioctx: unknown s3_signing_mode");
}

[[nodiscard]] kx::HttpOptions make_base_http_options(
  std::size_t n_reactors,
  config const& cfg,
  object_store_config const& os,
  std::shared_ptr<kx::RequestAuthorizer> authorizer)
{
  kx::HttpOptions out{};
  out.max_connections             = cfg.max_connections;
  out.queue_depth                 = cfg.queue_depth;
  out.receive_buffer_bytes        = cfg.receive_buffer_bytes;
  out.max_recv_iovecs             = cfg.max_recv_iovecs;
  out.recv_waitall                = cfg.recv_waitall;
  out.conn_max_age                = cfg.conn_max_age;
  out.upkeep_http1                = cfg.upkeep_http1;
  out.upkeep_interval             = cfg.upkeep_interval;
  out.connect_timeout             = cfg.connect_timeout;
  out.request_timeout_s           = cfg.request_timeout_s;
  out.stall_speed_limit_bytes     = cfg.stall_speed_limit_bytes;
  out.stall_time_s                = cfg.stall_time_s;
  out.keepalive_idle_s            = cfg.keepalive_idle_s;
  out.keepalive_interval_s        = cfg.keepalive_interval_s;
  out.keepalive_count             = cfg.keepalive_count;
  out.so_rcvbuf                   = cfg.so_rcvbuf;
  out.so_sndbuf                   = cfg.so_sndbuf;
  out.busy_poll_us                = cfg.busy_poll_us;
  out.tcp_user_timeout_ms         = cfg.tcp_user_timeout_ms;
  out.min_mtu                     = cfg.min_mtu;
  out.mtu_reject_max_attempts     = cfg.mtu_reject_max_attempts;
  out.close_with_rst              = cfg.close_with_rst;
  out.wait_mode                   = to_kvikio_wait_mode(cfg.wait_mode);
  out.sqpoll                      = cfg.sqpoll;
  out.single_issuer               = cfg.single_issuer;
  out.defer_taskrun               = cfg.defer_taskrun;
  out.register_ring_fd            = cfg.register_ring_fd;
  out.iowq_max_unbound            = cfg.iowq_max_unbound;
  out.iowq_max_bound              = cfg.iowq_max_bound;
  out.min_segment_bytes           = cfg.min_segment_bytes;
  out.max_segment_bytes           = cfg.max_segment_bytes;
  out.fan_out                     = cfg.fan_out;
  out.copy_poll_interval          = cfg.copy_poll_interval;
  out.hold_slot_during_copy       = cfg.hold_slot_during_copy;
  out.max_retry_attempts          = cfg.max_retry_attempts;
  out.max_auth_retry_attempts     = cfg.max_auth_retry_attempts;
  out.retry_backoff_base          = cfg.retry_backoff_base;
  out.retry_jitter                = cfg.retry_jitter;
  out.honor_retry_after           = cfg.honor_retry_after;
  out.num_reactors                = n_reactors;
  out.cpus                        = cfg.cpus;
  out.interface                   = cfg.interface;
  out.pin_to_irq_cpus             = cfg.pin_to_irq_cpus;
  out.raise_reactor_priority      = cfg.raise_reactor_priority;
  out.dns_ttl                     = cfg.dns_ttl;
  out.dns_accumulate              = cfg.dns_accumulate;
  out.dns_max_addresses           = cfg.dns_max_addresses;
  out.tls                         = to_kvikio_tls(cfg, os);
  out.authorizer                  = std::move(authorizer);
  out.footer_probe_bytes          = cfg.footer_probe_bytes;
  out.list_max_matches            = cfg.list_max_matches;
  out.list_max_scanned            = cfg.list_max_scanned;
  out.footer_resolve_max_inflight = (cfg.footer_resolve_max_inflight == config::footer_resolve_auto)
                                      ? kx::HttpOptions::footer_resolve_auto
                                      : cfg.footer_resolve_max_inflight;
  out.footer_resolve_stash_budget = (cfg.footer_resolve_stash_budget == config::footer_resolve_auto)
                                      ? kx::HttpOptions::footer_resolve_auto
                                      : cfg.footer_resolve_stash_budget;
  return out;
}

/// Resolve the effective HTTP reactor count (resolving @p n_reactors == 0 from
/// KvikIO's NIC IRQ planner without spawning threads or touching CUDA) and the
/// exact per-reactor block count for @p block_size.
struct staging_plan {
  std::size_t effective_reactors{0};
  std::size_t blocks_per_reactor{0};
  std::size_t total_blocks{0};
  std::size_t total_bytes{0};
};

[[nodiscard]] staging_plan compute_staging_plan(std::size_t n_reactors,
                                                config const& cfg,
                                                std::size_t block_size)
{
  if (block_size == 0 || (block_size % IO_BLOCK_SIZE != 0)) {
    throw std::invalid_argument(
      "kvikio_rest_ioctx: host memory resource block size must be a non-zero multiple of 4 KiB");
  }

  if (cfg.staging_budget_bytes < block_size) {
    throw std::invalid_argument(
      "kvikio_rest_ioctx: staging_budget_bytes must cover at least one HOST block per reactor");
  }
  std::size_t const blocks_per_reactor = cfg.staging_budget_bytes / block_size;

  std::vector<adapter::dynamic_staging_domain_binding> bindings;
  bindings.push_back(adapter::dynamic_staging_domain_binding{
    .transport                  = kx::HostStagingTransportKind::HTTP,
    .device_id                  = -1,
    .mr                         = nullptr,
    .block_bytes                = block_size,
    .initial_blocks_per_reactor = blocks_per_reactor,
  });

  kx::IoContextOptions probe{};
  probe.transport    = kx::TransportPolicy::IO_URING;
  probe.enable_local = false;
  probe.http         = make_base_http_options(n_reactors, cfg, object_store_config{}, nullptr);
  probe.host_staging_allocator =
    std::make_shared<adapter::dynamic_host_staging_allocator>(std::move(bindings));

  std::size_t const total_bytes        = kx::IoContext::planned_host_staging_bytes(probe);
  std::size_t const total_blocks       = total_bytes / block_size;
  std::size_t const effective_reactors = total_blocks / blocks_per_reactor;

  return staging_plan{
    .effective_reactors = effective_reactors,
    .blocks_per_reactor = blocks_per_reactor,
    .total_blocks       = total_blocks,
    .total_bytes        = total_bytes,
  };
}

[[nodiscard]] transport_stats to_transport_stats(kx::HttpTransportStats const& s) noexcept
{
  transport_stats out{};
  out.requests_started       = s.requests_started;
  out.gets                   = s.gets;
  out.get_bytes              = s.get_bytes;
  out.heads                  = s.heads;
  out.control_requests       = s.control_requests;
  out.warmups                = s.warmups;
  out.upkeeps                = s.upkeeps;
  out.retries                = s.retries;
  out.auth_retries           = s.auth_retries;
  out.stale_retries          = s.stale_retries;
  out.failures               = s.failures;
  out.h2d_copies             = s.h2d_copies;
  out.staging_waits          = s.staging_waits;
  out.passes                 = s.passes;
  out.waits                  = s.waits;
  out.max_inflight           = s.max_inflight;
  out.established            = s.established;
  out.responses_2xx          = s.responses_2xx;
  out.responses_3xx          = s.responses_3xx;
  out.responses_4xx          = s.responses_4xx;
  out.responses_5xx          = s.responses_5xx;
  out.connects               = s.connects;
  out.connect_failures       = s.connect_failures;
  out.handshakes             = s.handshakes;
  out.ktls_sessions          = s.ktls_sessions;
  out.userspace_tls_sessions = s.userspace_tls_sessions;
  out.ktls_fallbacks         = s.ktls_fallbacks;
  out.reused                 = s.reused;
  out.closed                 = s.closed;
  out.idle_closes            = s.idle_closes;
  out.dead_closes            = s.dead_closes;
  out.stale_failures         = s.stale_failures;
  out.sends                  = s.sends;
  out.recvs                  = s.recvs;
  out.bytes_sent             = s.bytes_sent;
  out.recv_direct_bytes      = s.recv_direct_bytes;
  out.recv_scratch_bytes     = s.recv_scratch_bytes;
  out.timeouts               = s.timeouts;
  out.stalls                 = s.stalls;
  out.net_errors             = s.net_errors;
  out.control_records        = s.control_records;
  out.mtu_rejects            = s.mtu_rejects;
  out.mtu_fallbacks          = s.mtu_fallbacks;
  out.mss_min                = s.mss_min;
  out.mss_max                = s.mss_max;
  return out;
}

/// Zero-copy bridge holding KvikIO's footer-resolve budget lease behind
/// cuCascade's @c shared_byte_span so dropping the span releases the lease.
struct kvikio_footer_lease {
  std::shared_ptr<std::byte const> owner;
  std::span<std::uint8_t const> view;
};

[[nodiscard]] shared_byte_span wrap_footer_lease(std::shared_ptr<std::byte const> owner,
                                                 std::span<std::byte const> footer)
{
  if (owner == nullptr || footer.empty()) { return nullptr; }
  auto lease = std::make_shared<kvikio_footer_lease>(
    kvikio_footer_lease{std::move(owner),
                        std::span<std::uint8_t const>{
                          reinterpret_cast<std::uint8_t const*>(footer.data()), footer.size()}});
  auto const* view_ptr = &lease->view;
  return shared_byte_span(std::move(lease), view_ptr);
}

struct staging_release_guard {
  exec::invocable<void() noexcept> on_release;
  bool armed{false};

  ~staging_release_guard() noexcept
  {
    if (armed && on_release) { on_release(); }
  }
};

}  // namespace

struct kvikio_rest_ioctx::impl {
  // Declared before ctx_owner and allocator_owner so terminal release runs ONLY
  // after kx::IoContext stops/joins every worker and returns all borrowed blocks.
  staging_release_guard release;
  adapter::submission_tracker tracker;
  std::shared_ptr<void> authorizer_owner;
  std::shared_ptr<void> allocator_owner;
  std::shared_ptr<void> ctx_owner;

  [[nodiscard]] std::shared_ptr<kx::RequestAuthorizer> authorizer() const noexcept
  {
    return std::static_pointer_cast<kx::RequestAuthorizer>(authorizer_owner);
  }
  [[nodiscard]] std::shared_ptr<adapter::dynamic_host_staging_allocator> allocator() const noexcept
  {
    return std::static_pointer_cast<adapter::dynamic_host_staging_allocator>(allocator_owner);
  }
  [[nodiscard]] std::shared_ptr<kx::IoContext> ctx() const noexcept
  {
    return std::static_pointer_cast<kx::IoContext>(ctx_owner);
  }
  [[nodiscard]] kx::IoContext* ctx_raw() const noexcept
  {
    return static_cast<kx::IoContext*>(ctx_owner.get());
  }
};

std::vector<int> planned_reactor_cpus(io_provider_type provider,
                                      std::size_t n_reactors,
                                      config const& cfg)
{
  if (provider == io_provider_type::native) { return planned_reactor_cpus(n_reactors, cfg); }
  return kx::planned_http_reactor_cpus(
    make_base_http_options(n_reactors, cfg, object_store_config{}, nullptr));
}

std::size_t kvikio_rest_ioctx::planned_host_staging_bytes(
  std::size_t n_reactors,
  config const& cfg,
  cucascade::memory::fixed_size_host_memory_resource const* host_mr)
{
  cfg.validate();
  if (host_mr == nullptr) { return 0; }
  return compute_staging_plan(n_reactors, cfg, host_mr->get_block_size()).total_bytes;
}

std::shared_ptr<kvikio_rest_ioctx> kvikio_rest_ioctx::create(
  std::size_t n_reactors,
  config const& cfg,
  object_store_config const& object_store,
  cucascade::memory::fixed_size_host_memory_resource* host_mr,
  cucascade::memory::lifetime_domain* domain)
{
  adapter::forward_kvikio_logs(k_tag);
  cfg.validate();

  auto* dom = domain;
  if (host_mr != nullptr) {
    auto* mr_domain = host_mr->get_lifetime_domain();
    if (mr_domain == nullptr) {
      if (dom == nullptr) {
        throw std::invalid_argument(
          "kvikio_rest_ioctx: standalone host_mr requires an explicit lifetime_domain");
      }
    } else if (dom == nullptr) {
      dom = mr_domain;
    } else if (dom != mr_domain) {
      throw std::invalid_argument(
        "kvikio_rest_ioctx: lifetime_domain does not match host_mr's owning "
        "memory_reservation_manager");
    }
    if (dom == &cucascade::memory::lifetime_domain::fallback()) {
      throw std::invalid_argument(
        "kvikio_rest_ioctx: GPU staging cannot bind to lifetime_domain::fallback()");
    }
  }
  if (dom == nullptr) { dom = &cucascade::memory::lifetime_domain::fallback(); }
  dom->ensure_reaper_started();

  std::size_t const block_size = (host_mr != nullptr) ? host_mr->get_block_size() : 0;
  if (block_size != 0 && (block_size % IO_BLOCK_SIZE != 0)) {
    throw std::invalid_argument(
      "kvikio_rest_ioctx: host memory resource block size must be a non-zero multiple of 4 KiB");
  }

  auto authorizer = make_kvikio_authorizer(object_store);

  // Validate full KvikIO HttpOptions (and staging plan when host_mr != nullptr)
  // eagerly at create() time without borrowing blocks or starting threads.
  auto http_opts = make_base_http_options(n_reactors, cfg, object_store, authorizer);
  http_opts.validate();
  std::shared_ptr<adapter::dynamic_host_staging_allocator> allocator;
  if (host_mr != nullptr) {
    auto const plan = compute_staging_plan(n_reactors, cfg, block_size);
    std::vector<adapter::dynamic_staging_domain_binding> bindings;
    bindings.push_back(adapter::dynamic_staging_domain_binding{
      .transport                  = kx::HostStagingTransportKind::HTTP,
      .device_id                  = -1,
      .mr                         = host_mr,
      .block_bytes                = block_size,
      .initial_blocks_per_reactor = plan.blocks_per_reactor,
    });
    allocator = std::make_shared<adapter::dynamic_host_staging_allocator>(std::move(bindings));
  }

  bool const has_auth = (authorizer != nullptr);
  auto* raw           = new kvikio_rest_ioctx(
    passkey{}, n_reactors, cfg, object_store, host_mr, block_size, dom, has_auth);
  raw->_impl->authorizer_owner = std::move(authorizer);
  raw->_impl->allocator_owner  = std::move(allocator);
  return std::shared_ptr<kvikio_rest_ioctx>(raw, &kvikio_rest_ioctx::custom_delete);
}

kvikio_rest_ioctx::kvikio_rest_ioctx(passkey,
                                     std::size_t n_reactors,
                                     config const& cfg,
                                     object_store_config const& object_store,
                                     cucascade::memory::fixed_size_host_memory_resource* host_mr,
                                     std::size_t staging_block_size,
                                     cucascade::memory::lifetime_domain* domain,
                                     bool has_authorizer)
  : _n_reactors(n_reactors),
    _config(cfg),
    _object_store(object_store),
    _host_mr(host_mr),
    _staging_block_size(staging_block_size),
    _lifetime_domain(domain),
    _has_authorizer(has_authorizer),
    _impl(std::make_unique<impl>())
{
  _destroy_node.self = this;
  _close_node.self   = this;
  if (_lifetime_domain != nullptr) { _lifetime_domain->acquire_borrow(); }
}

kvikio_rest_ioctx::~kvikio_rest_ioctx()
{
  this->pre_destroy();
  shutdown();
  _impl.reset();
  if (_lifetime_domain != nullptr) { _lifetime_domain->release_borrow(); }
}

void kvikio_rest_ioctx::custom_delete(kvikio_rest_ioctx* ptr) noexcept
{
  if (ptr == nullptr) { return; }
  if (io::detail::in_defer_destroy_scope() && ptr->_lifetime_domain != nullptr &&
      !ptr->_lifetime_domain->on_reaper_thread()) {
    adapter::record_deferred_destroy();
    ptr->_destroy_node.self    = ptr;
    ptr->_destroy_node.destroy = [](cucascade::memory::deferred_destroy_node* node) noexcept {
      auto* holder = static_cast<destroy_node*>(node);
      delete holder->self;
    };
    ptr->_lifetime_domain->enqueue_deferred_destroy(&ptr->_destroy_node);
    return;
  }
  delete ptr;
}

kvikio_rest_ioctx::staging_usage::staging_usage(ioctx const& context) noexcept
{
  if (auto const* self = dynamic_cast<kvikio_rest_ioctx const*>(&context)) {
    _allocator = self->_impl->allocator_owner;
  }
}

std::size_t kvikio_rest_ioctx::staging_usage::bytes() const noexcept
{
  auto alloc =
    std::static_pointer_cast<adapter::dynamic_host_staging_allocator const>(_allocator.lock());
  return alloc ? alloc->held_bytes() : 0;
}

void kvikio_rest_ioctx::on_staging_release(ioctx& context,
                                           exec::invocable<void() noexcept> observer)
{
  auto* self = dynamic_cast<kvikio_rest_ioctx*>(&context);
  if (!self || !self->_host_mr || !observer) {
    throw std::invalid_argument(
      "staging release requires a staged KvikIO REST context and observer");
  }
  std::unique_lock lock(self->_lifecycle_mtx);
  if (self->_state != lifecycle_state::constructed || self->_impl->release.on_release) {
    throw std::logic_error("register the staging release observer once before start");
  }
  self->_impl->release.on_release = std::move(observer);
}

void kvikio_rest_ioctx::start()
{
  std::unique_lock<std::shared_mutex> lock(_lifecycle_mtx);
  if (_state == lifecycle_state::closed) {
    throw std::logic_error("kvikio_rest_ioctx: cannot start() after shutdown()");
  }
  if (_state == lifecycle_state::running) { return; }

  kx::IoContextOptions opts{};
  opts.transport    = kx::TransportPolicy::IO_URING;
  opts.enable_local = false;
  opts.http = make_base_http_options(_n_reactors, _config, _object_store, _impl->authorizer());

  std::size_t effective_reactors = _n_reactors;
  if (_host_mr != nullptr) {
    auto const plan             = compute_staging_plan(_n_reactors, _config, _staging_block_size);
    effective_reactors          = plan.effective_reactors;
    opts.host_staging_allocator = _impl->allocator();
    if (_n_reactors == 0 && effective_reactors > 0) {
      opts.http->num_reactors = effective_reactors;
      if (opts.http->fan_out > effective_reactors) { opts.http->fan_out = effective_reactors; }
    }
  } else {
    // 0-GPU host-only context: zero budget, zero dynamic allocator -> zero CUDA calls.
    opts.http->host_staging.budget_bytes = 0;
  }

  std::shared_ptr<kx::IoContext> ctx;
  try {
    ctx = std::make_shared<kx::IoContext>(std::move(opts));
  } catch (kx::CudaError const& e) {
    auto const status = adapter::cu_result_to_cuda_error(e.code());
    throw cuda_status_error(status,
                            "kvikio_rest_ioctx: failed to initialize KvikIO context (CUresult=" +
                              std::to_string(static_cast<int>(e.code())) + "): " + e.what());
  }

  // Failed starts roll back their provisional charge at the caller and unbind the
  // allocator inside KvikIO. Only a successfully started context arms terminal release.
  if (_host_mr != nullptr) { _impl->release.armed = true; }
  _impl->ctx_owner = std::move(ctx);
  _effective_reactors.store(effective_reactors, std::memory_order_release);
  _state = lifecycle_state::running;
}

namespace {

void maybe_warn_staging_contention(kx::IoContext const& ctx,
                                   config const& cfg,
                                   std::atomic<std::size_t> const& effective_reactors,
                                   std::atomic<bool>& warned,
                                   bool is_shutdown) noexcept
{
  if (warned.load(std::memory_order_relaxed)) { return; }

  auto const st             = ctx.http_stats();
  std::uint64_t const floor = is_shutdown ? 1U : k_staging_warn_live_waits;
  if (st.staging_waits < floor) { return; }
  if (warned.exchange(true, std::memory_order_acq_rel)) { return; }

  std::size_t const held_bytes = ctx.host_staging_bytes();
  std::size_t const reactors   = effective_reactors.load(std::memory_order_acquire);
  CUCASCADE_LOG_WARN(
    "kvikio_rest_ioctx: pure-device HTTP reads experienced {} staging wait(s) across {} H2D "
    "copies ({} GETs; currently held pinned staging = {} bytes / {} MiB across {} reactor(s), "
    "initial staging_budget_bytes = {} bytes / {} MiB per reactor); shared HOST memory pool was "
    "exhausted under dynamic staging demand — consider increasing HOST memory capacity or enabling "
    "fs_cache",
    st.staging_waits,
    st.h2d_copies,
    st.gets,
    held_bytes,
    held_bytes >> 20,
    reactors,
    cfg.staging_budget_bytes,
    cfg.staging_budget_bytes >> 20);
}

}  // namespace

void kvikio_rest_ioctx::shutdown() noexcept
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::unique_lock<std::shared_mutex> lock(_lifecycle_mtx);
    _state = lifecycle_state::closed;
    _closed.store(true, std::memory_order_release);
    if (_impl != nullptr) { ctx = _impl->ctx(); }
  }
  // Even a reentrant close must reject late starts of already created pure cache hits.
  if (auto c = cache_weak().lock()) { c->close_inflight_io(); }
  if (ctx == nullptr) { return; }
  if (io::detail::in_defer_destroy_scope()) {
    if (!_close_enqueued.exchange(true, std::memory_order_acq_rel)) {
      if (auto keepalive = weak_from_this().lock();
          keepalive != nullptr && _lifetime_domain != nullptr) {
        _close_node.self      = this;
        _close_node.keepalive = std::move(keepalive);
        _close_node.destroy   = [](cucascade::memory::deferred_destroy_node* node) noexcept {
          auto* holder = static_cast<close_node*>(node);
          auto pin     = std::move(holder->keepalive);
          holder->self->shutdown();
        };
        _lifetime_domain->enqueue_deferred_destroy(&_close_node);
      }
    }
    return;
  }
  _impl->tracker.wait_idle();
  try {
    std::ignore = stdexec::sync_wait(ctx->close());
  } catch (std::exception const& e) {
    CUCASCADE_LOG_WARN("kvikio_rest_ioctx: shutdown close failed: {}", e.what());
  } catch (...) {
    CUCASCADE_LOG_WARN("kvikio_rest_ioctx: shutdown close failed: unknown error");
  }
  // A cache fill can be waiting indefinitely on a stalled GET. Cancel transport work
  // before joining cache slots, including device hits that bypass the transport.
  if (!_lifetime_domain->on_reaper_thread()) {
    if (auto c = cache_weak().lock()) { c->drain_inflight_io(); }
  }
  if (_host_mr != nullptr) {
    maybe_warn_staging_contention(
      *ctx, _config, _effective_reactors, _staging_wait_warned, /*is_shutdown=*/true);
  }
}

bool kvikio_rest_ioctx::supports(std::string_view path) const noexcept
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_impl != nullptr) { ctx = _impl->ctx(); }
  }
  if (ctx != nullptr) { return ctx->supports(path); }
  if (_has_authorizer && has_ascii_prefix_ci(path, "s3://")) { return true; }
  return has_ascii_prefix_ci(path, "http://") || has_ascii_prefix_ci(path, "https://");
}

std::size_t kvikio_rest_ioctx::host_staging_bytes() const noexcept
{
  // create() installs the allocator before publishing the context. Its address is
  // stable through shutdown, so an owning caller needs no lifecycle lock here.
  auto const* alloc =
    static_cast<adapter::dynamic_host_staging_allocator const*>(_impl->allocator_owner.get());
  return alloc ? alloc->held_bytes() : 0;
}

host_staging_stats kvikio_rest_ioctx::staging_stats() const noexcept
{
  std::shared_ptr<void> alloc_owner;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_impl != nullptr) { alloc_owner = _impl->allocator_owner; }
  }
  auto const* alloc =
    static_cast<adapter::dynamic_host_staging_allocator const*>(alloc_owner.get());
  return alloc != nullptr ? adapter::to_cucascade_staging_stats(alloc->staging_stats())
                          : host_staging_stats{};
}

bool kvikio_rest_ioctx::reclaim_idle_staging() noexcept
{
  if (_host_mr == nullptr) { return false; }
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state != lifecycle_state::running || _impl == nullptr) { return false; }
    ctx = _impl->ctx();
  }
  if (ctx == nullptr) { return false; }
  ctx->reclaim_idle_staging();
  return true;
}

void kvikio_rest_ioctx::set_staging_pressure_threshold(double fraction) noexcept
{
  std::shared_ptr<void> alloc_owner;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_impl != nullptr) { alloc_owner = _impl->allocator_owner; }
  }
  if (auto* alloc = static_cast<adapter::dynamic_host_staging_allocator*>(alloc_owner.get())) {
    alloc->set_pressure_threshold_fraction(fraction);
  }
}

transport_stats kvikio_rest_ioctx::stats() const noexcept
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_impl != nullptr) { ctx = _impl->ctx(); }
  }
  if (ctx == nullptr) { return transport_stats{}; }
  return to_transport_stats(ctx->http_stats());
}

std::vector<byte_range> kvikio_rest_ioctx::align_and_coalesce(
  std::span<byte_range const> ranges, std::optional<std::size_t> alignment) const noexcept
{
  return rest_reactor::align_and_coalesce(ranges, alignment);
}

void kvikio_rest_ioctx::warmup(std::string_view bucket_url) noexcept
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state != lifecycle_state::running || _impl == nullptr) { return; }
    ctx = _impl->ctx();
  }
  if (ctx != nullptr) { ctx->warmup(bucket_url); }
}

void kvikio_rest_ioctx::list_objects_paged(
  std::string_view bucket,
  std::string_view prefix,
  std::size_t page_size,
  std::function<bool(s3::list_objects_v2_page const&)> const& sink,
  std::optional<std::size_t> max_scanned)
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state == lifecycle_state::closed) {
      throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                              "kvikio_rest_ioctx: context is shut down");
    }
    if (_state == lifecycle_state::constructed || _impl == nullptr || _impl->ctx_raw() == nullptr) {
      throw std::logic_error("kvikio_rest_ioctx: context must be started before listing");
    }
    ctx = _impl->ctx();
  }
  if (!sink) {
    throw std::invalid_argument("kvikio_rest_ioctx: list_objects_paged requires non-empty sink");
  }
  // Keep the wrapper alive until KvikIO releases the control-plane submission gate.
  auto keepalive = shared_from_this();
  std::exception_ptr callback_error;
  try {
    ctx->list_objects_paged(
      bucket,
      prefix,
      page_size,
      [&sink, &callback_error](kx::ListObjectsV2Page const& src) -> bool {
        s3::list_objects_v2_page page{};
        page.entries.reserve(src.entries.size());
        for (auto const& e : src.entries) {
          page.entries.push_back(s3::list_entry{e.key, static_cast<std::uint64_t>(e.size), e.etag});
        }
        page.is_truncated            = src.is_truncated;
        page.next_continuation_token = src.next_continuation_token;
        return invoke_control_callback(callback_error, sink, page);
      },
      max_scanned);
  } catch (...) {
    if (callback_error) { std::rethrow_exception(callback_error); }
    std::rethrow_exception(adapter::translate_exception(
      std::current_exception(), _closed.load(std::memory_order_acquire), k_tag));
  }
}

std::vector<s3::list_entry> kvikio_rest_ioctx::list_objects(std::string_view bucket,
                                                            std::string_view prefix,
                                                            std::size_t page_size,
                                                            std::optional<std::size_t> max_keys)
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state == lifecycle_state::closed) {
      throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                              "kvikio_rest_ioctx: context is shut down");
    }
    if (_state == lifecycle_state::constructed || _impl == nullptr || _impl->ctx_raw() == nullptr) {
      throw std::logic_error("kvikio_rest_ioctx: context must be started before listing");
    }
    ctx = _impl->ctx();
  }
  try {
    auto raw = ctx->list_objects(bucket, prefix, page_size, max_keys);
    std::vector<s3::list_entry> out;
    out.reserve(raw.size());
    for (auto& e : raw) {
      out.push_back(
        s3::list_entry{std::move(e.key), static_cast<std::uint64_t>(e.size), std::move(e.etag)});
    }
    return out;
  } catch (...) {
    std::rethrow_exception(adapter::translate_exception(
      std::current_exception(), _closed.load(std::memory_order_acquire), k_tag));
  }
}

std::size_t kvikio_rest_ioctx::list_max_matches() const { return _config.list_max_matches; }

void kvikio_rest_ioctx::resolve_footer_objects(
  std::span<std::string const> paths,
  std::function<void(footer_resolve_result)> const& on_result,
  std::stop_token stop)
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state == lifecycle_state::closed) {
      throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                              "kvikio_rest_ioctx: context is shut down");
    }
    if (_state == lifecycle_state::constructed || _impl == nullptr || _impl->ctx_raw() == nullptr) {
      throw std::logic_error(
        "kvikio_rest_ioctx: context must be started before resolve_footer_objects");
    }
    ctx = _impl->ctx();
  }
  if (!on_result) {
    throw std::invalid_argument(
      "kvikio_rest_ioctx: resolve_footer_objects requires non-empty callback");
  }
  // Keep the wrapper alive until KvikIO releases the control-plane submission gate.
  auto keepalive = shared_from_this();
  std::exception_ptr callback_error;
  try {
    ctx->resolve_footer_objects(
      paths,
      [this, &on_result, &callback_error](kx::FooterResolveResult src) {
        footer_resolve_result out{};
        out.index = src.index;
        out.path  = std::move(src.path);
        if (src.error != nullptr) {
          out.error = adapter::translate_exception(
            std::move(src.error), _closed.load(std::memory_order_acquire), k_tag);
        } else {
          try {
            auto object = std::make_shared<adapter::kvikio_io_object>(
              out.path, std::move(src.object), this, /*is_remote=*/true);
            out.footer    = wrap_footer_lease(std::move(src.owner), src.footer);
            out.window_lo = (out.footer != nullptr) ? src.window_lo : 0;
            out.object    = std::move(object);
          } catch (...) {
            // Bridge failures belong to this index. Only a user exception cancels siblings.
            out.error = std::current_exception();
          }
        }
        invoke_control_callback(callback_error, on_result, std::move(out));
      },
      std::move(stop));
  } catch (...) {
    if (callback_error) { std::rethrow_exception(callback_error); }
    std::rethrow_exception(adapter::translate_exception(
      std::current_exception(), _closed.load(std::memory_order_acquire), k_tag));
  }
}

std::size_t kvikio_rest_ioctx::footer_stash_reserved_bytes() const noexcept
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_impl != nullptr) { ctx = _impl->ctx(); }
  }
  return ctx != nullptr ? ctx->footer_stash_reserved_bytes() : 0;
}

std::size_t kvikio_rest_ioctx::footer_stash_reserved_peak_bytes() const noexcept
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_impl != nullptr) { ctx = _impl->ctx(); }
  }
  return ctx != nullptr ? ctx->footer_stash_reserved_peak_bytes() : 0;
}

std::shared_ptr<io_object> kvikio_rest_ioctx::create_io_object(std::string path)
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state == lifecycle_state::closed) {
      throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                              "kvikio_rest_ioctx: context is shut down");
    }
    if (_state == lifecycle_state::constructed || _impl == nullptr || _impl->ctx_raw() == nullptr) {
      throw std::logic_error("kvikio_rest_ioctx: context must be started before open");
    }
    ctx = _impl->ctx();
  }
  try {
    auto handle = ctx->open(path);
    return std::make_shared<adapter::kvikio_io_object>(
      std::move(path), std::move(handle), this, /*is_remote=*/true);
  } catch (...) {
    std::rethrow_exception(adapter::translate_exception(
      std::current_exception(), _closed.load(std::memory_order_acquire), k_tag));
  }
}

std::shared_ptr<io_object> kvikio_rest_ioctx::create_io_object(std::string path, open_hint hint)
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state == lifecycle_state::closed) {
      throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                              "kvikio_rest_ioctx: context is shut down");
    }
    if (_state == lifecycle_state::constructed || _impl == nullptr || _impl->ctx_raw() == nullptr) {
      throw std::logic_error("kvikio_rest_ioctx: context must be started before open");
    }
    ctx = _impl->ctx();
  }
  kx::OpenOptions open_opts{};
  if (hint == open_hint::parquet_footer_probe) {
    open_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;
  }
  try {
    auto handle = ctx->open(path, open_opts);
    return std::make_shared<adapter::kvikio_io_object>(
      std::move(path), std::move(handle), this, /*is_remote=*/true);
  } catch (...) {
    std::rethrow_exception(adapter::translate_exception(
      std::current_exception(), _closed.load(std::memory_order_acquire), k_tag));
  }
}

std::shared_ptr<io_object> kvikio_rest_ioctx::create_io_object(std::string path,
                                                               std::uint64_t known_size)
{
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state == lifecycle_state::closed) {
      throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                              "kvikio_rest_ioctx: context is shut down");
    }
    if (_state == lifecycle_state::constructed || _impl == nullptr || _impl->ctx_raw() == nullptr) {
      throw std::logic_error("kvikio_rest_ioctx: context must be started before open");
    }
    ctx = _impl->ctx();
  }
  kx::OpenOptions open_opts{};
  open_opts.known_size = static_cast<std::size_t>(known_size);
  try {
    auto handle = ctx->open(path, open_opts);
    return std::make_shared<adapter::kvikio_io_object>(
      std::move(path), std::move(handle), this, /*is_remote=*/true);
  } catch (...) {
    std::rethrow_exception(adapter::translate_exception(
      std::current_exception(), _closed.load(std::memory_order_acquire), k_tag));
  }
}

void kvikio_rest_ioctx::validate_read_admission(io_object const& obj) const
{
  std::ignore = adapter::as_kvikio_object(obj, this, k_tag);
  if (_closed.load(std::memory_order_acquire)) {
    throw io::detail::closed_read{"kvikio_rest_ioctx: context is shut down"};
  }
  std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
  if (_state == lifecycle_state::constructed) {
    throw std::logic_error("kvikio_rest_ioctx: context must be started before reading");
  }
}

std::size_t kvikio_rest_ioctx::host_read_io(io_object const& obj,
                                            std::size_t offset,
                                            std::size_t size,
                                            std::uint8_t* dst)
{
  try {
    std::ignore = adapter::as_kvikio_object(obj, this, k_tag);
  } catch (...) {
    io_attribution_commit{attribution_ledger(), attribution_role()}.commit_failure(
      std::current_exception());
    throw;
  }
  std::shared_ptr<kx::IoContext> ctx;
  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state == lifecycle_state::closed) {
      auto err = adapter::make_canceled_ptr("kvikio_rest_ioctx: context is shut down");
      io_attribution_commit{attribution_ledger(), attribution_role()}.commit_failure_category(true);
      std::rethrow_exception(err);
    }
    if (_state == lifecycle_state::constructed || _impl == nullptr || _impl->ctx_raw() == nullptr) {
      auto err = io::detail::make_error_ptr_from([] {
        return std::logic_error("kvikio_rest_ioctx: context must be started before reading");
      });
      io_attribution_commit{attribution_ledger(), attribution_role()}.commit_failure(err);
      std::rethrow_exception(err);
    }
    ctx = _impl->ctx();
  }
  return adapter::run_host_read(*this, ctx, _closed, obj, offset, size, dst, k_tag);
}

bytes_sender kvikio_rest_ioctx::mixed_readv_async_io(
  io_object const& obj, std::vector<prepared_io_slice>&& input_slices) noexcept
{
  io::detail::defer_destroy_scope const guard;
  auto keepalive = shared_from_this();

  try {
    std::ignore = adapter::as_kvikio_object(obj, this, k_tag);
  } catch (...) {
    auto err = std::current_exception();
    io_attribution_commit{attribution_ledger(), attribution_role()}.commit_failure(err);
    return adapter::reject_mixed_readv(input_slices, std::move(err));
  }

  {
    std::shared_lock<std::shared_mutex> lock(_lifecycle_mtx);
    if (_state == lifecycle_state::closed) {
      auto err = adapter::make_canceled_ptr("kvikio_rest_ioctx: context is shut down");
      io_attribution_commit{attribution_ledger(), attribution_role()}.commit_failure_category(
        /*canceled=*/true);
      lock.unlock();  // A rejection callback may re-enter shutdown().
      return adapter::reject_mixed_readv(input_slices, std::move(err), /*is_canceled=*/true);
    }
    if (_state == lifecycle_state::constructed || _impl == nullptr || _impl->ctx_raw() == nullptr) {
      auto err = io::detail::make_error_ptr_from([] {
        return std::logic_error("kvikio_rest_ioctx: context must be started before reading");
      });
      io_attribution_commit{attribution_ledger(), attribution_role()}.commit_failure_category(
        /*canceled=*/false);
      lock.unlock();  // A rejection callback may re-enter shutdown().
      return adapter::reject_mixed_readv(input_slices, std::move(err));
    }
  }

  adapter::lifecycle_gate gate{};
  gate.provider = this;
  gate.acquire  = [](void* provider,
                    adapter::submission_tracker::scope& out_scope,
                    bool& out_closed,
                    bool& out_not_started) noexcept -> std::shared_ptr<kx::IoContext> {
    auto* self = static_cast<kvikio_rest_ioctx*>(provider);
    std::shared_lock<std::shared_mutex> lock(self->_lifecycle_mtx);
    if (self->_state == lifecycle_state::closed) {
      out_closed = true;
      return nullptr;
    }
    if (self->_state == lifecycle_state::constructed || self->_impl == nullptr ||
        self->_impl->ctx_raw() == nullptr) {
      out_not_started = true;
      return nullptr;
    }
    self->_impl->tracker.submitting.fetch_add(1, std::memory_order_relaxed);
    out_scope = adapter::submission_tracker::scope{&self->_impl->tracker};
    return self->_impl->ctx();
  };
  gate.on_started = [](void* provider, kx::IoContext const& ctx, bool has_pure_device) noexcept {
    auto* self = static_cast<kvikio_rest_ioctx*>(provider);
    if (has_pure_device && self->_host_mr != nullptr &&
        !self->_staging_wait_warned.load(std::memory_order_relaxed) &&
        ((self->_pure_device_batches.fetch_add(1, std::memory_order_relaxed) + 1) &
         k_staging_warn_sample_mask) == 0) {
      maybe_warn_staging_contention(ctx,
                                    self->_config,
                                    self->_effective_reactors,
                                    self->_staging_wait_warned,
                                    /*is_shutdown=*/false);
    }
  };

  // A host-only context may have an independently attached fs_cache. Its
  // fragmented fills still have a block size even though there is no GPU staging.
  std::size_t block_size = _staging_block_size;
  if (block_size == 0) {
    if (auto current_cache = cache_weak().lock()) { block_size = current_cache->chunk_size(); }
  }
  return adapter::make_mixed_readv_sender(
    *this, gate, _closed, block_size, _host_mr != nullptr, obj, std::move(input_slices), k_tag);
}

}  // namespace cucascade::io::rest
