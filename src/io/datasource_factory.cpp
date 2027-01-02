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

#include <cucascade/io/config.hpp>
#ifdef CUCASCADE_HAS_CUFILE
#include <cucascade/io/cufile/cufile_ioctx.hpp>
#include <cucascade/io/cufile/cufile_reactor.hpp>
#endif
#include <cucascade/io/datasource_factory.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/object_store_config.hpp>
#include <cucascade/io/rest/rest_ioctx.hpp>
#include <cucascade/io/rest/s3/sigv4_authorizer.hpp>
#include <cucascade/io/rest/s3/static_credentials.hpp>
#ifdef CUCASCADE_ENABLE_KVIKIO
#include <cucascade/io/rest/kvikio_rest_ioctx.hpp>
#include <cucascade/io/uring/kvikio_local_ioctx.hpp>
#endif
#include <cucascade/io/uring/uring_ioctx.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/net_topology.hpp>
#include <cucascade/memory/topology_discovery.hpp>
#include <cucascade/memory/topology_index.hpp>

#include <sched.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cucascade::io {

namespace {

/// First HOST-tier pinned staging resource, or nullptr when none exists.  The
/// uring / rest reactors stage device reads through it and size their bounce
/// slots from its block size.
cucascade::memory::fixed_size_host_memory_resource* first_host_resource(
  cucascade::memory::memory_reservation_manager const& rm)
{
  auto host_spaces = rm.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  if (host_spaces.empty()) { return nullptr; }
  return host_spaces.front()->get_memory_resource_of<cucascade::memory::Tier::HOST>();
}

/// Intersect a NUMA node's CPU list with the current process affinity mask so
/// both native @c uring_ioctx and @c kvikio_local_ioctx apply identical CPU
/// placement rules under @c taskset / container cpusets (R09 A/B symmetry).
std::vector<int> intersect_with_process_affinity(std::vector<int> const& requested)
{
  if (requested.empty()) { return {}; }
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (::sched_getaffinity(0, sizeof(mask), &mask) != 0) { return {}; }
  std::vector<int> result;
  result.reserve(requested.size());
  for (int const cpu : requested) {
    if (cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(static_cast<std::size_t>(cpu), &mask)) {
      result.push_back(cpu);
    }
  }
  if (result.empty()) {
    CUCASCADE_LOG_WARN(
      "datasource_factory: NUMA CPU list has empty intersection with process affinity; "
      "leaving reactor workers unpinned");
  }
  return result;
}

/// One uring device group per GPU-tier memory space of @p rm (none: an empty
/// result).  A group stages through the HOST space of its GPU's NUMA node and
/// runs on that node's CPUs; a GPU whose node is unknown, or has no HOST space,
/// stages through @p fallback_mr and is not pinned.
std::vector<uring::uring_ioctx::device_group> uring_device_groups(
  cucascade::memory::memory_reservation_manager& rm,
  uring::config const& cfg,
  cucascade::memory::fixed_size_host_memory_resource* fallback_mr)
{
  cucascade::memory::topology_index const index{cucascade::memory::process_topology(), rm};

  std::vector<uring::uring_ioctx::device_group> groups;
  for (int const gpu : index.gpu_ids()) {
    int const numa = index.numa_node_of(gpu);
    auto* mr       = fallback_mr;
    for (auto const* space : rm.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST)) {
      if (numa >= 0 && space->get_device_id() == numa) {
        mr = space->get_memory_resource_of<cucascade::memory::Tier::HOST>();
        break;
      }
    }
    groups.push_back({gpu,
                      intersect_with_process_affinity(cucascade::memory::cpus_of_numa_node(numa)),
                      std::make_shared<uring::uring_reactor::reactor_context>(cfg, mr)});
  }
  return groups;
}

#ifdef CUCASCADE_ENABLE_KVIKIO
std::vector<uring::kvikio_local_ioctx::device_group> kvikio_device_groups(
  cucascade::memory::memory_reservation_manager& rm,
  cucascade::memory::fixed_size_host_memory_resource* fallback_mr)
{
  cucascade::memory::topology_index const index{cucascade::memory::process_topology(), rm};

  std::vector<uring::kvikio_local_ioctx::device_group> groups;
  for (int const gpu : index.gpu_ids()) {
    int const numa = index.numa_node_of(gpu);
    auto* mr       = fallback_mr;
    for (auto const* space : rm.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST)) {
      if (numa >= 0 && space->get_device_id() == numa) {
        mr = space->get_memory_resource_of<cucascade::memory::Tier::HOST>();
        break;
      }
    }
    groups.push_back(
      {gpu, intersect_with_process_affinity(cucascade::memory::cpus_of_numa_node(numa)), mr});
  }
  return groups;
}
#endif

/// Build a SigV4 authorizer from the object-store credentials, or nullptr when
/// the store is not configured (empty endpoint / credentials / region — which
/// disables the REST backend).  The signing form follows @c s3_signing_mode.
std::shared_ptr<rest::request_authorizer> make_s3_authorizer(const object_store_config& os)
{
  if (os.endpoint.empty() || os.region.empty() || os.access_key.empty() || os.secret_key.empty()) {
    return nullptr;
  }
  auto creds = rest::s3::static_credentials_from(os);
  switch (os.s3_signing_mode) {
    case object_store_config::signing_mode::header:
      return std::make_shared<rest::s3::sigv4_header_authorizer>(
        std::move(creds), os.region, os.endpoint);
    case object_store_config::signing_mode::presigned:
      return std::make_shared<rest::s3::sigv4_presigned_authorizer>(
        std::move(creds), os.region, os.endpoint);
  }
  return nullptr;
}

}  // namespace

bool kvikio_available() noexcept
{
#ifdef CUCASCADE_ENABLE_KVIKIO
  return true;
#else
  return false;
#endif
}

using scheme_checker_type = io_context_registry::scheme_checker_type;
using factory_type        = io_context_registry::factory_type;

#ifdef CUCASCADE_HAS_CUFILE
factory_type make_cufile_ioctx_factory()
{
  return [](const io_config& config) -> std::shared_ptr<ioctx> {
    try {
      return std::make_shared<cufile::cufile_ioctx>(config.cufile);
    } catch (const std::exception& e) {
      CUCASCADE_LOG_ERROR("make_cufile_ioctx_factory: construction failed: {}", e.what());
      return nullptr;
    }
  };
}
#endif

factory_type make_uring_ioctx_factory(
  cucascade::memory::memory_reservation_manager& reservation_manager)
{
  return [&reservation_manager](const io_config& config) -> std::shared_ptr<ioctx> {
    try {
      auto* host_mr = first_host_resource(reservation_manager);
      if (config.provider == io_provider_type::kvikio) {
#ifdef CUCASCADE_ENABLE_KVIKIO
        std::shared_ptr<uring::kvikio_local_ioctx> kv_ctx;
        auto const groups = kvikio_device_groups(reservation_manager, host_mr);
        if (!groups.empty()) {
          if (host_mr == nullptr) {
            CUCASCADE_LOG_ERROR(
              "make_uring_ioctx_factory: kvikio local provider requires a HOST-tier memory "
              "resource when GPU spaces are present");
            return nullptr;
          }
          auto const readers = std::max<std::size_t>(1, config.uring_n_reactors / groups.size());
          kv_ctx             = uring::kvikio_local_ioctx::create(
            groups, readers, config.uring, &reservation_manager.get_lifetime_domain());
        } else {
          // 0-GPU host-only context: works even when host_mr is null.
          kv_ctx = uring::kvikio_local_ioctx::create(config.uring_n_reactors,
                                                     config.uring,
                                                     host_mr,
                                                     &reservation_manager.get_lifetime_domain());
        }
        kv_ctx->set_attribution_role(io_attribution_role::scan_kvikio);
        return kv_ctx;
#else
        CUCASCADE_LOG_ERROR(
          "make_uring_ioctx_factory: io_provider_type::kvikio requested, but cuCascade was "
          "built with CUCASCADE_ENABLE_KVIKIO=OFF");
        return nullptr;
#endif
      }

      if (host_mr == nullptr) {
        CUCASCADE_LOG_ERROR(
          "make_uring_ioctx_factory: no HOST-tier memory resource for the reactor staging");
        return nullptr;
      }
      // Native cuCascade uring_ioctx: with GPUs, read reactors spread over the GPUs plus a write
      // reactor each placed on the GPU's NUMA node.
      std::shared_ptr<uring::uring_ioctx> io_ctx;
      if (auto const groups = uring_device_groups(reservation_manager, config.uring, host_mr);
          !groups.empty()) {
        auto const readers = std::max<std::size_t>(1, config.uring_n_reactors / groups.size());
        io_ctx             = std::make_shared<uring::uring_ioctx>(groups, readers);
      } else {
        // One reactor_context shares config and the pinned staging resource.
        auto ctx = std::make_shared<uring::uring_reactor::reactor_context>(config.uring, host_mr);
        io_ctx   = std::make_shared<uring::uring_ioctx>(config.uring_n_reactors, std::move(ctx));
      }
      io_ctx->set_attribution_role(io_attribution_role::scan_native);
      return io_ctx;
    } catch (const std::exception& e) {
      CUCASCADE_LOG_ERROR("make_uring_ioctx_factory: construction failed: {}", e.what());
      return nullptr;
    }
  };
}

factory_type make_rest_ioctx_factory(
  cucascade::memory::memory_reservation_manager& reservation_manager)
{
  return [&reservation_manager](const io_config& config) -> std::shared_ptr<ioctx> {
    try {
      auto* host_mr = first_host_resource(reservation_manager);
      auto rest_cfg = config.rest;
      // The object store owns the endpoint and its TLS trust; the reactor's
      // TLS connections must verify against the same CA bundle / policy the authorizer
      // presigns for, so source these from object_store rather than rest config.
      rest_cfg.ca_bundle_path = config.object_store.ca_bundle_path;
      rest_cfg.tls_verify     = config.object_store.tls_verify;

      if (config.provider == io_provider_type::kvikio) {
#ifdef CUCASCADE_ENABLE_KVIKIO
        if (config.object_store.endpoint.empty() || config.object_store.region.empty() ||
            config.object_store.access_key.empty() || config.object_store.secret_key.empty()) {
          CUCASCADE_LOG_WARN(
            "make_rest_ioctx_factory: object store not configured (endpoint / credentials / "
            "region missing); REST backend disabled");
          return nullptr;
        }
        auto kv_ctx = rest::kvikio_rest_ioctx::create(config.rest_n_reactors,
                                                      rest_cfg,
                                                      config.object_store,
                                                      host_mr,
                                                      &reservation_manager.get_lifetime_domain());
        kv_ctx->set_attribution_role(io_attribution_role::scan_kvikio);
        return kv_ctx;
#else
        CUCASCADE_LOG_ERROR(
          "make_rest_ioctx_factory: io_provider_type::kvikio requested, but cuCascade was "
          "built with CUCASCADE_ENABLE_KVIKIO=OFF");
        return nullptr;
#endif
      }

      auto authorizer = make_s3_authorizer(config.object_store);
      if (!authorizer) {
        CUCASCADE_LOG_WARN(
          "make_rest_ioctx_factory: object store not configured (endpoint / credentials / "
          "region missing); REST backend disabled");
        return nullptr;
      }
      auto ctx = std::make_shared<rest::rest_reactor::reactor_context>(
        std::move(rest_cfg), std::move(authorizer), host_mr);
      auto io_ctx = std::make_shared<rest::rest_ioctx>(config.rest_n_reactors, std::move(ctx));
      io_ctx->set_attribution_role(io_attribution_role::scan_native);
      return io_ctx;
    } catch (const std::exception& e) {
      CUCASCADE_LOG_ERROR("make_rest_ioctx_factory: construction failed: {}", e.what());
      return nullptr;
    }
  };
}

std::size_t planned_rest_host_staging_bytes(
  io_config const& config, cucascade::memory::memory_reservation_manager const& reservation_manager)
{
  if (config.provider != io_provider_type::kvikio) { return 0; }
#ifdef CUCASCADE_ENABLE_KVIKIO
  auto const* host_mr = first_host_resource(reservation_manager);
  return rest::kvikio_rest_ioctx::planned_host_staging_bytes(
    config.rest_n_reactors, config.rest, host_mr);
#else
  std::ignore = reservation_manager;
  return 0;
#endif
}

// ---------------------------------------------------------------------------
// datasource_registry
// ---------------------------------------------------------------------------

io_context_registry::io_context_registry(
  config_type config, cucascade::memory::memory_reservation_manager& reservation_manager)
  : _config(std::move(config)),
    _reservation_manager(reservation_manager),
    _prefer_cufile(_config.backend == io_backend::cufile)
{
#ifndef CUCASCADE_HAS_CUFILE
  if (_prefer_cufile) {
    throw std::invalid_argument(
      "io_context_registry: io_backend::cufile requested, but this cuCascade build has no cuFile "
      "backend (cufile.h was not found at configure time)");
  }
#endif
  if (_prefer_cufile && _config.provider == io_provider_type::kvikio) {
    throw std::invalid_argument(
      "io_context_registry: io_provider_type::kvikio cannot be combined with "
      "io_backend::cufile (requires io_backend::native)");
  }
  if (_config.provider == io_provider_type::kvikio && !kvikio_available()) {
    throw std::invalid_argument(
      "io_context_registry: io_provider_type::kvikio requested, but this cuCascade build was "
      "configured with CUCASCADE_ENABLE_KVIKIO=OFF");
  }
  // uring / rest claim paths via their reactor's static supports() (local
  // files and s3:// URLs respectively).  There is no catch-all: a path no
  // backend claims resolves to nothing.  cufile claims local regular files like
  // uring; lookup_path decides between them by the configured backend, never by
  // iteration order.
#ifdef CUCASCADE_HAS_CUFILE
  _entries.emplace(
    io_context_type::cufile,
    entry{io_context_type::cufile, &cufile::cufile_reactor::supports, make_cufile_ioctx_factory()});
#endif
  _entries.emplace(io_context_type::uring,
                   entry{io_context_type::uring,
                         &uring::uring_reactor::supports,
                         make_uring_ioctx_factory(_reservation_manager)});
  _entries.emplace(io_context_type::restful,
                   entry{io_context_type::restful,
                         &rest::rest_reactor::supports,
                         make_rest_ioctx_factory(_reservation_manager)});
}

void io_context_registry::register_ioctx(io_context_type type,
                                         scheme_checker_type checker,
                                         factory_type factory)
{
  if (!checker) throw std::invalid_argument("datasource_registry: null scheme checker");
  if (!factory) throw std::invalid_argument("datasource_registry: null factory");
  std::lock_guard lk{_mtx};
  _entries[type] = {type, std::move(checker), std::move(factory)};
}

void io_context_registry::replace_ioctx(io_context_type old_type,
                                        io_context_type new_type,
                                        scheme_checker_type checker,
                                        factory_type factory)
{
  if (!checker) {
    throw std::invalid_argument("datasource_registry: replace_ioctx: null scheme checker");
  }
  if (!factory) { throw std::invalid_argument("datasource_registry: replace_ioctx: null factory"); }
  std::lock_guard lk{_mtx};
  if (_lookup_latched.load(std::memory_order_acquire)) {
    throw std::logic_error(
      "datasource_registry: replace_ioctx after the first lookup_path (bootstrap-only)");
  }
  if (!_entries.contains(old_type)) {
    throw std::invalid_argument("datasource_registry: replace_ioctx: old type not registered");
  }
  if (_entries.contains(new_type)) {
    throw std::invalid_argument("datasource_registry: replace_ioctx: new type already registered");
  }
  // Strong guarantee: the emplace is the only throwing step and precedes the
  // erase; erase by KEY, not by a pre-emplace iterator (emplace may rehash).
  _entries.emplace(new_type, entry{new_type, std::move(checker), std::move(factory)});
  _entries.erase(old_type);
}

std::optional<io_context_type> io_context_registry::lookup_path(
  std::string_view path) const noexcept
{
  std::shared_lock lk{_mtx};
  _lookup_latched.store(true, std::memory_order_release);
  // uring and rest claim disjoint paths (local files vs s3:// URLs), but both
  // cufile and uring answer true for a local file, and iteration order must not
  // decide between them: cufile is considered only when the config asked for
  // it, and then it displaces uring for the paths it claims.  The rules, per
  // configured backend:
  //   * cufile -- cufile wins the local files its checker claims; uring keeps
  //     any it declines (a narrowed checker, e.g. GDS-capable mounts only);
  //     rest keeps s3://.
  //   * native -- skip cufile for local files (uring wins); rest keeps s3://.
  bool cufile_claims = false;
  if (_prefer_cufile) {
    auto const cufile = _entries.find(io_context_type::cufile);
    cufile_claims     = cufile != _entries.end() && cufile->second.checker(path);
  }
  for (const auto& [type, entry] : _entries) {
    if (type == io_context_type::cufile) {
      if (cufile_claims) return type;
      continue;
    }
    if (type == io_context_type::uring && cufile_claims) continue;
    if (!entry.checker(path)) continue;
    return type;
  }
  return std::nullopt;
}

std::shared_ptr<ioctx> io_context_registry::make_ioctx(io_context_type type) const noexcept
{
  std::shared_lock lk{_mtx};
  auto it = _entries.find(type);
  if (it == _entries.end()) return nullptr;
  return it->second.factory(_config);
}

void io_context_registry::clear()
{
  std::unique_lock lk{_mtx};
  _entries.clear();
}

}  // namespace cucascade::io
