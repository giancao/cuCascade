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

#include <cucascade/cuda/device_copy_batch.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/cache/types.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/io_request.hpp>
#include <cucascade/io/io_sender.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/topology_index.hpp>
#include <cucascade/utils/error_utils.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda/stream>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <format>
#include <functional>
#include <latch>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cucascade::io::cache {

/// One version of a cached object, keyed by @c io_object::identity_cache_key().
/// Shared by the cache map, handles and in-flight reads.  Opening a new version
/// of the same object path marks older ones @c retired and drops them from the
/// map; the last owner's deleter hands their chunk buffers back to the pool.
struct cache_generation {
  /// Materialise a chunk for every offset in @p incoming, fold the matching
  /// entry of @p desired into its populated extent, and count the calling
  /// request as a subscriber of each.  @p desired runs index-parallel to
  /// @p incoming.  Records each acquired subscription in @p result (which
  /// must be empty), in @p incoming order, as it is acquired; an offset past
  /// EOF stays null.  The caller owns the rollback of what was recorded, even
  /// when acquisition throws part-way.  @p before_materialise, when set, runs
  /// once the chunks already materialised are subscribed and recorded and
  /// before any missing one is materialised, only when some are missing, with
  /// no lock held (a test seam).
  void subscribe_chunks(std::span<const size_t> incoming,
                        std::span<const chunk_fill> desired,
                        std::vector<cached_chunk*>& result,
                        std::function<void()> const* before_materialise = nullptr);

  std::vector<cached_chunk*> fetch_chunks(std::size_t offset,
                                          std::size_t size,
                                          coverage_policy policy) const;

  /// Slot index covering byte @p off.  Callers must bounds-check against
  /// @c slots.size() — a read past EOF has no slot.
  [[nodiscard]] std::size_t slot_of(std::size_t off) const noexcept { return off / chunk_size; }

  mutable std::shared_mutex mtx;
  std::shared_ptr<const io_object> io_obj;
  std::string key;          ///< @c io_object::identity_cache_key()
  std::string object_path;  ///< @c io_object::object_path(), for grouping generations
  /// Direct-mapped: slot i covers [i * chunk_size, (i + 1) * chunk_size);
  /// nullptr means that chunk has never been materialised.  Sized once at
  /// creation — exactly the capacity the old sorted vector reserved — so a
  /// lookup is an index instead of a search.
  std::vector<cached_chunk*> slots;
  chunk_arena arena;  ///< owns the chunks `slots` points at; append-only
  std::vector<cached_chunk*> reclaim_claimed;
  std::vector<std::byte*> reclaim_batch;
  size_t file_size{0};
  size_t chunk_size{1};
  std::atomic<bool> retired{false};
  /// Retired by @c fs_cache::invalidate (its object was written): unlike a
  /// generation superseded by a new version, it is never handed out again,
  /// even to a request for the same key.
  std::atomic<bool> invalidated{false};
};

namespace {

[[nodiscard]] int cuda_error_rank(cudaError_t status) noexcept
{
  if (status == cudaSuccess || status == cudaErrorNotReady) { return 0; }
  if (cucascade::terminal_cuda_status(status)) { return 3; }
  if (io::detail::fatal_io_status(status)) { return 2; }
  return 1;
}

[[nodiscard]] cudaError_t merge_cuda_status(cudaError_t current, cudaError_t candidate) noexcept
{
  auto const cur_rank  = cuda_error_rank(current);
  auto const cand_rank = cuda_error_rank(candidate);
  if (cand_rank > cur_rank) { return candidate; }
  if (cur_rank > 0) { return current; }
  return candidate;
}

[[nodiscard]] bool is_fatal_io_exception(std::exception_ptr const& err) noexcept
{
  if (!err) { return false; }
  try {
    std::rethrow_exception(err);
  } catch (cucascade::cuda_status_error const& e) {
    return io::detail::fatal_io_status(e.error_code());
  } catch (...) {
    return false;
  }
}

[[nodiscard]] int exception_rank(std::exception_ptr const& err, bool is_canceled) noexcept
{
  if (!err) { return 0; }
  if (is_canceled) { return 1; }
  return is_fatal_io_exception(err) ? 3 : 2;
}

[[nodiscard]] std::exception_ptr make_cuda_status_exception(cudaError_t status) noexcept
{
  return io::detail::make_cuda_status_error_ptr(status, [status] {
    auto const* msg = cudaGetErrorString(status);
    return std::string("fs_cache: CUDA error: ") + (msg != nullptr ? msg : "");
  });
}

struct child_stop_env {
  stdexec::inplace_stop_token token;

  [[nodiscard]] stdexec::inplace_stop_token query(stdexec::get_stop_token_t) const noexcept
  {
    return token;
  }
};

/// Ensure @p vec can append @p extra elements without reallocating, growing geometrically so
/// repeated per-slice reservations stay amortized O(N) instead of O(N^2).
template <typename T>
void reserve_additional(std::vector<T>& vec, std::size_t extra)
{
  if (extra <= vec.capacity() - vec.size()) { return; }
  auto const needed  = vec.size() + extra;
  auto const doubled = vec.capacity() <= std::numeric_limits<std::size_t>::max() / 2
                         ? vec.capacity() * 2
                         : std::numeric_limits<std::size_t>::max();
  vec.reserve(std::max(needed, doubled));
}

[[nodiscard]] bool resident_covers(cached_chunk const& chunk,
                                   chunk_fill const& required,
                                   std::size_t chunk_size) noexcept
{
  auto const [lo, hi] = fill_span(required, chunk.offset, chunk_size);
  auto const snapshot = chunk.state.load();
  return (snapshot.state() == chunk_state::cached || snapshot.state() == chunk_state::in_use) &&
         covers(snapshot.fill(), chunk.offset, chunk_size, lo, hi);
}

[[nodiscard]] bool extents_resident(std::span<cached_chunk* const> chunks,
                                    std::span<chunk_fill const> required,
                                    std::size_t chunk_size) noexcept
{
  for (std::size_t i = 0; i < chunks.size(); ++i) {
    if (!resident_covers(*chunks[i], required[i], chunk_size)) { return false; }
  }
  return true;
}

/// What one @ref reclaim_chunk_buffers pass did: chunks whose buffers went back
/// to the pool, and chunks that hold a buffer it could not take (pinned,
/// loading, or being evicted by someone else).  In a NUMA-scoped pass @c stuck
/// may also count a chunk that passed a stale node hint but now holds another
/// node's buffer and is pinned or loading: its claim is refused, so the node
/// check after the claim never sees it.
struct reclaim_outcome {
  std::size_t reclaimed{0};
  std::size_t stuck{0};
};

using reclaim_claim_hook = std::function<void(cached_chunk const&)>;

/// Return the buffers of up to @p max_chunks of @p generation's chunks to
/// @p pool, skipping chunks a live request subscribes to when
/// @p only_unsubscribed, and chunks whose buffer came from another node than
/// @p numa_filter when one is given.  The caller holds @c generation.mtx
/// exclusively (the scratch vectors are the generation's) or is its last owner.
/// @p before_claim, when set, runs just before each claim (a test seam).
reclaim_outcome reclaim_chunk_buffers(
  cache_generation& generation,
  buffer_pool& pool,
  bool only_unsubscribed,
  std::size_t max_chunks                 = std::numeric_limits<std::size_t>::max(),
  std::optional<int> numa_filter         = std::nullopt,
  reclaim_claim_hook const* before_claim = nullptr) noexcept
{
  auto& claimed = generation.reclaim_claimed;
  auto& batch   = generation.reclaim_batch;
  claimed.clear();
  reclaim_outcome outcome;
  // A chunk's node describes its buffer only to the thread that claimed it:
  // numa_node is stored before mark_allocated() publishes the buffer and does
  // not change until a preparation after the claimant's mark_empty(), and a
  // successful mark_evicting() acquires that publication.  Read before the
  // claim, it may describe a buffer that has since left the slot.
  auto const node_of = [](cached_chunk const* c) {
    return c->numa_node.load(std::memory_order_relaxed);
  };
  for (cached_chunk* c : generation.slots) {
    if (claimed.size() >= max_chunks) { break; }
    if (c == nullptr) { continue; }
    auto const snap = c->state.load();
    if (snap.state() == chunk_state::empty) { continue; }
    if (numa_filter) {
      // A queued chunk has no buffer, and so no node, yet.
      if (snap.state() == chunk_state::queued) { continue; }
      // Only a hint, not trusted: holding the generation lock does not stop
      // the evictor from emptying this slot, or a preparation from refilling
      // it with another node's buffer, before the claim below.  The hint only
      // spares chunks clearly on another node from being claimed (and hidden
      // from their readers) for nothing; the check after the claim decides.
      if (node_of(c) != *numa_filter) { continue; }
    }
    if (only_unsubscribed && snap.subscribers() != 0) { continue; }
    if (before_claim != nullptr && *before_claim) { (*before_claim)(*c); }
    chunk_state::value prior{};
    if (!c->state.mark_evicting(only_unsubscribed, prior)) {
      ++outcome.stuck;  // pinned, loading, or already being evicted by someone else
      continue;
    }
    if (numa_filter && node_of(c) != *numa_filter) {
      // The slot was refilled from another node since the hint.  That buffer
      // is not ours to take: put the chunk back exactly as the claim found it
      // (state, extent, current subscribers).  It is neither reclaimed nor
      // stuck -- it never held a buffer this sweep may take.
      [[maybe_unused]] bool const restored = c->state.cancel_evicting(prior);
      assert(restored && "only this claimant can move the chunk out of evicting");
      continue;
    }
    // Still `evicting`, so no refill can have attached a buffer yet.
    c->clear_eviction_priority();
    claimed.push_back(c);  // capacity reserved at creation: one per slot
  }
  std::ranges::sort(claimed, {}, node_of);
  for (auto run = claimed.begin(); run != claimed.end();) {
    int const numa = node_of(*run);
    batch.clear();
    for (; run != claimed.end() && node_of(*run) == numa; ++run) {
      cached_chunk* c = *run;
      batch.push_back(reinterpret_cast<std::byte*>(c->data));
      c->data     = nullptr;
      std::ignore = c->state.mark_empty();
    }
    pool.deallocate_bulk(std::span<std::byte* const>(batch), numa);
  }
  outcome.reclaimed = claimed.size();
  claimed.clear();
  batch.clear();
  return outcome;
}

struct generation_deleter {
  std::shared_ptr<buffer_pool> pool;
  std::shared_ptr<std::shared_mutex> retire_mtx;

  void operator()(cache_generation* generation) const noexcept
  {
    std::size_t stuck = 0;
    {
      std::unique_lock lk(*retire_mtx);
      stuck = reclaim_chunk_buffers(*generation, *pool, /*only_unsubscribed=*/false).stuck;
      delete generation;
    }
    if (stuck > 0) {
      CUCASCADE_LOG_WARN(
        "[fs_cache] {} chunk(s) still pinned or loading when their generation was "
        "released; their buffers were not reclaimed",
        stuck);
    }
  }
};

/**
 * @brief Merge the fill @p rng of @p chunk into the last slice of @p prepared when that slice
 *        holds cache chunks and ends exactly where @p rng starts.
 *
 * One slice per chunk makes the reactor issue one GET per chunk: a 256 KiB GET spends most of
 * its time waiting for the first byte. A slice holding a run of contiguous fills lets it issue
 * one GET for the whole run.
 *
 * @param device_dst Where @p rng lands on the device, or null for a host-only slice. A device
 *        slice is merged only when its destination continues the last slice's.
 * @param first Index of the first slice that may be merged into (an earlier one belongs to
 *        another request).
 * @param chunk_size The cache's chunk size: @p chunk must directly follow the last slice's last
 *        chunk, and @p rng must start at @p chunk's start.
 * @param max_bytes Largest merged slice (@ref config::max_merged_fill_bytes).
 * @return Whether @p rng was merged; if not, the caller appends its own slice.
 */
bool merge_fill(std::vector<prepared_io_slice>& prepared,
                std::size_t first,
                range rng,
                cached_chunk* chunk,
                std::uint8_t const* device_dst,
                std::size_t chunk_size,
                std::size_t max_bytes)
{
  if (prepared.size() <= first) { return false; }
  auto& last = prepared.back();
  if (!last.is_fragmented() || last.rng.end() != rng.offset || rng.offset != chunk->offset ||
      last.rng.size + rng.size > max_bytes) {
    return false;
  }
  auto& chunks = std::get<std::vector<cached_chunk*>>(last.h_buffer.buffer);
  if (chunks.back()->offset + chunk_size != chunk->offset) { return false; }
  if ((device_dst == nullptr) != (last.d_buffer.data == nullptr)) { return false; }
  if (device_dst != nullptr && last.d_buffer.data + last.rng.size != device_dst) { return false; }
  chunks.push_back(chunk);
  last.rng.size += rng.size;
  return true;
}

/**
 * @brief Extend the last slice of @p prepared by the miss @p rng when that slice is a miss into
 *        the caller's buffer that ends exactly where @p rng starts, in the file and in @p dst.
 *
 * A miss reads into the caller's buffer and fills no chunk, so nothing is published per chunk and
 * the run need not be capped: the reactor splits a large slice into GETs of its own size.
 *
 * @param first Index of the first slice that may be extended (an earlier one belongs to another
 *        request).
 * @return Whether @p rng was merged; if not, the caller appends its own slice.
 */
bool merge_miss(std::vector<prepared_io_slice>& prepared,
                std::size_t first,
                range rng,
                std::uint8_t* dst)
{
  if (prepared.size() <= first) { return false; }
  auto& last = prepared.back();
  if (!last.is_contiguous() || last.on_complete || last.d_buffer.data != nullptr ||
      last.rng.end() != rng.offset) {
    return false;
  }
  auto* const last_dst = std::get<std::uint8_t*>(last.h_buffer.buffer);
  if (last_dst + last.rng.size != dst) { return false; }
  last.rng.size += rng.size;
  return true;
}

/**
 * @brief Extend the last slice of @p prepared by the device miss @p rng when that slice is a
 *        device miss on the same stream and device that ends exactly where @p rng starts, in the
 *        file and in device memory. As @ref merge_miss, for reads into device memory.
 */
bool merge_device_miss(std::vector<prepared_io_slice>& prepared,
                       std::size_t first,
                       range rng,
                       device_buffer const& dst)
{
  if (prepared.size() <= first) { return false; }
  auto& last = prepared.back();
  if (!last.needs_staging() || last.on_complete || !last.has_device_request() ||
      last.rng.end() != rng.offset || last.d_buffer.data + last.rng.size != dst.data ||
      last.d_buffer.stream != dst.stream || last.d_buffer.device_id != dst.device_id) {
    return false;
  }
  last.rng.size += rng.size;
  return true;
}
}  // namespace

struct fs_cache::cached_copy_retirement {
  // For deferred-destroy backends (KvikIO local/REST), a pure cache hit has no
  // transport job keeping the pool active.
  std::shared_ptr<ioctx> ctx_owner;
  std::vector<cached_chunk*> pins;
  std::shared_ptr<cache_generation> generation;
  std::shared_ptr<exec::completion_controller::slot> lifetime;
  // One-way reference to cache_device_read_source (no cycle back from source to retirement).
  io::detail::source_ref<std::size_t> source_owner;
  std::uint64_t hit_bytes{0};
  std::atomic<bool> finished{false};
  bool pins_released{false};
  int device{-1};
  cudaError_t copy_status{cudaSuccess};
  std::exception_ptr host_err;
  /// Raw CUDA event owned when copies are retired on default/PTDS streams; see
  /// retire_pins_after_stream. Using raw cudaEventCreateWithFlags preserves the
  /// exact cudaError_t on fatal driver failures (CE-5).
  cudaEvent_t copies_done{nullptr};

  ~cached_copy_retirement()
  {
    reset_event();
    release_pins();
  }

  void reset_event() noexcept
  {
    if (copies_done != nullptr) {
      CUCASCADE_ASSERT_CUDA_SUCCESS(cudaEventDestroy(copies_done));
      copies_done = nullptr;
    }
  }

  void release_pins() noexcept
  {
    if (pins_released) { return; }
    for (auto* chunk : pins) {
      chunk->state.release_read();
    }
    pins_released = true;
  }

  static cudaError_t copy_result(cudaError_t enqueue, cudaError_t completion) noexcept
  {
    return merge_cuda_status(enqueue, completion);
  }

  /// Wait until work queued on @p stream is proven finished (cudaSuccess) or
  /// the CUDA context is terminally dead, matching native uring_reactor::drain_stream.
  /// Preserves fatal and initial non-terminal sync failures even when a later
  /// cudaStreamQuery observes cudaSuccess (CE-3).
  [[nodiscard]] static cudaError_t drain_stream_until_stopped(
    cudaStream_t stream, cudaError_t prior_error = cudaSuccess) noexcept
  {
    auto status     = cudaStreamSynchronize(stream);
    auto best_error = merge_cuda_status(prior_error, status);
    while (status != cudaSuccess && !cucascade::terminal_cuda_status(status)) {
      std::ignore = cudaGetLastError();
      std::this_thread::sleep_for(std::chrono::milliseconds{20});
      status = cudaStreamQuery(stream);
      if (io::detail::fatal_io_status(status)) {
        best_error = merge_cuda_status(best_error, status);
      }
    }
    std::ignore = cudaGetLastError();
    return merge_cuda_status(best_error, status);
  }

  /// Precondition: every caller must prove DMA stop (cudaSuccess or a terminal
  /// CUDA status) before calling finish(). Neither HOST chunk pins nor caller
  /// DEVICE destination buffers are released while DMA could still run.
  void finish(cudaError_t status) noexcept;
  void finish_exception(std::exception_ptr err) noexcept;
  void finish_no_dma(bool stopped) noexcept;
};

cache_handle::cache_handle(prefetch_request req,
                           std::shared_ptr<cache_generation> generation) noexcept
  : _generation(std::move(generation)), _req(std::move(req))
{
}

cache_handle::~cache_handle()
{
  if (_req.consumer) { _req.consumer->mark_disposed(); }
}

cache_handle::cache_handle(cache_handle&& o) noexcept
  : _generation(std::move(o._generation)),
    _req(std::move(o._req)),
    _demand_wait_ns(o._demand_wait_ns.exchange(0, std::memory_order_relaxed))
{
  o._req = {};
}

cache_handle& cache_handle::operator=(cache_handle&& o) noexcept
{
  if (this != &o) {
    if (_req.consumer) { _req.consumer->mark_disposed(); }
    _req        = std::move(o._req);
    o._req      = {};
    _generation = std::move(o._generation);
    _demand_wait_ns.store(o._demand_wait_ns.exchange(0, std::memory_order_relaxed),
                          std::memory_order_relaxed);
  }
  return *this;
}

void cache_handle::update(scan_stage stage) noexcept
{
  if (!_req.consumer) { return; }
  auto const mapped = to_consumer_stage(stage);
  if (!mapped) { return; }
  std::ignore = _req.consumer->mark(*mapped);
}

bool cache_handle::is_active() const noexcept { return _req.is_active(); }

producer_stage::value cache_handle::producer_state() const noexcept
{
  return _req.producer ? _req.producer->get() : producer_stage::initialized;
}

bool cache_handle::is_prefetch_in_flight() const noexcept
{
  return _req.producer && _req.producer->get() == producer_stage::loading;
}

bool cache_handle::has_started_reading() const noexcept
{
  return _req.consumer && _req.consumer->get() >= consumer_stage::reading;
}

bool cache_handle::wait_until_ready() noexcept
{
  if (!_req.producer) { return false; }
  return _req.producer->wait_till_not_loading();
}

bool cache_handle::wait_until_prepared() noexcept
{
  if (!_req.producer) { return false; }
  return _req.producer->wait_until_prepared();
}

std::exception_ptr cache_handle::failure() const noexcept
{
  if (!_req.failure) { return nullptr; }
  std::lock_guard lk(_req.failure->mtx);
  return _req.failure->failure;
}

std::shared_ptr<const std::vector<cached_chunk*>> cache_handle::chunks() const noexcept
{
  return _req.chunks;
}

cache_handle::operator bool() const noexcept { return static_cast<bool>(_req); }

void cache_generation::subscribe_chunks(std::span<const size_t> incoming,
                                        std::span<const chunk_fill> desired,
                                        std::vector<cached_chunk*>& result,
                                        std::function<void()> const* before_materialise)
{
  assert(incoming.size() == desired.size());
  assert(result.empty());
  result.resize(incoming.size(), nullptr);

  // Claim an already-materialised chunk for this request: count the subscriber
  // and widen the extent it is expected to hold.  merge_fill is itself gated on
  // the chunk's state — it widens only a chunk that has not been loaded yet, so
  // a chunk already `cached` at a narrower extent keeps advertising exactly the
  // bytes somebody wrote, and a request needing more of it correctly misses.
  auto claim = [](cached_chunk* c, chunk_fill want) {
    c->state.add_subscriber();
    std::ignore = c->state.merge_fill(want);
  };

  // Phase 1: under the shared lock, take every slot that is already populated.
  // Only the offsets whose slot is still empty need the exclusive lock.
  std::vector<size_t> missing_indices;  // indices into `incoming`/`result`
  {
    std::shared_lock lock(mtx);
    for (size_t i = 0; i < incoming.size(); ++i) {
      auto const slot = slot_of(incoming[i]);
      if (slot >= slots.size()) { continue; }  // past EOF: leave result[i] null
      if (auto* c = slots[slot]) {
        claim(c, desired[i]);
        result[i] = c;
      } else {
        missing_indices.push_back(i);
      }
    }
    if (missing_indices.empty()) { return; }
  }

  // A throw here stands for growing `missing_indices` or the first
  // `arena.emplace` failing: the existing chunks are subscribed and recorded,
  // and no missing one is materialised.  It does not model a phase-2 failure
  // after some missing chunk was already materialised, subscribed and recorded.
  if (before_materialise != nullptr && *before_materialise) { (*before_materialise)(); }

  // Phase 2: materialise the missing chunks.  Another writer may have filled
  // some of our slots between unlocking and re-locking, so re-check each one.
  {
    std::unique_lock lock(mtx);
    for (size_t idx : missing_indices) {
      auto const slot = slot_of(incoming[idx]);
      auto*& entry    = slots[slot];
      if (entry == nullptr) { entry = arena.emplace(incoming[idx]); }
      claim(entry, desired[idx]);
      result[idx] = entry;
    }
  }
}

std::vector<cached_chunk*> cache_generation::fetch_chunks(std::size_t offset,
                                                          std::size_t size,
                                                          coverage_policy policy) const
{
  if (size == 0) { return {}; }

  auto const first_slot = slot_of(offset);
  auto const last_slot  = slot_of(offset + size - 1);

  std::vector<cached_chunk*> result;
  result.reserve(last_slot - first_slot + 1);

  std::shared_lock lock(mtx);
  if (last_slot >= slots.size()) { return {}; }  // request runs past EOF

  for (auto slot = first_slot; slot <= last_slot; ++slot) {
    auto* c = slots[slot];
    if (c == nullptr) {
      if (policy == coverage_policy::full) { return {}; }  // gap: no positional coverage
      continue;
    }
    result.push_back(c);
  }
  return result;
}

fs_cache::fs_cache(cucascade::memory::memory_reservation_manager& reservation_manager,
                   ioctx* io_ctx,
                   const config& cfg,
                   std::shared_ptr<const cucascade::memory::topology_index> topology_index)
  : _cfg(cfg),
    _pool(std::make_shared<buffer_pool>(
      reservation_manager, cfg.min_prefetching_budget_fraction, cfg.eviction_threshold_fraction)),
    _io_ctx(io_ctx),
    _topology_index(std::move(topology_index)),
    _armed(_io_ctx->can_use_fs_cache()),
    _retire_mtx(std::make_shared<std::shared_mutex>())
{
  _chunk_size          = _pool->chunk_size();
  auto const max_bytes = chunk_state::max_chunk_bytes();
  if (_chunk_size == 0) { throw std::invalid_argument("fs_cache: chunk size must be non-zero"); }
  // Also false for NaN.
  if (!(_cfg.eviction_batch_fraction > 0.0 && _cfg.eviction_batch_fraction <= 1.0)) {
    throw std::invalid_argument(std::format(
      "fs_cache: eviction_batch_fraction must be in (0, 1], got {}", _cfg.eviction_batch_fraction));
  }
  if (_chunk_size > max_bytes) {
    throw std::invalid_argument(
      std::format("fs_cache: chunk size {} exceeds the {}-byte maximum", _chunk_size, max_bytes));
  }

  // Only a deferred-destroy backend can safely release its last owner on the evictor.
  // Resolve that capability here, before the owner's derived destructor can start.
  auto staging_ctx =
    _io_ctx->supports_deferred_destroy() ? _io_ctx->weak_from_this() : std::weak_ptr<ioctx>{};
  _evictor_thread = std::jthread([this, staging_ctx = std::move(staging_ctx)](
                                   const std::stop_token& st) { evict_loop(st, staging_ctx); },
                                 _evictor_stop_source.get_token());
}

exec::completion_controller::slot fs_cache::acquire_inflight_io() noexcept
{
  std::lock_guard lock(_inflight_io_mtx);
  if (_shutting_down.load(std::memory_order_acquire)) { return {}; }
  return _inflight_io.acquire();
}

void fs_cache::close_inflight_io() noexcept
{
  std::lock_guard lock(_inflight_io_mtx);
  _inflight_io.close();
}

void fs_cache::drain_inflight_io() noexcept
{
  std::latch drained{1};
  // Armed before close(), so both orderings land exactly once: with no IO
  // outstanding the callback runs inline on close(), otherwise the last slot to
  // drop fires it from its IO thread.  Stack-allocated stop_callback avoids any
  // heap allocation inside this noexcept teardown path (R02).
  std::stop_callback subscription(_inflight_io.stop_token(), [&drained] { drained.count_down(); });
  close_inflight_io();
  drained.wait();
}

void fs_cache::reclaim_all_chunks() noexcept
{
  // Zero-allocation teardown (R02): swap maps out under _map_mtx, then reclaim
  // and release generations outside _map_mtx / _retire_mtx so neither map
  // destruction nor generation_deleter (which acquires *_retire_mtx) allocates
  // or deadlocks.
  std::size_t stuck = 0;
  decltype(_file_cache) dropped_files;
  decltype(_generations_by_path) dropped_paths;
  {
    std::unique_lock lk(_map_mtx);
    dropped_files.swap(_file_cache);
    dropped_paths.swap(_generations_by_path);
  }
  for (auto& [_, generation] : dropped_files) {
    if (!generation) { continue; }
    std::unique_lock elk(generation->mtx);
    // Ignoring subscribers is safe here: no query can be concurrently
    // executing while a cache is reset/torn down. mark_evicting() still
    // unconditionally refuses a chunk with an active pin, so this can
    // never pull a buffer out from under a live reader.
    stuck += reclaim_chunk_buffers(*generation, *_pool, /*only_unsubscribed=*/false).stuck;
  }
  // Retired generations are out of _file_cache but may still be held by a
  // reader of the old version; reclaim them too rather than leaving their
  // buffers checked out until that reader lets go.
  for (auto& [_, family] : dropped_paths) {
    for (auto const& weak : family) {
      auto generation = weak.lock();
      if (!generation || !generation->retired.load(std::memory_order_acquire)) { continue; }
      std::unique_lock elk(generation->mtx);
      stuck += reclaim_chunk_buffers(*generation, *_pool, /*only_unsubscribed=*/false).stuck;
    }
  }
  dropped_files.clear();
  dropped_paths.clear();
  if (stuck > 0) {
    CUCASCADE_LOG_WARN(
      "[fs_cache] {} chunk(s) still pinned at cache teardown; their buffers were not "
      "reclaimed",
      stuck);
  }
}

void fs_cache::shutdown() noexcept
{
  if (_shutdown_started.exchange(true, std::memory_order_acq_rel)) {
    _shutdown_done.wait(false, std::memory_order_acquire);
    return;
  }
  _shutting_down.store(true, std::memory_order_release);
  _evictor_stop_source.request_stop();

  // The IO completions write into file entries this object owns, so they have
  // to have run before any of it is torn down.
  drain_inflight_io();
  if (_evictor_thread.joinable()) { _evictor_thread.join(); }
  // A synchronous eviction request queued during shutdown must not
  // leave its caller parked after the worker exits.
  drain_and_abandon(_eviction_queue);

  // Every retirement has drained. Detach so the poll destructor never reaches
  // for caller-owned stream handles that may be destroyed before the cache.
  _completion_poll.detach();
  std::ignore = _completion_poll.quiesce();

  // evict_loop breaks out on the stop signal without reclaiming (see its
  // shutdown check), so every chunk still resident here would otherwise leak
  // its buffer out of the underlying fixed_size_host_memory_resource for the
  // rest of the process's life. Reclaim everything ourselves now that no IO
  // or evictor activity can race chunk state.
  reclaim_all_chunks();
  _shutdown_done.store(true, std::memory_order_release);
  _shutdown_done.notify_all();
}

fs_cache::~fs_cache() { shutdown(); }

// ===========================================================================
// insert
// ===========================================================================

std::shared_ptr<cache_generation> fs_cache::get_or_create_generation(const io_object& obj)
{
  // Keyed by the object's identity, not its locator: separate opens of an
  // unchanged file (equal local stat identity) share one generation, so
  // adjacent splits share their boundary chunks, while a replaced file or a
  // new object version gets a new generation that retires the old one.
  auto const key = obj.identity_cache_key();
  {
    std::shared_lock lk(_map_mtx);
    if (auto it = _file_cache.find(key); it != _file_cache.end()) { return it->second; }
  }

  std::vector<std::shared_ptr<cache_generation>> superseded;
  std::shared_ptr<cache_generation> created;
  {
    std::unique_lock ulk(_map_mtx);
    auto it = _file_cache.find(key);
    if (it != _file_cache.end()) { return it->second; }

    auto& family = _generations_by_path[obj.object_path()];
    std::erase_if(family, [](auto const& weak) { return weak.expired(); });
    for (auto const& weak : family) {
      // An invalidated generation holds bytes from before a write: never reuse it.
      if (auto alive = weak.lock();
          alive && alive->key == key && !alive->invalidated.load(std::memory_order_acquire)) {
        return alive;
      }
    }

    created              = std::shared_ptr<cache_generation>(new cache_generation(),
                                                generation_deleter{_pool, _retire_mtx});
    created->file_size   = obj.size();
    created->io_obj      = obj.shared_from_this();
    created->key         = key;
    created->object_path = obj.object_path();
    created->chunk_size  = _chunk_size;
    // One slot per chunk-aligned position in the file — the same capacity the
    // sorted chunk vector used to reserve, but indexable instead of searchable.
    auto const n_slots =
      obj.size() / _chunk_size + static_cast<size_t>(obj.size() % _chunk_size != 0);
    created->slots.assign(n_slots, nullptr);
    created->reclaim_claimed.reserve(n_slots);
    created->reclaim_batch.reserve(n_slots);
    family.reserve(family.size() + 1);
    superseded.reserve(family.size());
    _file_cache.emplace(key, created);

    for (auto const& weak : family) {
      auto older = weak.lock();
      if (!older || older->retired.load(std::memory_order_acquire)) { continue; }
      older->retired.store(true, std::memory_order_release);
      if (auto old_it = _file_cache.find(older->key);
          old_it != _file_cache.end() && old_it->second == older) {
        _file_cache.erase(old_it);
      }
      superseded.push_back(std::move(older));
    }
    family.push_back(created);
  }
  for (auto const& older : superseded) {
    reclaim_idle_chunks(*older);
  }
  return created;
}

void fs_cache::reclaim_idle_chunks(cache_generation& generation) noexcept
{
  std::unique_lock elk(generation.mtx);
  std::ignore = reclaim_chunk_buffers(generation, *_pool, /*only_unsubscribed=*/true);
}

std::size_t fs_cache::generation_count(std::string_view object_path) const noexcept
{
  std::shared_lock lk(_map_mtx);
  auto const it = _generations_by_path.find(object_path);
  if (it == _generations_by_path.end()) { return 0; }
  return static_cast<std::size_t>(
    std::ranges::count_if(it->second, [](auto const& weak) { return !weak.expired(); }));
}

void fs_cache::invalidate(std::string_view object_path) noexcept
{
  if (_shutting_down.load(std::memory_order_acquire)) { return; }
  try {
    {
      // Most writes target paths the cache never saw (spill files, outputs).
      std::shared_lock lk(_map_mtx);
      if (!_generations_by_path.contains(object_path)) { return; }
    }
    // Retiring a generation is allocation-free and comes first: once a write
    // returns, no generation of the path is handed out again, whatever happens
    // below.  Only collecting them for the eager reclaim of their idle chunks
    // allocates; if that fails, a retired generation's chunks are reclaimed when
    // its last owner lets go of it instead.
    std::vector<std::shared_ptr<cache_generation>> retired;
    {
      std::unique_lock ulk(_map_mtx);
      auto const it = _generations_by_path.find(object_path);
      if (it == _generations_by_path.end()) { return; }
      bool collect = true;
      try {
        retired.reserve(it->second.size());
      } catch (...) {
        collect = false;
      }
      for (auto const& weak : it->second) {
        auto generation = weak.lock();
        if (!generation || generation->invalidated.load(std::memory_order_acquire)) { continue; }
        // Same retirement a superseding generation performs
        // (get_or_create_generation), plus the flag that keeps the generation
        // from being handed out again.
        generation->invalidated.store(true, std::memory_order_release);
        generation->retired.store(true, std::memory_order_release);
        if (auto map_it = _file_cache.find(generation->key);
            map_it != _file_cache.end() && map_it->second == generation) {
          _file_cache.erase(map_it);
        }
        if (collect) { retired.push_back(std::move(generation)); }  // capacity reserved
      }
    }
    for (auto const& generation : retired) {
      reclaim_idle_chunks(*generation);
    }
  } catch (...) {
    // Only taking the map lock can fail here (std::system_error).
    CUCASCADE_LOG_ERROR("[fs_cache] invalidate failed for '{}'",
                        cucascade::io::detail::diagnostic_path(object_path));
  }
}

fs_cache::pending_invalidation::pending_invalidation(
  fs_cache* cache, std::string object_path, exec::completion_controller::slot slot) noexcept
  : _cache(cache), _object_path(std::move(object_path)), _slot(std::move(slot))
{
}

fs_cache::pending_invalidation::pending_invalidation(pending_invalidation&& other) noexcept
  : _cache(std::exchange(other._cache, nullptr)),
    _object_path(std::move(other._object_path)),
    _slot(std::move(other._slot))
{
}

fs_cache::pending_invalidation& fs_cache::pending_invalidation::operator=(
  pending_invalidation&& other) noexcept
{
  if (this != &other) {
    fire();
    _cache       = std::exchange(other._cache, nullptr);
    _object_path = std::move(other._object_path);
    _slot        = std::move(other._slot);
  }
  return *this;
}

void fs_cache::pending_invalidation::fire() noexcept
{
  auto* const cache = std::exchange(_cache, nullptr);
  if (cache == nullptr) { return; }
  cache->invalidate(_object_path);
  // Releasing the slot last lets a destructor waiting in drain_inflight_io()
  // proceed only once the invalidation is done with the cache.
  _slot = {};
}

fs_cache::pending_invalidation fs_cache::invalidate_later(std::string object_path) noexcept
{
  auto slot = acquire_inflight_io();
  if (!slot) { return {}; }
  return pending_invalidation{this, std::move(object_path), std::move(slot)};
}

std::size_t fs_cache::retired_generation_count() const noexcept
{
  std::shared_lock lk(_map_mtx);
  std::size_t retired = 0;
  for (auto const& [_, family] : _generations_by_path) {
    for (auto const& weak : family) {
      if (auto generation = weak.lock();
          generation && generation->retired.load(std::memory_order_acquire)) {
        ++retired;
      }
    }
  }
  return retired;
}

cache_handle fs_cache::initiate_prefetching_request(const io_object& obj,
                                                    std::span<const byte_range> ranges,
                                                    std::optional<int> gpu_id,
                                                    std::uint8_t eviction_priority,
                                                    bool bridge_gaps)
{
  if (!_armed) { return cache_handle(); }

  auto generation = get_or_create_generation(obj);
  auto& file      = *generation;

  const size_t chunk_bytes = _chunk_size;

  // Normalise the request set to what the backend actually addresses BEFORE
  // mapping it onto chunks.
  //
  // Widen each range to the backend's alignment (a page for an O_DIRECT file, a
  // single byte for an object store), then fuse ranges close enough that
  // bridging the gap beats issuing a second request.  Doing it here, once, is
  // what stops a chunk being touched by several small ranges anchored to
  // opposite edges -- `merge` folds those to a whole-chunk fill, and the whole
  // chunk is then read to serve a few kilobytes.
  auto const alignment = std::max<size_t>(1, _io_ctx->min_alignment_requirement());
  auto const gap       = bridge_gaps ? _io_ctx->merge_gap_size() : std::size_t{0};

  std::vector<std::pair<size_t, size_t>> spans;  // [lo, hi), aligned and EOF-clamped
  spans.reserve(ranges.size());
  for (const auto& r : ranges) {
    if (r.offset() < 0 || r.size() <= 0) { continue; }
    auto const lo = static_cast<size_t>(r.offset());
    if (lo >= obj.size()) { continue; }

    auto const requested    = static_cast<size_t>(r.size());
    auto const logical_size = std::min(requested, obj.size() - lo);
    auto const logical_hi   = lo + logical_size;
    auto const aligned_lo   = lo - (lo % alignment);
    auto aligned_hi         = logical_hi;
    if (auto const remainder = aligned_hi % alignment; remainder != 0) {
      auto const delta = alignment - remainder;
      aligned_hi       = delta > obj.size() - aligned_hi ? obj.size() : aligned_hi + delta;
    }
    if (aligned_hi > aligned_lo) { spans.emplace_back(aligned_lo, aligned_hi); }
  }
  std::ranges::sort(spans);

  std::vector<std::pair<size_t, size_t>> merged;
  merged.reserve(spans.size());
  for (auto const& [lo, hi] : spans) {
    // `<=` so exactly-adjacent ranges fuse even at gap 0.
    if (!merged.empty() && (lo <= merged.back().second || lo - merged.back().second <= gap)) {
      merged.back().second = std::max(merged.back().second, hi);
    } else {
      merged.emplace_back(lo, hi);
    }
  }

  // Enumerate the chunk-aligned positions the merged ranges touch, together
  // with the extent each one is actually wanted for.  Still derived from the
  // ranges rather than a chunk-aligned coalesce of them: coalescing to chunk
  // granularity would pull in whole chunks that no range touches, and since
  // every chunk issues its own IO segment sized to its extent, those chunks
  // would be pure over-read.
  std::vector<std::pair<size_t, chunk_fill>> wanted;
  for (auto const& [lo, hi] : merged) {
    auto off = (lo / chunk_bytes) * chunk_bytes;
    while (off < hi) {
      wanted.emplace_back(off, needed_fill(off, chunk_bytes, lo, hi));
      if (chunk_bytes > std::numeric_limits<size_t>::max() - off) { break; }
      off += chunk_bytes;
    }
  }
  std::ranges::sort(wanted, {}, [](auto const& w) { return w.first; });

  // Collapse to unique offsets, folding the extents of ranges that share a chunk.
  std::vector<size_t> chunk_offsets;  // sorted, unique, chunk-aligned
  std::vector<chunk_fill> desired;    // index-parallel with chunk_offsets
  chunk_offsets.reserve(wanted.size());
  desired.reserve(wanted.size());
  for (auto const& [off, fill] : wanted) {
    if (!chunk_offsets.empty() && chunk_offsets.back() == off) {
      desired.back() = merge(desired.back(), fill);
    } else {
      chunk_offsets.push_back(off);
      desired.push_back(fill);
    }
  }

  prefetch_request req;
  req.obj        = obj.shared_from_this();
  req.producer   = std::make_shared<producer_stage>();
  req.consumer   = std::make_shared<consumer_stage>();
  req.failure    = std::make_shared<prefetch_failure_slot>();
  req.generation = generation;
  req.timestamp  = _ticker.load(std::memory_order_relaxed);

  // Until the evictor owns the request, this guard owns every subscription
  // acquired for it: a failure part-way through acquisition, allocating the
  // request or enqueueing it drops each one exactly once.  `generation` keeps
  // the recorded chunks alive until the rollback completes.
  auto subscribed = std::make_shared<std::vector<cached_chunk*>>();
  struct subscription_rollback {
    std::vector<cached_chunk*> const& chunks;
    bool committed = false;
    ~subscription_rollback()
    {
      if (committed) { return; }
      for (auto* chunk : chunks) {
        if (chunk != nullptr) { chunk->state.drop_subscriber(); }
      }
    }
  } rollback{*subscribed};
  auto& chunks_to_fetch = *subscribed;
  file.subscribe_chunks(chunk_offsets, desired, chunks_to_fetch, &_before_chunk_materialise);
  // Offsets past EOF have no slot.  Drop them while keeping the requested
  // extents index-parallel, reusing the normalized extents instead of
  // allocating a second per-chunk vector.
  std::size_t count = 0;
  for (std::size_t i = 0; i < chunks_to_fetch.size(); ++i) {
    if (!chunks_to_fetch[i]) continue;
    chunks_to_fetch[count] = chunks_to_fetch[i];
    desired[count++]       = desired[i];
  }
  chunks_to_fetch.resize(count);
  desired.resize(count);
  // Raise (never lower) the eviction priority of every chunk this request names. A reclaim that
  // races this clears it; prepare raises it again when it attaches the refill's buffers.
  for (auto* c : chunks_to_fetch) {
    c->raise_eviction_priority(eviction_priority);
  }
  req.eviction_priority = eviction_priority;
  req.required_fills    = std::make_shared<const std::vector<chunk_fill>>(std::move(desired));
  req.chunks            = subscribed;
  // Resolve the preferred NUMA node for staging buffers from the target GPU's
  // topology; -1 (no preference) when no GPU hint or the GPU is out of scope.
  if (gpu_id && _topology_index) { req.preferred_numa = _topology_index->numa_node_of(*gpu_id); }

  std::ignore              = req.producer->mark_queued();
  prefetch_request tracked = req;
  tracked.obj.reset();
  if (_before_request_enqueue) { _before_request_enqueue(); }
  if (!_eviction_queue.enqueue(cache_request{std::move(tracked)})) { throw std::bad_alloc(); }
  rollback.committed = true;  // The evictor now owns exactly one release per subscription.

  return cache_handle(std::move(req), std::move(generation));
}

bool fs_cache::refresh_if_cached(const io_object& obj,
                                 std::span<const byte_range> ranges,
                                 std::uint8_t eviction_priority)
{
  if (!_armed) { return false; }
  auto const generation = generation_for(obj, nullptr);
  if (!generation) { return false; }
  for (auto const& r : ranges) {
    if (r.offset() < 0 || r.size() <= 0) { continue; }
    auto const lo = static_cast<size_t>(r.offset());
    if (lo >= obj.size()) { continue; }
    range const wanted{lo, std::min(static_cast<size_t>(r.size()), obj.size() - lo)};
    auto const chunks =
      generation->fetch_chunks(wanted.offset, wanted.size, coverage_policy::partial);
    auto const positions = (wanted.end() - 1) / _chunk_size - wanted.offset / _chunk_size + 1;
    if (chunks.size() != positions) { return false; }
    for (auto* chunk : chunks) {
      auto const needed = intersect(wanted, range{chunk->offset, _chunk_size});
      // The pin keeps the chunk from being reclaimed while its priority is raised.
      if (!chunk->state.try_pin_covering(chunk->offset, _chunk_size, needed.offset, needed.end())) {
        return false;
      }
      chunk->raise_eviction_priority(eviction_priority);
      chunk->state.release_read();
    }
  }
  return true;
}

void fs_cache::lower_eviction_priority(std::string const& identity_key,
                                       std::span<const byte_range> ranges)
{
  if (!_armed) { return; }
  std::shared_ptr<cache_generation> generation;
  {
    std::shared_lock lk(_map_mtx);
    auto const it = _file_cache.find(identity_key);
    if (it == _file_cache.end()) { return; }
    generation = it->second;
  }
  auto const file_size = generation->file_size;
  for (auto const& r : ranges) {
    if (r.offset() < 0 || r.size() <= 0) { continue; }
    auto const lo = static_cast<size_t>(r.offset());
    if (lo >= file_size) { continue; }
    range const wanted{lo, std::min(static_cast<size_t>(r.size()), file_size - lo)};
    for (auto* chunk :
         generation->fetch_chunks(wanted.offset, wanted.size, coverage_policy::partial)) {
      // The pin keeps the chunk from being reclaimed and refilled while its priority is cleared.
      auto const held = intersect(wanted, range{chunk->offset, _chunk_size});
      if (!chunk->state.try_pin_covering(chunk->offset, _chunk_size, held.offset, held.end())) {
        continue;
      }
      chunk->lower_pinned_eviction_priority();
      chunk->state.release_read();
    }
  }
}

fs_cache::counters_snapshot fs_cache::counters() const noexcept { return sample_counters(); }

prepare_result fs_cache::prepare_request(prefetch_request& req, bool wait_for_eviction)
{
  // Never allocate for a request the consumer has already moved past.  A request
  // is handed to the evictor when it is created, and once its consumer disposes
  // the evictor releases its subscriber references and retires it from the
  // batch -- so buffers attached after that point are named by nothing, and
  // nothing will ever reclaim them.  Abandon instead: terminal and notified, so
  // no waiter is stranded on the transient `preparing` stage.
  if (!req.chunks || req.has_fallen_behind()) {
    req.producer->mark_abandoned();
    return prepare_result::fallen_behind;
  }

  auto const producer_state = req.producer->get();
  if (producer_state >= producer_stage::prepared && producer_state != producer_stage::abandoned) {
    return prepare_result::prepared;
  }
  if (producer_state != producer_stage::queued) { return prepare_result::unavailable; }

  std::ignore        = _completion_poll.drain_all();
  auto const& chunks = *req.chunks;
  // A reclaim since this request raised its chunks cleared their priority. Raise them again on
  // every path that leaves the request retryable, so a refill of a range this request named, by
  // this request or by another, keeps the priority even if this request is never retried.
  auto const restore_eviction_priority = [&] {
    for (auto* c : chunks) {
      c->raise_eviction_priority(req.eviction_priority);
    }
  };

  auto n_chunks_needed = static_cast<std::size_t>(std::ranges::count_if(
    chunks, [](cached_chunk* c) { return c->state.get_state() == chunk_state::empty; }));

  int numa_allocated = req.preferred_numa;
  auto buffers       = _pool->allocate_bulk(n_chunks_needed, numa_allocated);
  if (buffers.size() != n_chunks_needed) {
    auto const shortage = n_chunks_needed - buffers.size();
    if (!buffers.empty()) { _pool->deallocate_bulk(std::move(buffers), numa_allocated); }
    if (!wait_for_eviction) {
      // Get reclamation moving without stalling the scan-input constructor.
      // Keep the completion so a readahead retry can wait for this pass
      // instead of enqueueing a duplicate demand for the same shortfall.
      if ((!req.pending_eviction || req.pending_eviction->try_wait()) &&
          !_shutting_down.load(std::memory_order_acquire)) {
        auto processed = std::make_shared<std::latch>(1);
        if (_eviction_queue.enqueue(
              cache_request{eviction_request{shortage * _chunk_size, processed}})) {
          req.pending_eviction = std::move(processed);
        }
      }
      restore_eviction_priority();
      return prepare_result::allocation_failed;
    }

    // Wait until the evictor has completed a pass for this shortfall before
    // retrying. The producer stays queued throughout, so memory pressure never
    // makes the request terminal.
    if (req.has_fallen_behind()) {
      req.producer->mark_abandoned();
      return prepare_result::fallen_behind;
    }
    if (req.pending_eviction) {
      req.pending_eviction->wait();
      req.pending_eviction.reset();
    } else {
      evict_sync(shortage * _chunk_size);
    }
    if (req.has_fallen_behind()) {
      req.producer->mark_abandoned();
      return prepare_result::fallen_behind;
    }

    numa_allocated = req.preferred_numa;
    buffers        = _pool->allocate_bulk(n_chunks_needed, numa_allocated);
    if (buffers.size() != n_chunks_needed) {
      if (!buffers.empty()) { _pool->deallocate_bulk(std::move(buffers), numa_allocated); }
      restore_eviction_priority();
      return prepare_result::allocation_failed;
    }
  }

  // Allocation and synchronous eviction can take long enough for the consumer
  // to reach this split. Recheck immediately before attaching.
  if (req.has_fallen_behind()) {
    if (!buffers.empty()) { _pool->deallocate_bulk(std::move(buffers), numa_allocated); }
    req.producer->mark_abandoned();
    return prepare_result::fallen_behind;
  }

  for (auto* c : chunks) {
    if (buffers.empty()) { break; }
    if (c->state.mark_queued()) {
      auto* buffer = buffers.back();
      buffers.pop_back();
      c->data = reinterpret_cast<uint8_t*>(buffer);
      // Before mark_allocated(): its release publishes the node with the buffer.
      c->numa_node.store(numa_allocated, std::memory_order_relaxed);
      if (!c->state.mark_allocated()) {
        // Hand the buffer back with the chunk describing itself as holding
        // nothing: `data` is only ever written under `queued`, so a chunk left
        // there pointing at a freed buffer would never be corrected.
        c->data = nullptr;
        c->numa_node.store(-1, std::memory_order_relaxed);
        buffers.push_back(buffer);
      }
    }
  }

  if (!buffers.empty()) { _pool->deallocate_bulk(std::move(buffers), numa_allocated); }

  // The count above and this walk are not atomic against the evictor or a
  // reclaim: a chunk still `evicting` when the shortfall was sized may be
  // `empty` by the time the loop reaches it and take a buffer meant for
  // another, so the request can come out of the loop short.  It may instead
  // come back `allocated` or `cached` with its own buffer (a NUMA-scoped
  // reclaim undid a claim on another node's buffer), or still be `evicting` at
  // the check below, which then fails the request retryably.  Publishing a
  // short request anyway would promise buffers it does not have -- the
  // prefetch would claim nothing, settle `ready`, and the consumer would pay
  // for every chunk as a miss.
  if (_before_prepare_publish) { _before_prepare_publish(); }
  // Before the check: a request that comes out short has still attached buffers, and the chunks
  // it lost to a reclaim are empty and will be refilled.
  restore_eviction_priority();
  if (!all_chunks_have_buffers(chunks)) { return prepare_result::allocation_failed; }

  // A reclaim between this request's raise and now cleared it, and the buffers attached above are
  // a refill of what the request asked for: raise them again.
  for (auto* c : chunks) {
    c->raise_eviction_priority(req.eviction_priority);
  }

  // Only now is there something to publish, so only now does the producer enter
  // the `preparing` window: every path above leaves it `queued` and retryable,
  // which is what `allocation_failed` promises its caller.
  if (!req.producer->mark_preparing()) {
    auto const state = req.producer->get();
    return state >= producer_stage::prepared && state != producer_stage::abandoned
             ? prepare_result::prepared
             : prepare_result::unavailable;
  }

  std::ignore = req.producer->mark_prepared();
  return prepare_result::prepared;
}

std::shared_ptr<cache_generation> fs_cache::generation_for(const io_object& obj,
                                                           cache_handle* handle) const
{
  if (handle != nullptr && *handle && handle->_generation) { return handle->_generation; }
  // Built before the lock: identity() is virtual and the key allocates, and
  // writers of the map wait behind this shared lock.
  auto const key = obj.identity_cache_key();
  std::shared_lock lk(_map_mtx);
  auto const it = _file_cache.find(key);
  return it == _file_cache.end() ? nullptr : it->second;
}

std::vector<cached_chunk*> fs_cache::ranges_in_cache(cache_generation const* generation,
                                                     size_t offset,
                                                     size_t size,
                                                     coverage_policy policy,
                                                     cache_handle* handle) const
{
  auto chunks = ranges_in_handle(offset, size, policy, handle);
  if (!chunks.empty()) { return chunks; }
  if (generation == nullptr) { return {}; }
  return generation->fetch_chunks(offset, size, policy);
}

std::vector<cached_chunk*> fs_cache::ranges_in_handle(std::size_t offset,
                                                      std::size_t size,
                                                      coverage_policy policy,
                                                      cache_handle* handle) const
{
  if (handle == nullptr || !*handle) { return {}; }
  auto requested = handle->chunks();
  if (!requested) { return {}; }
  return find_entry(*requested, offset, size, policy, _chunk_size);
}

void fs_cache::await_inflight_prefetch(const io_object& obj,
                                       std::span<const slice> requests,
                                       cache_handle* handle) const
{
  if (handle == nullptr || !*handle) { return; }

  for (auto const& raw : requests) {
    if (raw.size() == 0 || raw.dst == nullptr || raw.offset() >= obj.size()) { continue; }
    auto const request_size = std::min(raw.size(), obj.size() - raw.offset());
    auto const chunks =
      ranges_in_handle(raw.offset(), request_size, coverage_policy::partial, handle);
    auto const has_loading_chunk = std::ranges::any_of(chunks, [](cached_chunk const* chunk) {
      return chunk->state.get_state() == chunk_state::loading;
    });
    if (has_loading_chunk && handle->is_prefetch_in_flight()) {
      // The prefetch runs on the low tier.  This demand read now waits on it,
      // but the reactor's bounded low service (uring::config::
      // low_service_interval) keeps it progressing even while other high
      // requests keep arriving, so the wait is bounded.
      auto const wait_start = std::chrono::steady_clock::now();
      std::ignore           = handle->wait_until_ready();
      auto const waited     = std::chrono::steady_clock::now() - wait_start;
      handle->_demand_wait_ns.fetch_add(
        static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(waited).count()),
        std::memory_order_relaxed);
      return;
    }
  }
}

namespace {

// A directly constructed cache has an external owner. Distinguish an empty
// control block at admission from a shared cache that expires before start.
class read_cache_ref {
 public:
  explicit read_cache_ref(fs_cache& cache) noexcept : _weak(cache.weak_from_this())
  {
    std::weak_ptr<fs_cache> const empty;
    if (!_weak.owner_before(empty) && !empty.owner_before(_weak)) { _external = &cache; }
  }

  [[nodiscard]] std::shared_ptr<fs_cache> lock() const noexcept
  {
    if (_external) { return {std::shared_ptr<fs_cache>{}, _external}; }
    return _weak.lock();
  }

 private:
  std::weak_ptr<fs_cache> _weak;
  fs_cache* _external{nullptr};
};

// Own the descriptors until start. A scalar read fits inside the source.
class read_slices {
 public:
  explicit read_slices(std::span<io::slice const> requests)
  {
    if (requests.size() == 1) {
      _storage.emplace<io::slice>(requests.front());
    } else {
      _storage.emplace<std::vector<io::slice>>(requests.begin(), requests.end());
    }
  }

  [[nodiscard]] std::span<io::slice const> view() const noexcept
  {
    if (auto const* single = std::get_if<io::slice>(&_storage)) { return {single, 1}; }
    return std::get<std::vector<io::slice>>(_storage);
  }

 private:
  std::variant<io::slice, std::vector<io::slice>> _storage;
};

}  // namespace

class fs_cache::cache_host_read_source final : public io::detail::async_source<std::size_t> {
 public:
  cache_host_read_source(ioctx* ctx_raw,
                         bool ctx_managed,
                         std::weak_ptr<ioctx> ctx_weak,
                         std::shared_ptr<ioctx> ctx_keepalive,
                         read_cache_ref cache_ref,
                         std::shared_ptr<io_object const> obj_owner,
                         read_slices slices,
                         cache_handle* handle,
                         io_priority priority) noexcept
    : _ctx_raw(ctx_raw),
      _ctx_weak(std::move(ctx_weak)),
      _ctx_keepalive(std::move(ctx_keepalive)),
      _cache_ref(std::move(cache_ref)),
      _obj_owner(std::move(obj_owner)),
      _slices(std::move(slices)),
      _handle(handle),
      _priority(priority),
      _ctx_managed(ctx_managed),
      _attribution(ctx_raw != nullptr ? ctx_raw->attribution_ledger() : nullptr),
      _attribution_role(ctx_raw != nullptr ? ctx_raw->attribution_role()
                                           : io_attribution_role::none)
  {
  }

  void start(io::detail::waiter<std::size_t>& w) noexcept override
  {
    io::detail::defer_destroy_scope const defer_guard;
    if (_stop_requested.load(std::memory_order_acquire)) {
      _ctx_keepalive.reset();
      w.complete_stopped();
      return;
    }
    if (!_ctx_keepalive && _ctx_managed && _ctx_weak.expired()) {
      auto err = io::detail::make_error_ptr_from([] {
        return std::system_error(std::make_error_code(std::errc::operation_canceled),
                                 "ioctx: context destroyed before cache host read start");
      });
      if (!w.external_failure_attribution) {
        io_attribution_commit{_attribution, _attribution_role}.commit_failure_category(
          /*canceled=*/true);
      }
      w.complete_error(std::move(err), /*is_canceled=*/true);
      return;
    }

    auto cache = _cache_ref.lock();
    if (!cache) {
      fail_cache_closed(w);
      return;
    }
    auto admission = cache->acquire_inflight_io();
    if (!admission) {
      cache.reset();
      fail_cache_closed(w);
      return;
    }

    struct hit_copy {
      cached_chunk* chunk;
      range requested;
      std::uint8_t* dst;
    };

    fs_cache* const cache_ptr = cache.get();
    std::shared_ptr<exec::completion_controller::slot> lifetime;
    std::vector<cached_chunk*> claimed;
    std::vector<hit_copy> hits;
    std::vector<prepared_io_slice> prepared;
    std::size_t logical_bytes = 0;
    std::size_t n_hits        = 0;
    std::size_t n_loads       = 0;
    std::size_t n_misses      = 0;

    try {
      lifetime = std::make_shared<exec::completion_controller::slot>(std::move(admission));
      // Slot now pins cache lifetime; release temporary shared_ptr<fs_cache> immediately.
      cache.reset();

      std::ignore = cache_ptr->_completion_poll.drain_all();
      // D4-B-02 (2A): bypass inflight prefetch wait when re-entering from a completion callback.
      if (!io::detail::in_completion_callback_scope()) {
        cache_ptr->await_inflight_prefetch(*_obj_owner, _slices.view(), _handle);
      }
      if (_stop_requested.load(std::memory_order_acquire)) {
        lifetime.reset();
        _ctx_keepalive.reset();
        w.complete_stopped();
        return;
      }

      _generation = cache_ptr->generation_for(*_obj_owner, _handle);
      for (auto const& raw : _slices.view()) {
        if (raw.size() == 0) { continue; }
        if (raw.dst == nullptr) { throw std::invalid_argument("host readv destination is null"); }
        if (raw.offset() >= _obj_owner->size()) { continue; }
        auto const request_size = std::min(raw.size(), _obj_owner->size() - raw.offset());
        if (request_size > std::numeric_limits<std::size_t>::max() - logical_bytes) {
          throw std::overflow_error("host cache read byte count overflow");
        }
        logical_bytes += request_size;

        range const request_rng{raw.offset(), request_size};
        auto chunks      = cache_ptr->ranges_in_cache(_generation.get(),
                                                 request_rng.offset,
                                                 request_rng.size,
                                                 coverage_policy::partial,
                                                 _handle);
        std::size_t ci   = 0;
        auto const first = (request_rng.offset / cache_ptr->_chunk_size) * cache_ptr->_chunk_size;
        auto const last =
          ((request_rng.end() - 1) / cache_ptr->_chunk_size) * cache_ptr->_chunk_size;
        auto const positions     = ((last - first) / cache_ptr->_chunk_size) + 1;
        auto const request_first = prepared.size();
        std::shared_ptr<prepared_io_completion> fill_completion;
        reserve_additional(hits, chunks.size());
        reserve_additional(claimed, chunks.size());

        for (std::size_t position = 0; position < positions; ++position) {
          auto const off = first + position * cache_ptr->_chunk_size;
          while (ci < chunks.size() && chunks[ci]->offset < off) {
            ++ci;
          }
          cached_chunk* chunk =
            ci < chunks.size() && chunks[ci]->offset == off ? chunks[ci] : nullptr;
          range const needed = intersect(request_rng, range{off, cache_ptr->_chunk_size});
          auto* piece_dst    = raw.dst + (needed.offset - request_rng.offset);

          if (chunk != nullptr && chunk->state.try_pin_covering(
                                    off, cache_ptr->_chunk_size, needed.offset, needed.end())) {
            hits.push_back(hit_copy{chunk, needed, piece_dst});
            ++n_hits;
            continue;
          }

          chunk_fill fill;
          if (chunk != nullptr && _ctx_raw->supports_vector_host_read() &&
              chunk->state.take_loading_merging(
                needed_fill(off, cache_ptr->_chunk_size, needed.offset, needed.end()), fill)) {
            claimed.push_back(chunk);
            ++n_loads;
            if (!fill_completion) {
              auto const chunk_size = cache_ptr->_chunk_size;
              fill_completion       = std::make_shared<prepared_io_completion>(
                [chunk_size, request_rng, request_dst = raw.dst, lifetime](
                  std::span<cached_chunk* const> completed, bool host_ok) noexcept {
                  std::ignore = lifetime;
                  if (!host_ok) {
                    for (auto* current : completed) {
                      std::ignore = current->state.mark_load_failed();
                    }
                    return;
                  }
                  for (auto* current : completed) {
                    auto const copy_rng =
                      intersect(request_rng, range{current->offset, chunk_size});
                    if (!copy_rng.empty()) {
                      std::memcpy(request_dst + (copy_rng.offset - request_rng.offset),
                                  current->data + (copy_rng.offset - current->offset),
                                  copy_rng.size);
                    }
                  }
                  for (auto* current : completed) {
                    std::ignore = current->state.mark_cached();
                  }
                });
            }
            if (!merge_fill(prepared,
                            request_first,
                            needed,
                            chunk,
                            nullptr,
                            cache_ptr->_chunk_size,
                            cache_ptr->_cfg.max_merged_fill_bytes)) {
              prepared.emplace_back(needed, host_buffer{std::vector<cached_chunk*>{chunk}});
              prepared.back().on_complete = fill_completion;
            }
            continue;
          }

          if (merge_miss(prepared, request_first, needed, piece_dst)) {
            ++n_misses;
            continue;
          }
          prepared.emplace_back(needed, host_buffer{piece_dst});
          ++n_misses;
        }
      }
    } catch (...) {
      auto err = std::current_exception();
      for (auto const& copy : hits) {
        copy.chunk->state.release_read();
      }
      for (auto* chunk : claimed) {
        std::ignore = chunk->state.mark_load_failed();
      }
      _generation.reset();
      lifetime.reset();
      cache.reset();
      _ctx_keepalive.reset();
      if (!w.external_failure_attribution) {
        io_attribution_commit{_attribution, _attribution_role}.commit_failure(err);
      }
      w.complete_error(std::move(err));
      return;
    }

    _logical_bytes         = logical_bytes;
    _waiter                = &w;
    bool const has_backend = !prepared.empty();

    cache_ptr->_counters.hits.fetch_add(n_hits, std::memory_order_relaxed);
    cache_ptr->_counters.h2d.fetch_add(n_loads, std::memory_order_relaxed);
    cache_ptr->_counters.misses.fetch_add(n_misses, std::memory_order_relaxed);

    auto copy_hits = [&]() noexcept {
      std::uint64_t host_hit_bytes = 0;
      bool copy_stopped            = false;
      for (std::size_t i = 0; i < hits.size(); ++i) {
        if (_stop_requested.load(std::memory_order_acquire)) {
          copy_stopped = true;
          for (std::size_t j = i; j < hits.size(); ++j) {
            hits[j].chunk->state.release_read();
          }
          break;
        }
        auto const& copy = hits[i];
        std::memcpy(copy.dst,
                    copy.chunk->data + (copy.requested.offset - copy.chunk->offset),
                    copy.requested.size);
        host_hit_bytes += copy.requested.size;
        copy.chunk->state.release_read();
      }
      hits.clear();
      return std::pair{host_hit_bytes,
                       copy_stopped || _stop_requested.load(std::memory_order_acquire)};
    };

    if (has_backend) {
      auto const resolved = resolve_priority(_priority, io_priority::high);
      for (auto& io_slice : prepared) {
        io_slice.priority = resolved;
      }
      auto backend_sender = _ctx_raw->host_device_readv_async_io(*_obj_owner, std::move(prepared));
      claimed.clear();
      if (io::detail::is_inline_error(backend_sender)) {
        for (auto const& copy : hits) {
          copy.chunk->state.release_read();
        }
        hits.clear();
        lifetime.reset();
        _backend_rejected_at_call = true;
        io::detail::source_ref<std::size_t> local_keep(this, io::detail::retain_ref);
        _remaining_legs.store(1, std::memory_order_release);
        this->add_ref();
        _backend_op.emplace(io::detail::in_place_from([&]() noexcept {
          return stdexec::connect(std::move(backend_sender), backend_receiver{this});
        }));
        stdexec::start(*_backend_op);
        return;
      }

      // Two legs: backend async leg + local memcpy leg. Hold a local ref so `this`
      // survives the synchronous memcpy loop even if the backend completes first.
      io::detail::source_ref<std::size_t> local_leg(this, io::detail::retain_ref);
      _remaining_legs.store(2, std::memory_order_release);
      this->add_ref();
      _backend_op.emplace(io::detail::in_place_from([&]() noexcept {
        return stdexec::connect(std::move(backend_sender), backend_receiver{this});
      }));
      stdexec::start(*_backend_op);

      auto const [host_hit_bytes, copy_stopped] = copy_hits();
      lifetime.reset();
      _copy_hit_bytes = copy_stopped ? 0 : host_hit_bytes;
      _copy_stopped   = copy_stopped;
      if (_remaining_legs.fetch_sub(1, std::memory_order_acq_rel) == 1) { this->finalize(); }
      return;
    }

    claimed.clear();
    auto const [host_hit_bytes, copy_stopped] = copy_hits();
    _generation.reset();
    lifetime.reset();
    auto keep_ctx = std::move(_ctx_keepalive);
    if (copy_stopped) {
      w.complete_stopped();
      return;
    }
    if (host_hit_bytes != 0 && _attribution != nullptr) {
      _attribution->record_cache_hit(host_hit_bytes);
      if (_attribution_role != io_attribution_role::none) {
        global_attribution_ledger(_attribution_role).record_cache_hit(host_hit_bytes);
      }
    }
    w.complete_value(logical_bytes);
  }

  void request_stop() noexcept override
  {
    _stop_requested.store(true, std::memory_order_release);
    _child_stop.request_stop();
  }

 private:
  enum class leg_outcome : std::uint8_t {
    ok               = 0,
    stopped          = 1,
    shutdown_stopped = 2,
    canceled         = 3,
    error            = 4,
  };

  struct backend_receiver {
    using receiver_concept                               = stdexec::receiver_t;
    static constexpr bool k_external_failure_attribution = true;

    cache_host_read_source* self;

    [[nodiscard]] child_stop_env get_env() const noexcept
    {
      return {self->_child_stop.get_token()};
    }

    void complete(leg_outcome outcome, std::exception_ptr err) noexcept
    {
      io::detail::defer_destroy_scope const defer_guard;
      auto* raw = self;
      io::detail::source_ref<std::size_t> owner(raw, io::detail::adopt_ref);
      raw->_backend_outcome = outcome;
      raw->_backend_error   = std::move(err);
      if (raw->_remaining_legs.fetch_sub(1, std::memory_order_acq_rel) == 1) { raw->finalize(); }
    }

    void set_value(std::size_t) && noexcept { complete(leg_outcome::ok, nullptr); }

    void set_error(std::exception_ptr err) && noexcept
    {
      complete(leg_outcome::error, std::move(err));
    }

    void set_error_classified(std::exception_ptr err, bool is_canceled) && noexcept
    {
      complete(is_canceled ? leg_outcome::canceled : leg_outcome::error, std::move(err));
    }

    void set_stopped() && noexcept { complete(leg_outcome::stopped, nullptr); }

    void set_stopped_classified(bool by_shutdown) && noexcept
    {
      complete(by_shutdown ? leg_outcome::shutdown_stopped : leg_outcome::stopped, nullptr);
    }
  };

  using backend_op_t =
    decltype(stdexec::connect(std::declval<bytes_sender>(), std::declval<backend_receiver>()));

  void fail_cache_closed(io::detail::waiter<std::size_t>& w) noexcept
  {
    auto keep_ctx = std::move(_ctx_keepalive);
    if (_stop_requested.load(std::memory_order_acquire)) {
      w.complete_stopped();
      return;
    }
    if (!w.external_failure_attribution) {
      io_attribution_commit{_attribution, _attribution_role}.commit_failure_category(
        /*canceled=*/true);
    }
    if (_ctx_raw != nullptr && _ctx_raw->supports_deferred_destroy()) {
      w.complete_stopped(/*by_shutdown=*/true);
      return;
    }
    auto err = io::detail::make_error_ptr_from([] {
      return std::system_error(std::make_error_code(std::errc::operation_canceled),
                               "fs_cache is shutting down");
    });
    w.complete_error(std::move(err), /*is_canceled=*/true);
  }

  void finalize() noexcept
  {
    io::detail::defer_destroy_scope const defer_guard;
    auto keep_ctx = std::move(_ctx_keepalive);
    _generation.reset();
    auto* waiter = _waiter;
    bool const should_attribute =
      !_backend_rejected_at_call && !waiter->external_failure_attribution;

    if (_backend_outcome == leg_outcome::error) {
      if (should_attribute) {
        io_attribution_commit{_attribution, _attribution_role}.commit_failure_category(
          /*canceled=*/false);
      }
      waiter->complete_error(std::move(_backend_error), /*is_canceled=*/false);
      return;
    }
    if (_backend_outcome == leg_outcome::canceled) {
      if (should_attribute) {
        io_attribution_commit{_attribution, _attribution_role}.commit_failure_category(
          /*canceled=*/true);
      }
      waiter->complete_error(std::move(_backend_error), /*is_canceled=*/true);
      return;
    }
    if (_backend_outcome == leg_outcome::shutdown_stopped) {
      if (should_attribute) {
        io_attribution_commit{_attribution, _attribution_role}.commit_failure_category(
          /*canceled=*/true);
      }
      waiter->complete_stopped(/*by_shutdown=*/true);
      return;
    }
    if (_backend_outcome == leg_outcome::stopped || _copy_stopped ||
        _stop_requested.load(std::memory_order_acquire)) {
      waiter->complete_stopped();
      return;
    }
    if (_copy_hit_bytes != 0 && _attribution != nullptr) {
      _attribution->record_cache_hit(_copy_hit_bytes);
      if (_attribution_role != io_attribution_role::none) {
        global_attribution_ledger(_attribution_role).record_cache_hit(_copy_hit_bytes);
      }
    }
    waiter->complete_value(_logical_bytes);
  }

  ioctx* _ctx_raw{nullptr};
  std::weak_ptr<ioctx> _ctx_weak;
  std::shared_ptr<ioctx> _ctx_keepalive;
  read_cache_ref _cache_ref;
  std::shared_ptr<io_object const> _obj_owner;
  read_slices _slices;
  cache_handle* _handle{nullptr};
  io_priority _priority{io_priority::automatic};
  bool _ctx_managed{false};
  std::shared_ptr<io_attribution_ledger> _attribution;
  io_attribution_role _attribution_role{io_attribution_role::none};
  std::shared_ptr<cache_generation> _generation;
  io::detail::waiter<std::size_t>* _waiter{nullptr};
  std::size_t _logical_bytes{0};

  std::atomic<bool> _stop_requested{false};
  stdexec::inplace_stop_source _child_stop;
  std::atomic<std::uint8_t> _remaining_legs{0};

  // Disjoint backend leg state (written only by backend_receiver before fetch_sub).
  leg_outcome _backend_outcome{leg_outcome::ok};
  std::exception_ptr _backend_error;
  bool _backend_rejected_at_call{false};

  // Disjoint local copy leg state (written only by start() thread before fetch_sub).
  std::uint64_t _copy_hit_bytes{0};
  bool _copy_stopped{false};

  std::optional<backend_op_t> _backend_op;
};

class fs_cache::cache_device_read_source final : public io::detail::async_source<std::size_t> {
 public:
  cache_device_read_source(ioctx* ctx_raw,
                           bool ctx_managed,
                           std::weak_ptr<ioctx> ctx_weak,
                           std::shared_ptr<ioctx> ctx_keepalive,
                           read_cache_ref cache_ref,
                           std::shared_ptr<io_object const> obj_owner,
                           read_slices slices,
                           ::cuda::stream_ref stream,
                           cache_handle* handle,
                           io_priority priority) noexcept
    : _ctx_raw(ctx_raw),
      _ctx_weak(std::move(ctx_weak)),
      _ctx_keepalive(std::move(ctx_keepalive)),
      _cache_ref(std::move(cache_ref)),
      _obj_owner(std::move(obj_owner)),
      _slices(std::move(slices)),
      _stream(stream),
      _handle(handle),
      _priority(priority),
      _ctx_managed(ctx_managed),
      _attribution(ctx_raw != nullptr ? ctx_raw->attribution_ledger() : nullptr),
      _attribution_role(ctx_raw != nullptr ? ctx_raw->attribution_role()
                                           : io_attribution_role::none)
  {
  }

  void start(io::detail::waiter<std::size_t>& w) noexcept override
  {
    io::detail::defer_destroy_scope const defer_guard;
    if (_stop_requested.load(std::memory_order_acquire)) {
      _ctx_keepalive.reset();
      w.complete_stopped();
      return;
    }
    if (!_ctx_keepalive && _ctx_managed && _ctx_weak.expired()) {
      auto err = io::detail::make_error_ptr_from([] {
        return std::system_error(std::make_error_code(std::errc::operation_canceled),
                                 "ioctx: context destroyed before cache device read start");
      });
      if (!w.external_failure_attribution) {
        io_attribution_commit{_attribution, _attribution_role}.commit_failure_category(
          /*canceled=*/true);
      }
      w.complete_error(std::move(err), /*is_canceled=*/true);
      return;
    }

    auto cache = _cache_ref.lock();
    if (!cache) {
      fail_cache_closed(w);
      return;
    }
    auto admission = cache->acquire_inflight_io();
    if (!admission) {
      cache.reset();
      fail_cache_closed(w);
      return;
    }

    fs_cache* const cache_ptr      = cache.get();
    bool const cache_while_reading = _ctx_raw->supports_host_to_device_read();

    std::vector<cached_chunk*> pinned;
    std::vector<cached_chunk*> claimed;
    cucascade::cuda::device_copy_batch cached_copies;
    std::vector<prepared_io_slice> prepared;
    std::size_t logical_bytes      = 0;
    std::uint64_t cached_hit_bytes = 0;
    std::size_t reads              = 0;
    std::size_t hits               = 0;
    std::size_t loads              = 0;
    std::size_t misses             = 0;

    std::shared_ptr<exec::completion_controller::slot> lifetime;
    std::shared_ptr<prepared_io_completion> completion;
    std::shared_ptr<cached_copy_retirement> retirement;
    bool has_backend{false};
    bool has_cached{false};

    try {
      lifetime = std::make_shared<exec::completion_controller::slot>(std::move(admission));
      // Slot now pins cache lifetime; release temporary shared_ptr<fs_cache> immediately.
      cache.reset();

      // The I/O API defines null as legacy even in a PTDS-built library.
      // Device and stream resolution happen inside try on the start() thread (§4.4).
      if (_stream.get() == nullptr) { _stream = ::cuda::stream_ref{cudaStreamLegacy}; }
      auto const device_id = rmm::get_current_cuda_device();

      std::ignore = cache_ptr->_completion_poll.drain_all();
      // D4-B-02 (2A): bypass inflight prefetch wait when re-entering from a completion callback.
      if (!io::detail::in_completion_callback_scope()) {
        cache_ptr->await_inflight_prefetch(*_obj_owner, _slices.view(), _handle);
      }
      if (_stop_requested.load(std::memory_order_acquire)) {
        lifetime.reset();
        _ctx_keepalive.reset();
        w.complete_stopped();
        return;
      }

      _generation = cache_ptr->generation_for(*_obj_owner, _handle);
      completion  = std::make_shared<prepared_io_completion>(
        [lifetime](std::span<cached_chunk* const> completed, bool host_ok) noexcept {
          std::ignore = lifetime;
          publish_chunk_fill(completed, host_ok);
        });

      for (auto const& raw : _slices.view()) {
        if (raw.size() == 0) { continue; }
        if (raw.dst == nullptr) { throw std::invalid_argument("device readv destination is null"); }
        if (raw.offset() >= _obj_owner->size()) { continue; }
        auto const request_size = std::min(raw.size(), _obj_owner->size() - raw.offset());
        if (request_size > std::numeric_limits<std::size_t>::max() - logical_bytes) {
          throw std::overflow_error("device cache read byte count overflow");
        }
        logical_bytes += request_size;
        ++reads;

        range const request_rng{raw.offset(), request_size};
        auto chunks      = cache_ptr->ranges_in_cache(_generation.get(),
                                                 request_rng.offset,
                                                 request_rng.size,
                                                 coverage_policy::partial,
                                                 _handle);
        std::size_t ci   = 0;
        auto const first = (request_rng.offset / cache_ptr->_chunk_size) * cache_ptr->_chunk_size;
        auto const last =
          ((request_rng.end() - 1) / cache_ptr->_chunk_size) * cache_ptr->_chunk_size;
        auto const positions     = ((last - first) / cache_ptr->_chunk_size) + 1;
        auto const request_first = prepared.size();
        reserve_additional(pinned, chunks.size());
        reserve_additional(claimed, chunks.size());

        for (std::size_t position = 0; position < positions; ++position) {
          auto const off = first + position * cache_ptr->_chunk_size;
          while (ci < chunks.size() && chunks[ci]->offset < off) {
            ++ci;
          }
          cached_chunk* chunk =
            ci < chunks.size() && chunks[ci]->offset == off ? chunks[ci] : nullptr;
          range const needed = intersect(request_rng, range{off, cache_ptr->_chunk_size});
          auto* device_dst   = raw.dst + (needed.offset - request_rng.offset);

          if (chunk != nullptr && chunk->state.try_pin_covering(
                                    off, cache_ptr->_chunk_size, needed.offset, needed.end())) {
            pinned.push_back(chunk);
            cached_copies.add(
              device_dst, chunk->data + (needed.offset - chunk->offset), needed.size);
            cached_hit_bytes += needed.size;
            ++hits;
            continue;
          }

          chunk_fill fill;
          if (cache_while_reading && chunk != nullptr &&
              chunk->state.take_loading_merging(
                needed_fill(off, cache_ptr->_chunk_size, needed.offset, needed.end()), fill)) {
            claimed.push_back(chunk);
            ++loads;
            if (merge_fill(prepared,
                           request_first,
                           needed,
                           chunk,
                           device_dst,
                           cache_ptr->_chunk_size,
                           cache_ptr->_cfg.max_merged_fill_bytes)) {
              continue;
            }
            prepared_io_slice io_slice{needed,
                                       host_buffer{std::vector<cached_chunk*>{chunk}},
                                       device_buffer{device_dst, _stream, device_id.value()}};
            io_slice.on_complete = completion;
            prepared.push_back(std::move(io_slice));
            continue;
          }

          device_buffer const miss_dst{device_dst, _stream, device_id.value()};
          if (!merge_device_miss(prepared, request_first, needed, miss_dst)) {
            prepared.emplace_back(needed, miss_dst);
          }
          ++misses;
        }
      }

      has_backend = !prepared.empty();
      has_cached  = !pinned.empty();
      if (has_cached) {
        retirement             = std::make_shared<cached_copy_retirement>();
        retirement->pins       = std::move(pinned);
        retirement->generation = _generation;
        retirement->lifetime   = lifetime;
        retirement->ctx_owner  = _ctx_keepalive;
        retirement->source_owner =
          io::detail::source_ref<std::size_t>(this, io::detail::retain_ref);
        retirement->device    = device_id.value();
        retirement->hit_bytes = cached_hit_bytes;

        // Move captures into locals inside defer_destroy_scope so outer task destruction
        // after invocable::operator() returns never drops the last slot/retirement/ctx (§4.4).
        exec::invocable<void()> completion_task{
          [cache_ptr, r = retirement, slot = lifetime, ctx = _ctx_keepalive]() mutable noexcept {
            io::detail::defer_destroy_scope const guard;
            auto local_r    = std::move(r);
            auto local_slot = std::move(slot);
            auto local_ctx  = std::move(ctx);
            cache_ptr->wait_for_retirement(*local_r);
            local_r.reset();
            local_slot.reset();
            local_ctx.reset();
          }};
        cache_ptr->_completion_waiters.schedule(std::move(completion_task));
      }
    } catch (...) {
      auto err = std::current_exception();
      for (auto* chunk : pinned) {
        chunk->state.release_read();
      }
      for (auto* chunk : claimed) {
        std::ignore = chunk->state.mark_load_failed();
      }
      _generation.reset();
      retirement.reset();
      lifetime.reset();
      cache.reset();
      _ctx_keepalive.reset();
      if (!w.external_failure_attribution) {
        io_attribution_commit{_attribution, _attribution_role}.commit_failure(err);
      }
      w.complete_error(std::move(err));
      return;
    }

    cache_ptr->_counters.n_reads.fetch_add(reads, std::memory_order_relaxed);
    cache_ptr->_counters.hits.fetch_add(hits, std::memory_order_relaxed);
    cache_ptr->_counters.h2d.fetch_add(loads, std::memory_order_relaxed);
    cache_ptr->_counters.misses.fetch_add(misses, std::memory_order_relaxed);

    _logical_bytes = logical_bytes;
    _waiter        = &w;

    auto const leg_count =
      static_cast<std::uint8_t>(has_backend) + static_cast<std::uint8_t>(has_cached);
    if (leg_count == 0) {
      _generation.reset();
      lifetime.reset();
      auto keep_ctx = std::move(_ctx_keepalive);
      if (_stop_requested.load(std::memory_order_acquire)) {
        w.complete_stopped();
      } else {
        w.complete_value(logical_bytes);
      }
      return;
    }

    // Hold a stack reference across launching both legs so leg 0 completing inline cannot
    // destroy `this` before leg 1 starts.
    io::detail::source_ref<std::size_t> launch_keep(this, io::detail::retain_ref);
    _remaining_legs.store(static_cast<std::uint8_t>(leg_count), std::memory_order_release);

    // Release our stack copy of the inflight slot before starting backend/retire paths
    // (fill completions, retirement, and the waiter task already retain their own copies)
    // so synchronous receiver completions cannot self-deadlock on shutdown_cache().
    lifetime.reset();

    bool backend_rejected_at_call = false;
    if (has_backend) {
      auto const resolved = resolve_priority(_priority, io_priority::high);
      for (auto& io_slice : prepared) {
        io_slice.priority = resolved;
      }
      auto backend_sender = _ctx_raw->host_device_readv_async_io(*_obj_owner, std::move(prepared));
      claimed.clear();
      backend_rejected_at_call  = io::detail::is_inline_error(backend_sender);
      _backend_rejected_at_call = backend_rejected_at_call;
      if (backend_rejected_at_call && has_cached) {
        // Backend rejected before any async work; retire scheduled waiter with 0 DMA.
        retirement->finish_no_dma(/*stopped=*/false);
        retirement.reset();
      }
      this->add_ref();
      _backend_op.emplace(io::detail::in_place_from([&]() noexcept {
        return stdexec::connect(std::move(backend_sender), backend_receiver{this});
      }));
      stdexec::start(*_backend_op);
    } else {
      claimed.clear();
    }

    if (has_cached && !backend_rejected_at_call) {
      if (_stop_requested.load(std::memory_order_acquire)) {
        retirement->finish_no_dma(/*stopped=*/true);
      } else {
        cache_ptr->retire_pins_after_stream(_stream, cached_copies, std::move(retirement));
      }
    }
  }

  void request_stop() noexcept override
  {
    _stop_requested.store(true, std::memory_order_release);
    _child_stop.request_stop();
  }

  void on_copy_leg_done(cudaError_t status,
                        std::exception_ptr host_err,
                        bool stopped,
                        std::uint64_t hit_bytes) noexcept
  {
    _copy_cuda_status = status;
    _copy_host_error  = std::move(host_err);
    _copy_stopped     = stopped;
    _copy_hit_bytes   = (status == cudaSuccess && !_copy_host_error && !stopped) ? hit_bytes : 0;
    if (_remaining_legs.fetch_sub(1, std::memory_order_acq_rel) == 1) { finalize(); }
  }

 private:
  enum class leg_outcome : std::uint8_t {
    ok               = 0,
    stopped          = 1,
    shutdown_stopped = 2,
    canceled         = 3,
    error            = 4,
  };

  struct backend_receiver {
    using receiver_concept                               = stdexec::receiver_t;
    static constexpr bool k_external_failure_attribution = true;

    cache_device_read_source* self;

    [[nodiscard]] child_stop_env get_env() const noexcept
    {
      return {self->_child_stop.get_token()};
    }

    void complete(leg_outcome outcome, std::exception_ptr err) noexcept
    {
      io::detail::defer_destroy_scope const defer_guard;
      auto* raw = self;
      io::detail::source_ref<std::size_t> owner(raw, io::detail::adopt_ref);
      raw->_backend_outcome = outcome;
      raw->_backend_error   = std::move(err);
      if (raw->_remaining_legs.fetch_sub(1, std::memory_order_acq_rel) == 1) { raw->finalize(); }
    }

    void set_value(std::size_t) && noexcept { complete(leg_outcome::ok, nullptr); }

    void set_error(std::exception_ptr err) && noexcept
    {
      complete(leg_outcome::error, std::move(err));
    }

    void set_error_classified(std::exception_ptr err, bool is_canceled) && noexcept
    {
      complete(is_canceled ? leg_outcome::canceled : leg_outcome::error, std::move(err));
    }

    void set_stopped() && noexcept { complete(leg_outcome::stopped, nullptr); }

    void set_stopped_classified(bool by_shutdown) && noexcept
    {
      complete(by_shutdown ? leg_outcome::shutdown_stopped : leg_outcome::stopped, nullptr);
    }
  };

  using backend_op_t =
    decltype(stdexec::connect(std::declval<bytes_sender>(), std::declval<backend_receiver>()));

  void fail_cache_closed(io::detail::waiter<std::size_t>& w) noexcept
  {
    auto keep_ctx = std::move(_ctx_keepalive);
    if (_stop_requested.load(std::memory_order_acquire)) {
      w.complete_stopped();
      return;
    }
    if (!w.external_failure_attribution) {
      io_attribution_commit{_attribution, _attribution_role}.commit_failure_category(
        /*canceled=*/true);
    }
    if (_ctx_raw != nullptr && _ctx_raw->supports_deferred_destroy()) {
      w.complete_stopped(/*by_shutdown=*/true);
      return;
    }
    auto err = io::detail::make_error_ptr_from([] {
      return std::system_error(std::make_error_code(std::errc::operation_canceled),
                               "fs_cache is shutting down");
    });
    w.complete_error(std::move(err), /*is_canceled=*/true);
  }

  void finalize() noexcept
  {
    io::detail::defer_destroy_scope const defer_guard;
    auto keep_ctx = std::move(_ctx_keepalive);
    _generation.reset();
    auto* waiter = _waiter;
    bool const should_attribute =
      !_backend_rejected_at_call && !waiter->external_failure_attribution;

    // Classify backend leg rank: 3 = fatal CUDA, 2 = error, 1 = canceled/stopped, 0 = ok.
    int const backend_rank = _backend_outcome == leg_outcome::error
                               ? exception_rank(_backend_error, /*is_canceled=*/false)
                               : (_backend_outcome == leg_outcome::canceled ||
                                      _backend_outcome == leg_outcome::shutdown_stopped ||
                                      _backend_outcome == leg_outcome::stopped
                                    ? 1
                                    : 0);

    // Classify copy leg rank: 3 = fatal CUDA, 2 = non-fatal CUDA or host exception, 1 = stopped, 0
    // = ok.
    int copy_rank = 0;
    if (_copy_cuda_status != cudaSuccess) {
      copy_rank = io::detail::fatal_io_status(_copy_cuda_status) ? 3 : 2;
    } else if (_copy_host_error) {
      copy_rank = exception_rank(_copy_host_error, /*is_canceled=*/false);
    } else if (_copy_stopped || _stop_requested.load(std::memory_order_acquire)) {
      copy_rank = 1;
    }

    int const max_rank = std::max(backend_rank, copy_rank);

    if (max_rank >= 2) {
      std::exception_ptr winning_err;
      if (copy_rank > backend_rank) {
        winning_err = _copy_cuda_status != cudaSuccess
                        ? make_cuda_status_exception(_copy_cuda_status)
                        : std::move(_copy_host_error);
      } else {
        winning_err = std::move(_backend_error);
      }
      if (should_attribute) {
        io_attribution_commit{_attribution, _attribution_role}.commit_failure_category(
          /*canceled=*/false);
      }
      waiter->complete_error(std::move(winning_err), /*is_canceled=*/false);
      return;
    }

    if (max_rank == 1) {
      if (_backend_outcome == leg_outcome::canceled) {
        if (should_attribute) {
          io_attribution_commit{_attribution, _attribution_role}.commit_failure_category(
            /*canceled=*/true);
        }
        waiter->complete_error(std::move(_backend_error), /*is_canceled=*/true);
      } else if (_backend_outcome == leg_outcome::shutdown_stopped) {
        if (should_attribute) {
          io_attribution_commit{_attribution, _attribution_role}.commit_failure_category(
            /*canceled=*/true);
        }
        waiter->complete_stopped(/*by_shutdown=*/true);
      } else {
        waiter->complete_stopped();
      }
      return;
    }

    if (_copy_hit_bytes != 0 && _attribution != nullptr) {
      _attribution->record_cache_hit(_copy_hit_bytes);
      if (_attribution_role != io_attribution_role::none) {
        global_attribution_ledger(_attribution_role).record_cache_hit(_copy_hit_bytes);
      }
    }
    waiter->complete_value(_logical_bytes);
  }

  ioctx* _ctx_raw{nullptr};
  std::weak_ptr<ioctx> _ctx_weak;
  std::shared_ptr<ioctx> _ctx_keepalive;
  read_cache_ref _cache_ref;
  std::shared_ptr<io_object const> _obj_owner;
  read_slices _slices;
  ::cuda::stream_ref _stream;
  cache_handle* _handle{nullptr};
  io_priority _priority{io_priority::automatic};
  bool _ctx_managed{false};
  std::shared_ptr<io_attribution_ledger> _attribution;
  io_attribution_role _attribution_role{io_attribution_role::none};
  std::shared_ptr<cache_generation> _generation;
  io::detail::waiter<std::size_t>* _waiter{nullptr};
  std::size_t _logical_bytes{0};

  std::atomic<bool> _stop_requested{false};
  stdexec::inplace_stop_source _child_stop;
  std::atomic<std::uint8_t> _remaining_legs{0};

  // Disjoint backend leg state (written only by backend_receiver before fetch_sub).
  leg_outcome _backend_outcome{leg_outcome::ok};
  std::exception_ptr _backend_error;
  bool _backend_rejected_at_call{false};

  // Disjoint copy leg state (written only by cached_copy_retirement before fetch_sub).
  cudaError_t _copy_cuda_status{cudaSuccess};
  std::exception_ptr _copy_host_error;
  bool _copy_stopped{false};
  std::uint64_t _copy_hit_bytes{0};

  std::optional<backend_op_t> _backend_op;
};

void fs_cache::cached_copy_retirement::finish(cudaError_t status) noexcept
{
  io::detail::defer_destroy_scope const guard;
  if (finished.exchange(true, std::memory_order_acq_rel)) { return; }
  auto keep_ctx    = std::move(ctx_owner);
  auto keep_source = std::move(source_owner);
  auto keep_slot   = std::move(lifetime);
  // A continuation may destroy its CUDA context as soon as the read finishes.
  reset_event();
  release_pins();
  generation.reset();
  auto const bytes = hit_bytes;
  // Drop our slot reference before invoking the receiver; wait_for_retirement
  // still holds its own slot reference until it exits.
  keep_slot.reset();
  if (keep_source) {
    static_cast<cache_device_read_source*>(keep_source.get())
      ->on_copy_leg_done(status, nullptr, /*stopped=*/false, bytes);
  }
}

void fs_cache::cached_copy_retirement::finish_exception(std::exception_ptr err) noexcept
{
  io::detail::defer_destroy_scope const guard;
  if (finished.exchange(true, std::memory_order_acq_rel)) { return; }
  auto keep_ctx    = std::move(ctx_owner);
  auto keep_source = std::move(source_owner);
  auto keep_slot   = std::move(lifetime);
  reset_event();
  release_pins();
  generation.reset();
  keep_slot.reset();
  if (keep_source) {
    static_cast<cache_device_read_source*>(keep_source.get())
      ->on_copy_leg_done(cudaSuccess, std::move(err), /*stopped=*/false, 0);
  }
}

void fs_cache::cached_copy_retirement::finish_no_dma(bool stopped) noexcept
{
  io::detail::defer_destroy_scope const guard;
  if (finished.exchange(true, std::memory_order_acq_rel)) { return; }
  auto keep_ctx    = std::move(ctx_owner);
  auto keep_source = std::move(source_owner);
  auto keep_slot   = std::move(lifetime);
  reset_event();
  release_pins();
  generation.reset();
  keep_slot.reset();
  if (keep_source) {
    static_cast<cache_device_read_source*>(keep_source.get())
      ->on_copy_leg_done(cudaSuccess, nullptr, stopped, 0);
  }
}

bytes_sender fs_cache::host_read_async(const io_object& obj,
                                       size_t offset,
                                       size_t size,
                                       uint8_t* dst,
                                       cache_handle* handle,
                                       io_priority priority) noexcept
{
  if (size == 0) { return host_read_ranges_async(obj, {}, handle, priority); }
  // A lazy read can start after a write extends this object. Clamp in start().
  slice request{offset, size, dst};
  return host_read_ranges_async(obj,
                                std::span<slice const>{&request, 1},
                                handle,
                                resolve_priority(priority, io_priority::high));
}

std::size_t fs_cache::host_read(const io_object& obj,
                                size_t offset,
                                size_t size,
                                uint8_t* dst,
                                cache_handle* handle,
                                io_priority priority)
{
  return io::sync_wait(host_read_async(obj, offset, size, dst, handle, priority));
}

bytes_sender fs_cache::host_read_ranges_async(const io_object& obj,
                                              std::span<const slice> requests,
                                              cache_handle* handle,
                                              io_priority priority) noexcept
{
  if (auto error = _io_ctx->read_admission_error(obj)) {
    return io::detail::make_error_sender<std::size_t>(std::move(error));
  }
  if (requests.empty()) { return io::detail::make_value_sender<std::size_t>(0); }

  try {
    auto obj_owner      = obj.shared_from_this();
    auto ctx_weak       = _io_ctx->weak_from_this();
    auto ctx_shared     = ctx_weak.lock();
    bool const managed  = (ctx_shared != nullptr);
    bool const deferred = _io_ctx->supports_deferred_destroy();
    if (deferred && !ctx_shared) {
      return io::detail::make_error_sender<std::size_t>(io::detail::make_error_ptr_from([] {
        return std::logic_error("fs_cache: deferred-destroy ioctx must be managed by shared_ptr");
      }));
    }
    auto src = io::detail::make_source_ref<cache_host_read_source>(
      _io_ctx,
      managed,
      std::move(ctx_weak),
      deferred ? std::move(ctx_shared) : std::shared_ptr<ioctx>{},
      read_cache_ref{*this},
      std::move(obj_owner),
      read_slices{requests},
      handle,
      priority);
    return io::detail::make_source_sender<std::size_t>(std::move(src));
  } catch (...) {
    auto error = std::current_exception();
    io_attribution_commit{_io_ctx->attribution_ledger(), _io_ctx->attribution_role()}
      .commit_failure(error);
    return io::detail::make_error_sender<std::size_t>(std::move(error));
  }
}

bytes_sender fs_cache::device_read_async(const io_object& obj,
                                         size_t offset,
                                         size_t size,
                                         uint8_t* dst,
                                         ::cuda::stream_ref stream,
                                         cache_handle* handle,
                                         io_priority priority) noexcept
{
  if (size == 0) { return device_read_ranges_async(obj, {}, stream, handle, priority); }
  // A lazy read can start after a write extends this object. Clamp in start().
  slice request{offset, size, dst};
  return device_read_ranges_async(
    obj, std::span<slice const>{&request, 1}, stream, handle, priority);
}

bytes_sender fs_cache::device_read_ranges_async(const io_object& obj,
                                                std::span<const io::slice> requests,
                                                ::cuda::stream_ref stream,
                                                cache_handle* handle,
                                                io_priority priority) noexcept
{
  if (auto error = _io_ctx->read_admission_error(obj)) {
    return io::detail::make_error_sender<std::size_t>(std::move(error));
  }
  if (requests.empty()) { return io::detail::make_value_sender<std::size_t>(0); }
  // A warm cache must not turn a host-only context into a device reader.
  // Let the backend validate the whole request before any CUDA call or copy.
  if (!_io_ctx->supports_device_read()) {
    return _io_ctx->device_readv_async_io(obj, requests, stream, priority);
  }

  try {
    auto obj_owner      = obj.shared_from_this();
    auto ctx_weak       = _io_ctx->weak_from_this();
    auto ctx_shared     = ctx_weak.lock();
    bool const managed  = (ctx_shared != nullptr);
    bool const deferred = _io_ctx->supports_deferred_destroy();
    if (deferred && !ctx_shared) {
      return io::detail::make_error_sender<std::size_t>(io::detail::make_error_ptr_from([] {
        return std::logic_error("fs_cache: deferred-destroy ioctx must be managed by shared_ptr");
      }));
    }
    auto src = io::detail::make_source_ref<cache_device_read_source>(
      _io_ctx,
      managed,
      std::move(ctx_weak),
      deferred ? std::move(ctx_shared) : std::shared_ptr<ioctx>{},
      read_cache_ref{*this},
      std::move(obj_owner),
      read_slices{requests},
      stream,
      handle,
      priority);
    return io::detail::make_source_sender<std::size_t>(std::move(src));
  } catch (...) {
    auto error = std::current_exception();
    io_attribution_commit{_io_ctx->attribution_ledger(), _io_ctx->attribution_role()}
      .commit_failure(error);
    return io::detail::make_error_sender<std::size_t>(std::move(error));
  }
}

void fs_cache::poll_event_retirements() noexcept
{
  // One at a time, settled outside the lock: settling resolves the read's
  // sender, whose continuations may issue more reads.
  for (;;) {
    std::shared_ptr<cached_copy_retirement> ready;
    cudaError_t final_status = cudaSuccess;
    {
      std::lock_guard lock(_event_retirements_mutex);
      for (auto& entry : _event_retirements) {
        auto const override_rc =
          static_cast<cudaError_t>(_event_query_override.load(std::memory_order_acquire));
        auto const status =
          override_rc != cudaSuccess
            ? override_rc
            : exec::detail::device_lanes::query_on_device(entry->device, [&]() noexcept {
                auto const rc = cudaEventQuery(entry->copies_done);
                if (rc != cudaSuccess && rc != cudaErrorNotReady) {
                  std::ignore = cudaGetLastError();
                }
                return rc;
              });
        if (status == cudaErrorNotReady) continue;
        if (status != cudaSuccess && !cucascade::terminal_cuda_status(status)) {
          // Non-terminal cudaEventQuery error does not prove the H2D copy
          // finished or stopped. Keep BOTH host pins and the caller's device
          // destination owned until cudaEventQuery observes cudaSuccess or a
          // terminal CUDA status. Retain fatal non-terminal statuses (such as
          // cudaErrorECCUncorrectable) so a subsequent cudaSuccess that proves
          // DMA quiescence still delivers the fatal error once (CE-3).
          if (io::detail::fatal_io_status(status)) {
            entry->copy_status = merge_cuda_status(entry->copy_status, status);
          }
          continue;
        }
        final_status = merge_cuda_status(entry->copy_status, status);
        ready        = std::move(entry);
        entry        = std::move(_event_retirements.back());
        _event_retirements.pop_back();
        break;
      }
    }
    if (ready == nullptr) return;
    ready->finish(final_status);
  }
}

void fs_cache::wait_for_retirement(cached_copy_retirement& retirement) noexcept
{
  io::detail::defer_destroy_scope const guard;
  // A held lane must not occupy all waiters while a default-stream event is ready
  // (or vice versa). CUDA delivers registered callbacks even on device errors.
  auto delay = std::chrono::microseconds{4};
  while (!retirement.finished.load(std::memory_order_acquire)) {
    poll_event_retirements();
    std::ignore = exec::detail::device_lanes::drain(_completion_poll);
    if (retirement.finished.load(std::memory_order_acquire)) { return; }
    exec::detail::completion_backoff(delay);
  }
}

void fs_cache::retire_pins_after_stream(::cuda::stream_ref stream,
                                        cucascade::cuda::device_copy_batch const& copies,
                                        std::shared_ptr<cached_copy_retirement> retirement) noexcept
{
  // The legacy handle names a different stream in each CUDA context, even
  // on one device. PTDS also differs by thread. Neither handle identifies a
  // FIFO across submitters. Record the exact boundary in the submitting context.
  if (stream.get() == cudaStreamPerThread || stream.get() == cudaStreamLegacy) {
    cudaEvent_t raw_ev = nullptr;
    auto const ev_rc   = cudaEventCreateWithFlags(&raw_ev, cudaEventDisableTiming);
    if (ev_rc != cudaSuccess) {
      std::ignore = cudaGetLastError();
      if (io::detail::fatal_io_status(ev_rc)) {
        // Fatal CUDA error before any copy was enqueued: stop immediately and deliver the code.
        retirement->finish(ev_rc);
        return;
      }
    } else {
      retirement->copies_done = raw_ev;
      try {
        std::lock_guard lock(_event_retirements_mutex);
        _event_retirements.reserve(_event_retirements.size() + _event_retirements_reserved + 1);
        ++_event_retirements_reserved;
      } catch (...) {
        retirement->reset_event();
      }
    }

    cudaError_t status = cudaSuccess;
    std::exception_ptr host_err;
    bool enqueued_any = false;
    try {
      enqueued_any = true;
      status       = copies.enqueue(stream);
    } catch (...) {
      enqueued_any = false;
      host_err     = std::current_exception();
    }
    if (retirement->copies_done != nullptr) {
      if (!host_err && status == cudaSuccess) {
        status = cudaEventRecord(retirement->copies_done, stream.get());
      }
      std::lock_guard lock(_event_retirements_mutex);
      --_event_retirements_reserved;
      if (!host_err && status == cudaSuccess) {
        _event_retirements.push_back(retirement);  // within the reserved capacity
        return;
      }
    }
    if (host_err) {
      retirement->finish_exception(std::move(host_err));
      return;
    }
    // Copies may have queued before enqueue or event recording failed.
    auto const sync = enqueued_any
                        ? cached_copy_retirement::drain_stream_until_stopped(stream.get(), status)
                        : status;
    retirement->finish(cached_copy_retirement::copy_result(status, sync));
    return;
  }

  exec::retire_lane* lane = nullptr;
  try {
    lane = &exec::detail::device_lanes::get(_completion_poll, stream.get(), retirement->device);
  } catch (...) {
    // Registration is bounded. If it cannot accept another stream, preserve
    // correctness with one blocking synchronization rather than losing pins.
  }

  if (lane == nullptr) {
    cudaError_t enqueue_status = cudaSuccess;
    std::exception_ptr host_err;
    try {
      enqueue_status = copies.enqueue(stream);
    } catch (...) {
      host_err = std::current_exception();
    }
    if (host_err) {
      retirement->finish_exception(std::move(host_err));
      return;
    }
    auto const sync_status =
      cached_copy_retirement::drain_stream_until_stopped(stream.get(), enqueue_status);
    retirement->finish(cached_copy_retirement::copy_result(enqueue_status, sync_status));
    return;
  }

  try {
    cudaError_t commit_status = cudaSuccess;
    std::exception_ptr host_err;
    {
      // The submission lock keeps ticket order identical to stream enqueue order.
      auto submission = lane->begin();
      // Reserve the callback node before any copy. A failed allocation
      // therefore needs no CUDA recovery, and cannot strand a partial copy.
      submission.on_retire([retirement](cudaError_t stream_status) noexcept {
        retirement->finish(
          cached_copy_retirement::copy_result(retirement->copy_status, stream_status));
      });
      try {
        retirement->copy_status = copies.enqueue(stream);
      } catch (...) {
        host_err = std::current_exception();
      }
      if (!host_err) {
        commit_status = submission.commit();
        if (commit_status != cudaSuccess) {
          exec::detail::device_lanes::publish_failure(*lane, commit_status);
        }
      }
    }
    if (host_err) {
      retirement->finish_exception(std::move(host_err));
      return;
    }
    // Logged once the submission lock is released: a host sink may take its own lock, which
    // another thread may hold while submitting on this lane.
    if (commit_status != cudaSuccess) {
      CUCASCADE_LOG_ERROR("fs_cache: failed to publish cached-copy completion: {}",
                          cudaGetErrorString(commit_status));
    }
  } catch (...) {
    retirement->finish_exception(std::current_exception());
  }
}

fs_cache::counters_snapshot fs_cache::sample_counters() const noexcept
{
  // Each counter is monotonic, but these relaxed loads are not one atomic
  // snapshot across counters. Counter writers never take the reporting mutex.
  return {
    _counters.n_reads.load(std::memory_order_relaxed),
    _counters.hits.load(std::memory_order_relaxed),
    _counters.h2d.load(std::memory_order_relaxed),
    _counters.misses.load(std::memory_order_relaxed),
    _counters.evictions.load(std::memory_order_relaxed),
    _counters.staging_reclaim_nudges.load(std::memory_order_relaxed),
    _counters.evictions_avoided_by_staging_reclaim.load(std::memory_order_relaxed),
    _counters.evictions_with_staging_held.load(std::memory_order_relaxed),
    _counters.peak_staging_bytes_at_eviction.load(std::memory_order_relaxed),
  };
}

std::string fs_cache::format_summary(counters_snapshot const& sample,
                                     counters_snapshot const& baseline)
{
  // Global totals plus the deltas since the baseline (the last closed
  // reporting interval), reported separately.
  auto out = std::format(
    "fs_cache: "
    "global[reads={} hits={} h2d={} miss={} evictions={}] "
    "last_cycle[reads={} hits={} h2d={} miss={} evictions={}]",
    sample.n_reads,
    sample.hits,
    sample.h2d,
    sample.misses,
    sample.evictions,
    sample.n_reads - baseline.n_reads,
    sample.hits - baseline.hits,
    sample.h2d - baseline.h2d,
    sample.misses - baseline.misses,
    sample.evictions - baseline.evictions);
  if (sample.staging_reclaim_nudges > 0 || sample.evictions_avoided_by_staging_reclaim > 0 ||
      sample.evictions_with_staging_held > 0 || sample.peak_staging_bytes_at_eviction > 0) {
    out += std::format(
      " staging_pressure[nudges={} avoided={} evict_with_staging={} peak_staging_bytes={}]",
      sample.staging_reclaim_nudges,
      sample.evictions_avoided_by_staging_reclaim,
      sample.evictions_with_staging_held,
      sample.peak_staging_bytes_at_eviction);
  }
  return out;
}

std::string fs_cache::summary() const
{
  counters_snapshot sample, baseline;
  {
    std::lock_guard lock(_summary_mutex);
    sample   = sample_counters();
    baseline = _last_reported;
  }
  return format_summary(sample, baseline);
}

std::string fs_cache::prepare_for_query()
{
  counters_snapshot sample, baseline;
  {
    std::lock_guard lock(_summary_mutex);
    sample         = sample_counters();
    baseline       = _last_reported;
    _last_reported = sample;
    _ticker.fetch_add(1, std::memory_order_relaxed);
  }
  // Logging can overlap another refresh. Every log site must use this captured
  // report, never resample counters or advance the baseline after logging.
  auto report = format_summary(sample, baseline);
  CUCASCADE_LOG_TRACE("fs_cache: summary of cache performance {}", report);
  return report;
}

// ===========================================================================

std::size_t fs_cache::claimed_bytes() const noexcept
{
  return _pool ? _pool->total_allocated_bytes() : 0;
}

std::size_t fs_cache::releasable_bytes(std::optional<int> numa_node) const noexcept
{
  return _pool ? (numa_node ? _pool->releasable_bytes(*numa_node) : _pool->releasable_bytes()) : 0;
}

void fs_cache::evict(std::size_t bytes_to_free)
{
  // Nothing to free, nothing holding memory, or a cache on its way down -- in
  // the last case the evictor is already reclaiming everything it can, and a
  // demand queued during shutdown would never be looked at.
  if (bytes_to_free == 0 || !_armed || _shutting_down.load(std::memory_order_relaxed)) { return; }
  _eviction_queue.enqueue(cache_request{eviction_request{bytes_to_free, nullptr}});
}

std::size_t fs_cache::reclaim(reclaim_mode mode,
                              std::size_t target_bytes,
                              std::optional<int> numa_node)
{
  if (target_bytes == 0 || !_armed || _shutting_down.load(std::memory_order_acquire)) { return 0; }
  // Whole chunks are the only granularity there is: a target of part of a
  // chunk still costs the whole thing.
  auto const chunk_bytes = std::max<std::size_t>(_chunk_size, 1);
  std::size_t const budget =
    target_bytes / chunk_bytes + static_cast<std::size_t>(target_bytes % chunk_bytes != 0);

  // Snapshot every live generation, current and retired, under the map's
  // shared lock only; the sweep below runs without it.  Holding the owners
  // keeps each generation (and its chunks) alive until the sweep is done.
  std::vector<std::shared_ptr<cache_generation>> generations;
  {
    std::shared_lock lk(_map_mtx);
    for (auto const& [_, family] : _generations_by_path) {
      for (auto const& weak : family) {
        if (auto generation = weak.lock()) { generations.push_back(std::move(generation)); }
      }
    }
  }
  // Retired generations first: no later open can hit their chunks.
  std::ranges::stable_partition(generations, [](auto const& generation) {
    return generation->retired.load(std::memory_order_acquire);
  });

  // idle: mark_evicting(true) spares every chunk a live request still names.
  // forced: mark_evicting(false) also takes those.  Both refuse a chunk that
  // is pinned by a reader or loading, so no in-flight read loses its buffer.
  bool const only_unsubscribed = mode == reclaim_mode::idle;
  std::size_t reclaimed        = 0;
  for (auto const& generation : generations) {
    if (reclaimed >= budget) { break; }
    std::unique_lock elk(generation->mtx);
    reclaimed += reclaim_chunk_buffers(*generation,
                                       *_pool,
                                       only_unsubscribed,
                                       budget - reclaimed,
                                       numa_node,
                                       &_before_reclaim_claim)
                   .reclaimed;
  }
  if (reclaimed > 0) { _counters.evictions.fetch_add(reclaimed, std::memory_order_relaxed); }
  return reclaimed * chunk_bytes;
}

void fs_cache::evict_sync(std::size_t bytes_to_free)
{
  if (bytes_to_free == 0 || !_armed || _shutting_down.load(std::memory_order_acquire)) { return; }
  auto processed = std::make_shared<std::latch>(1);
  if (!_eviction_queue.enqueue(cache_request{eviction_request{bytes_to_free, processed}})) {
    return;
  }
  processed->wait();
}

void fs_cache::drain_and_abandon(request_queue_type& queue) noexcept
{
  cache_request entry;
  while (queue.try_dequeue(entry)) {
    if (auto* req = std::get_if<prefetch_request>(&entry); req != nullptr && *req) {
      req->producer->mark_abandoned();
    } else if (auto* eviction = std::get_if<eviction_request>(&entry);
               eviction != nullptr && eviction->processed != nullptr) {
      eviction->processed->count_down();
    }
    entry = {};
  }
}

prepare_result fs_cache::prepare(cache_handle& handle, bool wait_for_eviction)
{
  if (!handle) { return prepare_result::unavailable; }
  return prepare_request(handle._req, wait_for_eviction);
}

bool fs_cache::prefetch(cache_handle& handle,
                        exec::invocable<void(prefetch_result) noexcept> on_done)
{
  io::detail::defer_destroy_scope const defer_guard;
  auto local_on_done = std::move(on_done);
  auto ctx_keep      = (_io_ctx != nullptr && _io_ctx->supports_deferred_destroy())
                         ? _io_ctx->weak_from_this().lock()
                         : std::shared_ptr<ioctx>{};

  auto& req   = handle._req;
  auto settle = [&local_on_done](prefetch_result result) noexcept {
    io::detail::completion_callback_scope const cb_guard;
    local_on_done(result);
    return false;
  };

  if (!req || req.has_fallen_behind() || !req.chunks) { return settle({}); }
  if (req.obj && _io_ctx->read_admission_error(*req.obj)) { return settle({}); }
  if (!_io_ctx->supports_vector_host_read()) { return settle({}); }
  if (!req.producer->mark_loading()) { return settle({}); }

  std::vector<prepared_io_slice> prepared;
  std::vector<cached_chunk*> claimed_chunks;
  // A request without one requested extent per chunk (only a hand-built one can
  // lack them) has unknown coverage: report it as not covered.
  auto const& required = req.required_fills;
  bool covered         = required != nullptr && required->size() == req.chunks->size();
  auto fail_setup      = [&]() noexcept {
    for (auto* chunk : claimed_chunks) {
      std::ignore = chunk->state.mark_load_failed();
    }
    std::ignore = req.producer->mark_load_failed();
    {
      io::detail::completion_callback_scope const cb_guard;
      local_on_done({});
    }
    return false;
  };

  try {
    if (_before_prefetch_claim) { _before_prefetch_claim(); }
    prepared.reserve(req.chunks->size());
    claimed_chunks.reserve(req.chunks->size());
    for (std::size_t i = 0; i < req.chunks->size(); ++i) {
      auto* c = (*req.chunks)[i];
      auto const [needed_lo, needed_hi] =
        covered ? fill_span((*required)[i], c->offset, _chunk_size) : std::pair<size_t, size_t>{};
      // Claim the chunk and preserve the promised fill as this prefetch's logical
      // range. The reactor owns any further physical chunking and alignment.
      chunk_fill fill;
      if (c->state.take_loading(fill)) {
        auto const [seg_lo, seg_hi] = fill_span(fill, c->offset, _chunk_size);
        covered = covered && covers(fill, c->offset, _chunk_size, needed_lo, needed_hi);
        claimed_chunks.push_back(c);
        range const seg{seg_lo, seg_hi - seg_lo};
        if (!merge_fill(prepared, 0, seg, c, nullptr, _chunk_size, _cfg.max_merged_fill_bytes)) {
          prepared.emplace_back(seg, host_buffer{std::vector<cached_chunk*>{c}});
        }
      } else if (covered) {
        // Read state and extent together. A loading chunk belongs to another
        // IO, whose completion this prefetch does not observe. Never promote
        // that incomplete coverage when our own submitted subset finishes.
        covered = resident_covers(*c, (*required)[i], _chunk_size);
      }
    }
  } catch (...) {
    return fail_setup();
  }
  if (prepared.empty()) {
    // Nothing was claimable: the ranges are already cached or host-backed, or
    // demand reached them before the prefetch could attach buffers.
    std::ignore = req.producer->mark_ready();
    return settle({true, covered});
  }

  if (req.is_cancelled()) { return fail_setup(); }

  struct prefetch_op {
    std::shared_ptr<ioctx> ctx_keepalive;
    std::shared_ptr<exec::completion_controller::slot> lifetime;
    std::shared_ptr<exec::invocable<void(prefetch_result) noexcept>> done_owner;
    prefetch_request req;
    std::shared_ptr<cache_generation> generation;
    bool covered{false};
    std::size_t chunk_size{0};

    struct receiver {
      using receiver_concept = stdexec::receiver_t;

      prefetch_op* op_state{nullptr};

      [[nodiscard]] stdexec::env<> get_env() const noexcept { return {}; }

      void finish(bool ok, std::exception_ptr err) noexcept
      {
        io::detail::defer_destroy_scope const guard;
        // Move owners to stack locals in reverse-destruction order (A-24):
        // ctx_keep -> slot_keep -> done -> req/gen.
        auto ctx_keep  = std::move(op_state->ctx_keepalive);
        auto slot_keep = std::move(op_state->lifetime);
        auto done      = std::move(op_state->done_owner);
        auto req_local = std::move(op_state->req);
        auto gen_local = std::move(op_state->generation);
        bool const cov = op_state->covered;
        auto const csz = op_state->chunk_size;

        bool const resident = ok && cov && gen_local && req_local.chunks &&
                              req_local.required_fills &&
                              extents_resident(*req_local.chunks, *req_local.required_fills, csz);
        gen_local.reset();
        if (!ok && req_local.failure) {
          std::lock_guard lk(req_local.failure->mtx);
          req_local.failure->failure = err ? std::move(err) : io::detail::fallback_bad_alloc_ptr();
        }
        std::ignore =
          ok ? req_local.producer->mark_ready() : req_local.producer->mark_load_failed();
        // Self-destroy op_state (and its embedded sender op) before invoking on_done.
        delete op_state;
        {
          io::detail::completion_callback_scope const cb_guard;
          (*done)({ok, resident});
        }
        // Locals drop in reverse order under guard: done -> slot_keep -> ctx_keep.
      }

      void set_value(std::size_t) && noexcept { finish(true, nullptr); }

      void set_error(std::exception_ptr err) && noexcept { finish(false, std::move(err)); }

      void set_stopped() && noexcept
      {
        auto err = io::detail::make_error_ptr_from([] {
          return std::system_error(std::make_error_code(std::errc::operation_canceled),
                                   "fs_cache prefetch stopped");
        });
        finish(false, std::move(err));
      }
    };

    using op_t = decltype(stdexec::connect(std::declval<bytes_sender>(), std::declval<receiver>()));
    std::optional<op_t> op;
  };

  // Keep a local stack slot across start() so drain_inflight_io() cannot complete
  // while start() is still unwinding on the caller thread.
  std::shared_ptr<exec::completion_controller::slot> lifetime;
  std::unique_ptr<prefetch_op> op_holder;
  try {
    auto admission = acquire_inflight_io();
    if (!admission) { throw std::runtime_error("fs_cache is shutting down"); }
    lifetime        = std::make_shared<exec::completion_controller::slot>(std::move(admission));
    auto completion = std::make_shared<prepared_io_completion>(
      [lifetime](std::span<cached_chunk* const> completed, bool host_ok) noexcept {
        std::ignore = lifetime;
        publish_chunk_fill(completed, host_ok);
      });
    auto op_ptr           = std::make_unique<prefetch_op>();
    op_ptr->ctx_keepalive = ctx_keep;
    op_ptr->lifetime      = lifetime;
    op_ptr->req           = req;
    op_ptr->generation    = handle._generation;
    op_ptr->covered       = covered;
    op_ptr->chunk_size    = _chunk_size;
    // Allocated last before moving local_on_done: if make_shared throws bad_alloc,
    // local_on_done has not been moved from and fail_setup() invokes it cleanly (A-24).
    op_ptr->done_owner =
      std::make_shared<exec::invocable<void(prefetch_result) noexcept>>(std::move(local_on_done));
    for (auto& slice : prepared) {
      slice.on_complete = completion;
      slice.priority    = io_priority::low;
      slice.is_prefetch = true;
    }
    op_holder = std::move(op_ptr);
  } catch (...) {
    return fail_setup();
  }

  // No throwing operations beyond this point: hand off prepared and start.
  auto* raw_op   = op_holder.release();
  auto io_sender = _io_ctx->host_device_readv_async_io(*raw_op->req.obj, std::move(prepared));
  raw_op->op.emplace(io::detail::in_place_from([&]() noexcept {
    return stdexec::connect(std::move(io_sender), prefetch_op::receiver{raw_op});
  }));
  stdexec::start(*raw_op->op);
  return true;
}

void fs_cache::evict_loop(const std::stop_token& st, std::weak_ptr<ioctx> const& staging_ctx)
{
  // One queued prefetch request plus whether its per-chunk subscriber
  // references have been handed back yet.
  struct tracked_request {
    prefetch_request req;
    bool released{false};
  };

  std::vector<tracked_request> eviction_batch;
  // Reclaimed buffers grouped by their origin NUMA node so each group can be
  // returned to the arena it came from.
  std::unordered_map<int, std::vector<std::byte*>> reclaim_by_numa;
  // Reclaim candidates by eviction priority, refilled every round.
  std::array<std::vector<cached_chunk*>, cached_chunk::eviction_priority_levels> by_priority;
  std::chrono::steady_clock::time_point last_bg_staging_nudge{};
  while (!_shutting_down && !st.stop_requested()) {
    cache_request entry;
    // A stop sentinel from a new producer (e.g. the reaper) can allocate
    // and fail, leaving join() blocked on an empty queue during teardown.
    if (!_eviction_queue.wait_dequeue_timed(entry, std::chrono::milliseconds{10})) { continue; }

    // Bytes explicitly demanded this round, summed across every eviction
    // request absorbed below.  Summed rather than maxed: two callers each short
    // by their own amount are short by the total, and serving only the larger
    // leaves the other one still waiting.
    std::size_t requested_bytes = 0;
    bool eviction_requested     = false;
    std::vector<std::shared_ptr<std::latch>> processed;
    auto acknowledge_evictions = [&processed] {
      for (auto const& completion : processed) {
        completion->count_down();
      }
      processed.clear();
    };
    auto absorb = [&](cache_request&& e) {
      std::visit(
        [&](auto&& r) {
          using T = std::decay_t<decltype(r)>;
          if constexpr (std::is_same_v<T, prefetch_request>) {
            if (r) { eviction_batch.push_back({std::move(r), false}); }
          } else {
            // An explicit demand has to survive into the eviction decision
            // below rather than be skipped past, or the back-pressure signal
            // does nothing and the pool never recovers.
            eviction_requested = true;
            // Saturating: a demand for everything (SIZE_MAX) joined by another one in the same
            // round must not wrap around to a small demand.
            requested_bytes =
              r.bytes_to_free > std::numeric_limits<std::size_t>::max() - requested_bytes
                ? std::numeric_limits<std::size_t>::max()
                : requested_bytes + r.bytes_to_free;
            if (r.processed != nullptr) { processed.push_back(std::move(r.processed)); }
          }
        },
        std::move(e));
    };

    // Accumulate newly-queued requests into the persistent batch.  The batch is
    // NOT cleared each round: a request is retired only once every chunk it
    // named has been reclaimed or taken over, so chunks that are busy this
    // round stay candidates for a later one instead of being lost.
    absorb(std::move(entry));
    while (_eviction_queue.try_dequeue(entry)) {
      absorb(std::move(entry));
    }
    _eviction_batch_size.store(eviction_batch.size(), std::memory_order_relaxed);

    if (_shutting_down || st.stop_requested()) {
      acknowledge_evictions();
      break;
    }

    std::ignore = _completion_poll.drain_all();

    std::shared_lock generation_lk(*_retire_mtx);
    auto const discard_expired = [&] {
      std::erase_if(eviction_batch,
                    [](tracked_request const& er) { return er.req.generation.expired(); });
    };
    discard_expired();

    // Hand back the subscriber reference of every request whose consumer is
    // gone — exactly once, which is what makes the count an accurate reference
    // count rather than a heuristic.  Pairing the decrement with the request's
    // retirement (and not with reads) is what lets a chunk be shared: a chunk
    // stops being protected only when its LAST subscriber goes away.
    for (auto& er : eviction_batch) {
      if (er.released || !er.req || !er.req.chunks || !er.req.is_cancelled()) { continue; }
      for (cached_chunk* c : *er.req.chunks) {
        c->state.drop_subscriber();
      }
      er.released = true;
    }

    // Retire a request once it has released its references and every chunk it
    // named is either reclaimed or now owned by somebody else.  Counting our
    // own evictions instead would strand every request that shares a chunk:
    // whoever loses the race to reclaim it could never reach its own count.
    std::erase_if(eviction_batch, [](tracked_request const& er) {
      if (!er.req || !er.req.chunks) { return true; }
      if (!er.released) { return false; }
      return std::ranges::all_of(*er.req.chunks, [](cached_chunk const* c) {
        auto const snap = c->state.load();
        return snap.state() == chunk_state::empty || snap.subscribers() != 0;
      });
    });

    // Decide after retiring subscribers. A producer can allocate its next chunk
    // after enqueue. No later pressure sample may start a sweep that skipped the hint.
    bool pressure = _pool->should_start_evicting();
    if (!_cfg.dispose_on_idle && !eviction_requested && !pressure) { continue; }

    // Ask the backend outside the generation lock. Sample the deficit before the hint:
    // a worker may return every block before reclaim_idle_staging() itself returns.
    std::size_t staging_held     = 0;
    bool staging_covered_deficit = false;
    if ((eviction_requested || !_cfg.dispose_on_idle) && !staging_ctx.expired()) {
      generation_lk.unlock();
      {
        io::detail::defer_destroy_scope const defer_guard;
        auto ctx          = staging_ctx.lock();
        auto const before = ctx ? ctx->host_staging_bytes() : 0U;
        if (before > 0) {
          auto const usage  = _pool->max_system_wide_usage();
          auto const budget = _pool->max_allowed_budget_for_prefetching();
          auto const now    = std::chrono::steady_clock::now();
          bool const can_avoid_eviction =
            !eviction_requested && usage > budget && usage - budget <= before;
          bool const excess_background_staging =
            !eviction_requested && before >= (budget / 100U) &&
            (last_bg_staging_nudge == std::chrono::steady_clock::time_point{} ||
             now - last_bg_staging_nudge >= std::chrono::milliseconds{500});
          if (eviction_requested || can_avoid_eviction || excess_background_staging) {
            if (!eviction_requested && !can_avoid_eviction) { last_bg_staging_nudge = now; }
            if (ctx->reclaim_idle_staging()) {
              _counters.staging_reclaim_nudges.fetch_add(1, std::memory_order_relaxed);
              // Explicit demand must be serviced even when background pressure subsides.
              if (can_avoid_eviction) {
                auto const deadline =
                  std::chrono::steady_clock::now() + std::chrono::milliseconds{5};
                while (!_shutting_down.load(std::memory_order_acquire) && !st.stop_requested() &&
                       _pool->should_start_evicting() &&
                       std::chrono::steady_clock::now() < deadline) {
                  std::this_thread::sleep_for(std::chrono::microseconds{200});
                }
              }
              staging_held = ctx->host_staging_bytes();
              if (usage > budget && before > staging_held &&
                  before - staging_held >= usage - budget) {
                staging_covered_deficit = true;
              }
            }
          } else {
            staging_held = before;
          }
        }
      }
      if (_shutting_down || st.stop_requested()) {
        acknowledge_evictions();
        break;
      }
      generation_lk.lock();
      // A generation may have retired during the hint or grace period. No raw
      // chunk pointer collected before the unlock can be used for this sweep.
      discard_expired();
      pressure = _pool->should_start_evicting();
      if (!eviction_requested && !pressure) {
        if (staging_covered_deficit) {
          _counters.evictions_avoided_by_staging_reclaim.fetch_add(1, std::memory_order_relaxed);
        }
        continue;
      }
    }

    // Under pressure the target is a fraction of what the pool holds; an
    // explicit demand raises it to at least what was asked for.  A floor rather
    // than a replacement, so a demand that arrives while the pool is ALSO over
    // its own threshold does not talk the evictor down to the smaller of the
    // two -- both reasons to free memory are still true.
    size_t need = 0;
    if (_cfg.dispose_on_idle) {
      need = std::numeric_limits<size_t>::max();
    } else {
      if (pressure) {
        need = std::max<size_t>(
          1,
          static_cast<size_t>(static_cast<double>(_pool->total_allocated_chunks()) *
                              _cfg.eviction_batch_fraction));
      }
      // Rounded up: freeing whole chunks is the only granularity there is, so a
      // demand for part of one still costs the whole thing.  Without adding first,
      // which would wrap a demand for everything (SIZE_MAX) around to none.
      auto const chunk_bytes = std::max<size_t>(_pool->chunk_size(), 1);
      auto const demanded =
        requested_bytes / chunk_bytes + static_cast<size_t>(requested_bytes % chunk_bytes != 0);
      need = std::max(need, demanded);
    }

    for (auto& [_, buffers] : reclaim_by_numa) {
      buffers.clear();
    }

    // Pass 0 reclaims only chunks no live request is subscribed to.  If that
    // cannot meet the target, pass 1 sweeps again ignoring subscriptions: a
    // starved allocator is worse than a cache miss, and mark_evicting still
    // refuses any chunk a reader has pinned, so the fallback can never pull a
    // buffer out from under a live read — it only costs a future hit.  That
    // fallback belongs to the pressure and explicit-demand paths only: under
    // dispose_on_idle the target is unbounded, so pass 1 would run every round
    // and strip chunks another live request still names — and a chunk somebody
    // is still subscribed to is not idle.
    size_t reclaimed   = 0;
    int const n_passes = _cfg.dispose_on_idle ? 1 : 2;
    // Chunks carry an eviction priority (raised by the requests that name them); lower priorities
    // are reclaimed first, and within one priority the oldest request first. One sweep sorts the
    // chunks that hold a buffer into a bucket per priority, keeping that order within each.
    for (auto& bucket : by_priority) {
      bucket.clear();
    }
    for (auto& er : eviction_batch) {
      if (!er.released || !er.req || !er.req.chunks) { continue; }
      for (cached_chunk* c : *er.req.chunks) {
        if (!c->state.load().is_reclaimable()) { continue; }
        by_priority[c->eviction_priority.load(std::memory_order_relaxed)].push_back(c);
      }
    }
    for (int pass = 0; pass < n_passes && reclaimed < need; ++pass) {
      bool const respect_subscribers = (pass == 0);
      for (std::size_t level = 0; level < by_priority.size() && reclaimed < need; ++level) {
        auto const priority = static_cast<std::uint8_t>(level);
        for (cached_chunk* c : by_priority[level]) {
          if (reclaimed >= need) { break; }
          // A request raised it since the sweep: not a candidate this round. A chunk named by
          // requests of different priorities sits in one bucket, the one its priority had at the
          // sweep, so a second entry for it is skipped below as no longer reclaimable.
          if (c->eviction_priority.load(std::memory_order_relaxed) != priority) { continue; }
          // A single relaxed load answers the whole question: does this chunk
          // hold a reclaimable buffer, and is anybody still subscribed to it?
          auto const snap = c->state.load();
          if (!snap.is_reclaimable()) { continue; }
          if (respect_subscribers && snap.subscribers() != 0) { continue; }
          chunk_state::value prior{};
          if (!c->state.mark_evicting(respect_subscribers, prior)) { continue; }
          // A raise that landed between the check above and the claim: give the chunk back.
          if (c->eviction_priority.load(std::memory_order_relaxed) != priority) {
            [[maybe_unused]] bool const restored = c->state.cancel_evicting(prior);
            assert(restored && "only this claimant can move the chunk out of evicting");
            continue;
          }
          // Still `evicting`, so no refill can have attached a buffer yet.
          c->clear_eviction_priority();
          // Read after the claim, so it is the node of the buffer just taken.
          reclaim_by_numa[c->numa_node.load(std::memory_order_relaxed)].push_back(
            reinterpret_cast<std::byte*>(c->data));
          c->data     = nullptr;
          std::ignore = c->state.mark_empty();  // also clears the populated extent
          ++reclaimed;
          _counters.evictions.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }

    generation_lk.unlock();

    // Count one contended sweep only if it actually claimed cache chunks.
    if (reclaimed > 0 && staging_held > 0) {
      _counters.evictions_with_staging_held.fetch_add(1, std::memory_order_relaxed);
      auto peak = _counters.peak_staging_bytes_at_eviction.load(std::memory_order_relaxed);
      while (staging_held > peak && !_counters.peak_staging_bytes_at_eviction.compare_exchange_weak(
                                      peak, staging_held, std::memory_order_relaxed)) {}
    }

    // Return each NUMA group to its own arena (origin-safe).
    for (auto& [numa, buffers] : reclaim_by_numa) {
      if (!buffers.empty()) { _pool->deallocate_bulk(std::move(buffers), numa); }
    }
    acknowledge_evictions();
  }
}

}  // namespace cucascade::io::cache
