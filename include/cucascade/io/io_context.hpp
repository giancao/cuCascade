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

#pragma once

#include <cucascade/cuda/stream.hpp>
#include <cucascade/io/cache/config.hpp>
#include <cucascade/io/cache/metadata_store.hpp>
#include <cucascade/io/io_attribution.hpp>
#include <cucascade/io/io_sender.hpp>
#include <cucascade/io/rest/footer_types.hpp>
#include <cucascade/io/rest/s3/list_parser.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/io/uri_parser.hpp>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cucascade::io {

namespace detail {
struct ioctx_access;
// Internal admission signal. Construct diagnostics only after recording cancellation.
struct closed_read {
  char const* message;
};
}  // namespace detail

enum class io_context_type { uring, restful, s3rdma, cufile };

/// Hint passed to @c open_io_object so a backend can tailor how it resolves an
/// object's metadata.  @c generic resolves the size however is cheapest for the
/// scheme (a HEAD for object stores).  @c parquet_footer_probe asks the backend
/// to resolve the size *and* stash the object's trailing bytes in one
/// round-trip (a suffix-range GET), so the parquet footer reads that follow are
/// served locally instead of costing extra round-trips.
enum class open_hint { generic, parquet_footer_probe };

namespace cache {
class fs_cache;
class cache_handle;
}  // namespace cache

class datasource;

}  // namespace cucascade::io

namespace cucascade::memory {
class topology_index;
}  // namespace cucascade::memory

namespace cucascade::memory {
class memory_reservation_manager;
}  // namespace cucascade::memory

namespace cucascade::io {

/// Dynamic pinned host staging telemetry for an @ref ioctx (zeros when the backend
/// does not use dynamic host staging).
struct host_staging_stats {
  std::size_t held_bytes{0};
  std::size_t peak_held_bytes{0};
  std::uint64_t idle_reclaim_events{0};
  std::uint64_t pressure_reclaim_events{0};
  std::uint64_t reclaimed_bytes{0};
};

// ---------------------------------------------------------------------------
// ioctx
// ---------------------------------------------------------------------------

/**
 * @brief Abstract shared context passed to every datasource.
 *
 * Holds resources that are shared across all datasources (cache, reactor
 * threads, ...). Extend this class to provide a concrete I/O backend.
 *
 * @warning A sender may complete inline or on an I/O worker. Keep an external
 *          owner of a native context through start and all completion callbacks.
 *          KvikIO providers can defer final destruction and reentrant shutdown.
 *          Never call shutdown_cache() or pre_destroy() from a callback that
 *          their drain must wait for.
 *
 * Device resolution and per-thread default stream ordering use the thread
 * calling start(), even when another thread created or connected the sender.
 */
class ioctx : public std::enable_shared_from_this<ioctx> {
 public:
  ioctx();
  virtual ~ioctx();

  [[nodiscard]] virtual io_context_type type() const noexcept = 0;

  /// Start the backend's reactors: launch their worker threads and allocate
  /// per-reactor staging.  Deferred from construction so an ioctx can be built
  /// and parked (e.g. in a per-query map of contexts) without spending thread
  /// or pinned-memory resources until it is first used.  Must be called before
  /// the read API is exercised.  Idempotent.  Backends with no reactors
  /// (blocking) inherit the default no-op.
  virtual void start() {}

  virtual void shutdown() noexcept = 0;

  /// Open the backend-appropriate io_object for @p path (local fds / an
  /// object-store HEAD / ...).  Throws on unsupported / unreachable paths
  /// (callers that want a check-without-open should use @c supports()).
  /// The cudf-coupled datasource layer wraps the result in a
  /// @c cucascade::io::datasource; cudf-free callers drive the read APIs
  /// below directly.
  ///
  /// A leading @c file: URI scheme is stripped HERE, at the single funnel above
  /// the @c create_io_object virtual, rather than at each call site (see
  /// @c strip_file_scheme): an un-stripped URI would reach a local backend's
  /// "unsupported path" throw, which surfaces as a runtime fallback rather than
  /// a clean decline.
  [[nodiscard]] std::shared_ptr<io_object> open_io_object(std::string path)
  {
    return stamped(create_io_object(strip_file_scheme(path)));
  }

  /// As above, forwarding @p hint to the backend's io_object resolution so it
  /// can, e.g., prefetch a parquet footer in the same round-trip as the size.
  [[nodiscard]] std::shared_ptr<io_object> open_io_object(std::string path, open_hint hint)
  {
    return stamped(create_io_object(strip_file_scheme(path), hint));
  }

  /// As above, with the object's size already known (e.g. from an S3
  /// ListObjectsV2 response), so a backend that can act on it skips its size
  /// discovery entirely (no HEAD for object stores).
  [[nodiscard]] std::shared_ptr<io_object> open_io_object(std::string path,
                                                          std::uint64_t known_size)
  {
    return stamped(create_io_object(strip_file_scheme(path), known_size));
  }

  /**
   * @brief Open (and, depending on @p options, create) @p path for writing.
   *
   * The returned object is accepted by the write API below and may also be
   * read through this ioctx (reads clamp to its growing @c size()).  A leading
   * @c file: scheme is stripped, as for @ref open_io_object.  Opening with
   * @c write_mode::create_or_truncate or @c write_mode::create_new changes (or
   * replaces) the file's bytes, so it invalidates the path in this ioctx's
   * cache and metadata store like a write does.
   *
   * @throws not_implemented_error (a @c std::system_error with
   *         @c std::errc::not_supported) when the backend
   *         cannot write; @c std::system_error with the @c errno of the failed
   *         open otherwise (e.g. @c ENOENT for @c write_mode::open_existing on a
   *         missing file, @c EEXIST for @c write_mode::create_new).
   */
  [[nodiscard]] std::shared_ptr<io_object> open_io_object_for_write(
    std::string path, write_open_options options = {});

  /// Open the backend's connections to whatever serves @p bucket_url, ahead of
  /// the first read, so a query does not pay connection setup on its hot path.
  ///
  /// @p bucket_url names a container, not an object -- @c "s3://my-bucket".  A
  /// full object URL is accepted and its key ignored, since connections are per
  /// endpoint and the object adds nothing to the identity.  Deliberately not an
  /// @c io_object: opening one is itself a round trip over the connection being
  /// warmed, which would leave the warm-up nothing left to hide, and it would
  /// tie warm-up traffic to individual data files.
  ///
  /// Best-effort by contract: it must not throw and must not block the caller,
  /// and a failed warm-up is never a reason to fail a read.  For a transport
  /// that is what warms, even a rejected request is a success -- a 403 still
  /// completed the DNS lookup, the TCP connect and the TLS handshake, which is
  /// all that was being bought.
  ///
  /// The default is a no-op, which is the right answer for every backend whose
  /// "connection" is a file descriptor it already holds.
  virtual void warmup(std::string_view /*bucket_url*/) noexcept {}

  /// Whether this backend can serve reads for @p path.  Backends should
  /// validate scheme/protocol support and any backend-specific
  /// preconditions (e.g. file existence for local-disk backends).
  [[nodiscard]] virtual bool supports(std::string_view path) const noexcept = 0;

  // -- Backend capabilities ---------------------------------------------------

  /// Whether the backend can stream data directly into device memory
  /// (e.g. via O_DIRECT + GDS).  Used by @c datasource to answer the
  /// equivalent cudf::io::datasource queries.
  [[nodiscard]] virtual bool supports_device_read() const noexcept = 0;

  [[nodiscard]] virtual bool supports_host_to_device_read() const noexcept = 0;

  /// Whether the backend can serve a batch of host reads in a single dispatch
  /// (cf. @c host_readv_async_io).  When false, the prefetching layer
  /// cannot amortise per-request overhead and must fall back to
  /// @c scan_stage::none.
  [[nodiscard]] virtual bool supports_vector_host_read() const noexcept = 0;

  /// Whether the backend can efficiently serve a batch of device reads.
  /// Backends may still process mixed slices serially when this is false.
  [[nodiscard]] virtual bool supports_device_range_read() const noexcept = 0;

  /// Whether the backend implements the write API (@ref open_io_object_for_write,
  /// @ref host_write, ..., @ref flush).  Conservatively false.
  [[nodiscard]] virtual bool supports_write() const noexcept { return false; }

  /// Whether the backend accepts device-memory write sources
  /// (@ref device_write_async and the device segments of the vector forms).
  /// Conservatively false; implies @ref supports_write.
  [[nodiscard]] virtual bool supports_device_write() const noexcept { return false; }

  /// Whether this backend would rather be handed one batched request covering
  /// everything a reader needs than a stream of small reads as the reader walks
  /// the file.
  ///
  /// Unlike the supports_* flags this is a preference, not a capability: a
  /// backend that says no can still serve a batch, and one that says yes can
  /// still serve small reads.  It reflects what the request itself costs.  For
  /// an object store a read is a round trip, so the shape of the request set
  /// dominates and knowing all of it up front is worth a great deal; for a local
  /// file a read is a syscall against page cache or NVMe, and batching buys
  /// little while forcing the caller to materialise ranges it may not need.
  ///
  /// Conservatively false: a backend opts in.
  [[nodiscard]] virtual bool prefers_bulk_io() const noexcept { return false; }

  /// The smallest unit this backend can address, in bytes.  A read is widened
  /// out to a multiple of it before being issued: a local file opened O_DIRECT
  /// can only transfer whole pages, while an object store addresses single
  /// bytes and pays nothing for an odd offset.
  ///
  /// Conservatively 1 -- a backend that has not opted in is never widened.
  [[nodiscard]] virtual std::size_t min_alignment_requirement() const noexcept { return 1; }

  /// The largest gap between two ranges still worth bridging into one request,
  /// in bytes.  The bridged bytes are fetched and discarded, traded against the
  /// cost of a second request: a page for a local file, a whole round trip for
  /// an object store, which is why the two want very different answers.
  ///
  /// Conservatively 0 -- only adjacent ranges are fused.
  [[nodiscard]] virtual std::size_t merge_gap_size() const noexcept { return 0; }

  /// How many scan tasks the readahead manager may keep in flight against this
  /// backend at once, as configured on its reactors.  Zero means this backend
  /// opts out of readahead scheduling entirely.
  ///
  /// The bound is a property of the backend, not of the query: it reflects the
  /// queue depth the device is worth driving at (see the per-backend defaults
  /// on each reactor config).  The base returns 0 so a backend that has not
  /// opted in is never scheduled against.
  [[nodiscard]] virtual std::size_t n_max_concurrent_scans() const noexcept { return 0; }

  /// Size of one staging block on this backend's reactors, in bytes.  A reactor
  /// that fills cache chunks computes each fragmented fill's extent with
  /// @c cache::fill_span(fill, chunk->offset, staging_block_size), so this MUST
  /// equal @c fs_cache::chunk_size() — @ref initialize_cache checks it.
  ///
  /// Conservatively 0 — a backend that has not opted in does not stage through
  /// cache chunks and is not checked.
  [[nodiscard]] virtual std::size_t staging_block_size() const noexcept { return 0; }

  /// Build the prefetching cache.  One-shot — calling twice is a no-op
  /// after the first successful build.  The cache holds a raw
  /// back-pointer to this ioctx and stays alive until @ref
  /// shutdown_cache is called (or this ioctx is destroyed).  The cache
  /// builds and owns its @c buffer_pool from @p reservation_manager's
  /// HOST-tier memory spaces; @p buffer_pool_slabs sizes that pool.
  ///
  /// The cache constructs itself in an "armed" or "unarmed" state
  /// depending on @c supports_vector_host_read(); the ioctx is unaware
  /// of that distinction — it simply forwards lookups through @c cache().
  void initialize_cache(
    cucascade::memory::memory_reservation_manager& reservation_manager,
    io::cache::config const& cache_config,
    std::shared_ptr<const cucascade::memory::topology_index> topology_index) noexcept;

  /// Tear down the cache (drains background workers and any in-flight
  /// IO via @c admission_control).  Idempotent.  The owner (scan
  /// manager) calls this BEFORE releasing the @c buffer_pool the cache
  /// was constructed with — otherwise workers may issue final IO
  /// against a destroyed pool.
  ///
  /// It also waits for every asynchronous write still in flight on this ioctx:
  /// each holds a pending cache invalidation (see the write API) that must run
  /// before the cache goes.  A write gated on a busy caller stream therefore
  /// delays this call until the stream reaches it, and calling it from a
  /// continuation running on one of this ioctx's reactor threads can deadlock
  /// on writes that reactor still has to finish.  The same holds for
  /// @ref pre_destroy.
  void shutdown_cache() noexcept;

  /// Every concrete derived class MUST call this as the very first
  /// statement in its destructor.  It drains the cache (so its workers
  /// stop issuing IO) while the derived object's reactors / handles
  /// are still alive.  Without this, the cache's defensive shutdown
  /// in @c ~ioctx would run AFTER the derived part of the
  /// object has been destroyed, and worker callbacks would reach
  /// already-destroyed reactors.
  ///
  /// Idempotent — calling @c shutdown_cache directly before this is
  /// fine.  Cheap when no cache was ever initialised.
  void pre_destroy() noexcept { shutdown_cache(); }

  [[nodiscard]] cache::fs_cache* cache() noexcept { return _cache.get(); }

  /// True iff @c host_read / @c device_read should consult the cache
  /// before falling through to the backend.  Computed live so it tracks
  /// @ref initialize_cache / @ref shutdown_cache transitions.
  [[nodiscard]] inline bool uses_fs_cache() const noexcept { return can_use_fs_cache() && _cache; }

  /// Per-file metadata cache that lives independently of the prefetching
  /// cache.  Always available — callers that have parsed file metadata
  /// (e.g. a parquet footer) park it here so a later scan of the same
  /// path can skip the parse without depending on whether the
  /// prefetching machinery has been wired up.
  [[nodiscard]] cache::metadata_store& metadata_store() noexcept { return *_metadata_store; }
  [[nodiscard]] cache::metadata_store const& metadata_store() const noexcept
  {
    return *_metadata_store;
  }

  /// Logical role for non-overlapping byte attribution (@c scan_native,
  /// @c scan_kvikio, @c disk_spill, or @c none).
  void set_attribution_role(io_attribution_role role) noexcept { _attribution_role = role; }

  [[nodiscard]] io_attribution_role attribution_role() const noexcept { return _attribution_role; }

  [[nodiscard]] std::shared_ptr<io_attribution_ledger> const& attribution_ledger() const noexcept
  {
    return _attribution;
  }

  [[nodiscard]] io_attribution_snapshot attribution_snapshot() const noexcept
  {
    return _attribution->snapshot();
  }

  void record_cache_hit(std::uint64_t bytes) noexcept
  {
    _attribution->record_cache_hit(bytes);
    if (_attribution_role != io_attribution_role::none) {
      global_attribution_ledger(_attribution_role).record_cache_hit(bytes);
    }
  }

  // -- Physical range alignment ------------------------------------------------

  /// Align each input range's ends outward to the backend's I/O alignment and
  /// coalesce overlapping/adjacent results into a minimal set of aligned,
  /// non-overlapping ranges (sorted by offset).  @p alignment is a lower bound:
  /// when unset, or smaller than the backend's optimal alignment, the backend
  /// uses its own alignment instead.  Input ranges with a negative offset or a
  /// non-positive size are dropped, and no result ends past INT64_MAX (an end
  /// clamped there may be unaligned).
  [[nodiscard]] virtual std::vector<byte_range> align_and_coalesce(
    std::span<const byte_range> ranges,
    std::optional<size_t> alignment = std::nullopt) const noexcept = 0;

  // -- Cache-aware reads --------------------------------------------------------
  //
  // The read entry points callers should use: when the prefetching cache is
  // armed they serve (and account) the read through it, otherwise they fall
  // through to the backend primitives (*_io below).  @p handle is the scan's
  // cache_handle (from a prior fadvise/insert), passed as a raw pointer
  // so the cache can consume/observe it; it may be null when the caller made
  // no prefetch reservation. For async reads keep a non-null handle valid
  // at the same address until start() returns.
  //
  // @p priority picks the reactor queue tier (see @ref io_priority).  Left at
  // @c automatic, every read goes high (demand); only an explicit @c low
  // goes low.  A backend without tiered queues ignores it.

  /// Synchronous cache-bypassing host read with full logical byte attribution
  /// (used by spill paths that must never populate or consult @c fs_cache).
  size_t host_read_uncached(const io_object& obj, size_t offset, size_t size, uint8_t* dst);

  size_t host_read(const io_object& obj,
                   size_t offset,
                   size_t size,
                   uint8_t* dst,
                   cache::cache_handle* handle = nullptr,
                   io_priority priority        = io_priority::automatic);

  [[nodiscard]] bytes_sender host_read_async(
    const io_object& obj,
    size_t offset,
    size_t size,
    uint8_t* dst,
    cache::cache_handle* handle = nullptr,
    io_priority priority        = io_priority::automatic) noexcept;

  [[nodiscard]] bytes_sender device_read_async(
    const io_object& obj,
    size_t offset,
    size_t size,
    uint8_t* dst,
    ::cuda::stream_ref stream,
    cache::cache_handle* handle = nullptr,
    io_priority priority        = io_priority::automatic) noexcept;

  // -- Writes -------------------------------------------------------------------
  //
  // The write entry points callers should use.  They validate, drop everything
  // the prefetching cache and the metadata store hold for the object's path
  // (again once the write settled, before the future resolves, so a prefetch
  // that raced the write is dropped too), and forward to the backend hooks
  // below.
  //
  // Invalidation scope:
  //  - It covers THIS ioctx's cache and metadata store only.  Another ioctx
  //    caching the same path stays stale: read written files through the
  //    writing ioctx (or one without a cache).
  //  - It matches the path string as given (@c object_path()); no
  //    normalisation, so "/a//b", "/a/./b" or a symlink to it are other paths.
  //  - A reader holding a cache handle taken before the write keeps its view
  //    of the old bytes; readers that start afterwards see the new ones.
  //  - It reads the cache pointer unsynchronised, like the read wrappers: do
  //    not race writes with initialize_cache() / shutdown_cache().
  //
  // Semantics shared by every form:
  //  - @p obj must come from @ref open_io_object_for_write (otherwise
  //    @c std::errc::bad_file_descriptor); a backend without writes reports
  //    @c not_implemented_error (a @c std::system_error with
  //    @c std::errc::not_supported).
  //  - Writes are never clamped: one at or past EOF extends the file (a gap
  //    reads back as zeros) and @c obj.size() grows to cover every completed
  //    write before its future resolves.  A new io_object opened afterwards,
  //    through any backend, sees the bytes; @ref flush is for durability only.
  //  - Any alignment is accepted.  4 KiB-aligned offsets and sizes let the
  //    backend bypass the page cache entirely (O_DIRECT); unaligned heads and
  //    tails go through it.
  //  - A future resolves with the total bytes requested once every byte was
  //    written.  On error it fails with the first error, but only after every
  //    operation of the request has stopped touching the source and the file;
  //    bytes already written stay written.
  //  - SOURCE LIFETIME: a source buffer must stay valid and unmodified until
  //    the sender settles.  A device source is copied on @p stream when the
  //    backend starts the write, so the write observes all work enqueued on
  //    @p stream before start (and possibly work enqueued after it); in
  //    particular do not release the source with a stream-ordered free before
  //    the sender settles.  No buffer registration is required.
  //  - Concurrent writes to disjoint ranges are safe, also when they share a
  //    block or page.  Overlapping writes in flight together, or reads of a
  //    range being written, give unspecified bytes; the segments of one vector
  //    call must not overlap (@c std::invalid_argument).
  //  - @p priority picks the reactor queue tier as for reads (@c automatic ->
  //    high).  Asynchronous forms never throw: every error, including invalid
  //    arguments, arrives through the future.
  //  - Zero-size writes return 0 without I/O; zero-size segments are dropped.

  /// Synchronously write @p size bytes of host memory @p src at @p offset on
  /// the calling thread.  @return @p size.  @throws on any error.
  std::size_t host_write(const io_object& obj,
                         std::size_t offset,
                         std::size_t size,
                         const std::uint8_t* src);

  [[nodiscard]] bytes_sender host_write_async(
    const io_object& obj,
    std::size_t offset,
    std::size_t size,
    const std::uint8_t* src,
    io_priority priority = io_priority::automatic) noexcept;

  /// Write @p size bytes of device memory @p src (stream-ordered on @p stream,
  /// see SOURCE LIFETIME above) at @p offset. A null @p stream is the legacy
  /// default stream.
  [[nodiscard]] bytes_sender device_write_async(
    const io_object& obj,
    std::size_t offset,
    std::size_t size,
    const std::uint8_t* src,
    ::cuda::stream_ref stream,
    io_priority priority = io_priority::automatic) noexcept;

  /// Vectored host write: every segment's @c src is host memory.
  [[nodiscard]] bytes_sender host_writev_async(
    const io_object& obj,
    std::span<const write_slice> slices,
    io_priority priority = io_priority::automatic) noexcept;

  /// Vectored device write: every segment's @c src is device memory, read in
  /// stream order on @p stream. A null @p stream is the legacy default stream.
  [[nodiscard]] bytes_sender device_writev_async(
    const io_object& obj,
    std::span<const write_slice> slices,
    ::cuda::stream_ref stream,
    io_priority priority = io_priority::automatic) noexcept;

  /// Host and device segments in one request (one sender); the device
  /// segments are read in stream order on @p stream.  No segment may overlap
  /// another, host or device. A null @p stream is the legacy default stream.
  [[nodiscard]] bytes_sender mixed_writev_async(
    const io_object& obj,
    std::span<const write_slice> host_slices,
    std::span<const write_slice> device_slices,
    ::cuda::stream_ref stream,
    io_priority priority = io_priority::automatic) noexcept;

  /// Make every write whose sender completed before this call durable
  /// (@c fdatasync for local files), on the calling thread.  Writes still in
  /// flight are not covered.  @throws on any error.
  void flush(const io_object& obj);

  /// Asynchronous @ref flush, executed by a reactor.
  [[nodiscard]] done_sender flush_async(const io_object& obj,
                                        io_priority priority = io_priority::automatic) noexcept;

  // -- Backend primitives (cache-unaware) ----------------------------------------

  virtual size_t host_read_io(const io_object& obj, size_t offset, size_t size, uint8_t* dst) = 0;

  [[nodiscard]] virtual bytes_sender host_read_async_io(
    const io_object& obj,
    size_t offset,
    size_t size,
    uint8_t* dst,
    io_priority priority = io_priority::automatic) noexcept;

  [[nodiscard]] virtual bytes_sender device_read_async_io(
    const io_object& obj,
    size_t offset,
    size_t size,
    uint8_t* dst,
    ::cuda::stream_ref stream,
    io_priority priority = io_priority::automatic) noexcept;

  [[nodiscard]] virtual bytes_sender host_readv_async_io(
    const io_object& obj,
    std::span<const slice> slices,
    io_priority priority = io_priority::automatic) noexcept;

  /// Read every slice of @p slices into its device destination, ordered after
  /// the work queued on @p stream before start. A null @p stream is the
  /// legacy default stream. The sender resolves to the
  /// total bytes read: each slice is clamped to EOF, the size recorded on @p obj
  /// (a slice starting past it reads 0 bytes), and every clamped byte is
  /// delivered -- a file that shrank below that size after the open fails the
  /// read instead of resolving with bytes that were never written to the
  /// destination (the uring and cuFile backends fail it with a @c std::system_error
  /// of @c std::errc::io_error; another backend may report its own exception type).
  /// It settles only once every
  /// slice has stopped touching its destination -- a failed or cancelled slice
  /// does not settle the sender while a sibling is still writing.  On success
  /// the bytes are in place: no further synchronization of @p stream is needed
  /// to finish the read (ordering later consumer work is the caller's
  /// business).  The destinations must stay valid until the sender settles.
  [[nodiscard]] virtual bytes_sender device_readv_async_io(
    const io_object& obj,
    std::span<const slice> slices,
    ::cuda::stream_ref stream,
    io_priority priority = io_priority::automatic) noexcept;

  /// The sole asynchronous backend hook. All scalar/vector host/device APIs
  /// construct prepared slices and forward here; reactors perform physical
  /// chunking only after queue and slot pressure are known.
  ///
  /// Precondition for dual-target (`HOST + DEVICE`) slices: the host target
  /// buffer (contiguous or scatter chunks overlapping the device copy range)
  /// must be CUDA page-locked (pinned; `PORTABLE` when accessed across GPUs,
  /// e.g. from `fs_cache` / `fixed_size_host_memory_resource` with
  /// `make_portable = true`). Passing pageable host memory on a dual-target
  /// slice is rejected on the KvikIO backend with @c std::invalid_argument.
  [[nodiscard]] virtual bytes_sender mixed_readv_async_io(
    const io_object& obj, std::vector<prepared_io_slice>&& slices) noexcept = 0;

  [[nodiscard]] bytes_sender host_device_readv_async_io(
    const io_object& obj, std::vector<prepared_io_slice>&& slices) noexcept
  {
    return mixed_readv_async_io(obj, std::move(slices));
  }

  /// Backend hook behind @ref host_write.  The default throws
  /// @c not_implemented_error (@c std::errc::not_supported).
  virtual std::size_t host_write_io(const io_object& obj,
                                    std::size_t offset,
                                    std::size_t size,
                                    const std::uint8_t* src);

  /// The sole asynchronous backend write hook: every asynchronous write form
  /// builds write slices (@c make_host_write_slice / @c make_device_write_slice)
  /// and forwards here.  An implementation validates them with
  /// @c validate_write_slices.  The default resolves with
  /// @c not_implemented_error.  Contract: the returned sender must settle
  /// before this ioctx is destroyed (the front end's completion pass touches
  /// its metadata store) -- reactor-backed contexts join their reactors in
  /// their destructor, eager ones resolve before returning.
  [[nodiscard]] virtual bytes_sender mixed_writev_async_io(
    const io_object& obj, std::vector<prepared_io_slice>&& slices) noexcept;

  /// Backend hook behind @ref flush.  The default throws
  /// @c not_implemented_error (@c std::errc::not_supported).
  virtual void flush_io(const io_object& obj);

  /// Backend hook behind @ref flush_async.  The default resolves with
  /// @c not_implemented_error.
  [[nodiscard]] virtual done_sender flush_async_io(const io_object& obj,
                                                   io_priority priority) noexcept;

  bool can_use_fs_cache() const noexcept
  {
    return supports_vector_host_read() || supports_host_to_device_read();
  }

  /// Total pinned host staging bytes owned/borrowed by this context (0 if unreported).
  [[nodiscard]] virtual std::size_t host_staging_bytes() const noexcept { return 0; }

  /// Cumulative dynamic host staging telemetry for this context (zeros if unsupported).
  [[nodiscard]] virtual host_staging_stats staging_stats() const noexcept { return {}; }

  /// Non-blocking hint asking a dynamically staged backend to return idle staging blocks
  /// to its HOST pool immediately. Returns true if the backend supports dynamic idle
  /// staging reclaim and accepted the request; false otherwise.
  virtual bool reclaim_idle_staging() noexcept { return false; }

  /// Set the HOST occupancy threshold for proactive staging reclaim. KvikIO ignores
  /// values outside (0, 1) and clamps valid inputs to [0.05, 0.95]. No-op if unsupported.
  virtual void set_staging_pressure_threshold(double /*fraction*/) noexcept {}

  // -- Object-store control plane ----------------------------------------------
  //
  // Optional control-plane hooks implemented by object-store backends
  // (@c rest::rest_ioctx and @c rest::kvikio_rest_ioctx).  Default
  // implementations throw @c not_implemented_error so callers can dispatch
  // polymorphically through @c ioctx without downcasting.

  /// Stream a bucket's S3 ListObjectsV2 pages under @p prefix to @p sink.
  virtual void list_objects_paged(
    std::string_view bucket,
    std::string_view prefix,
    std::size_t page_size,
    std::function<bool(rest::s3::list_objects_v2_page const&)> const& sink,
    std::optional<std::size_t> max_scanned = std::nullopt);

  /// Collect all S3 ListObjectsV2 entries under @p prefix in document order.
  [[nodiscard]] virtual std::vector<rest::s3::list_entry> list_objects(
    std::string_view bucket,
    std::string_view prefix,
    std::size_t page_size               = 1000,
    std::optional<std::size_t> max_keys = std::nullopt);

  /// Configured match cap for S3 listing / glob resolution.
  [[nodiscard]] virtual std::size_t list_max_matches() const;

  /// Concurrently probe footers for @p paths and stream outcomes serially to
  /// @p on_result on the calling thread.
  virtual void resolve_footer_objects(
    std::span<std::string const> paths,
    std::function<void(rest::footer_resolve_result)> const& on_result,
    std::stop_token stop = {});

  /// Live / high-water bytes reserved from the footer-resolve stash budget.
  [[nodiscard]] virtual std::size_t footer_stash_reserved_bytes() const noexcept { return 0; }
  [[nodiscard]] virtual std::size_t footer_stash_reserved_peak_bytes() const noexcept { return 0; }

 protected:
  /// True only for providers backed by a deferred-destroy reaper (KvikIO local/REST) where a
  /// completion callback may drop the final @c std::shared_ptr<ioctx>. Native @c templated_ioctx
  /// returns false and relies on external owner keepalive.
  [[nodiscard]] virtual bool supports_deferred_destroy() const noexcept { return false; }

  /// Weak view of the most recently initialized @c fs_cache (updated only on successful
  /// @ref initialize_cache, never mutated by @ref shutdown_cache).
  [[nodiscard]] std::weak_ptr<cache::fs_cache> cache_weak() const noexcept { return _cache_weak; }

  /// Optional backend admission check run on cache-hit fast paths that bypass
  /// @c *_io hooks.  Throw to reject @p obj or a closed context.
  virtual void validate_read_admission(io_object const& /*obj*/) const {}

  /// Whether @ref host_read_io records its own failure attribution before
  /// rethrowing (avoids double-counting in @ref host_read_uncached).
  [[nodiscard]] virtual bool host_read_io_records_failure() const noexcept { return false; }
  /// Backend hook: open native handles / resolve metadata for @p path and
  /// return a populated io_object.  Invoked by @c open_datasource; not part of
  /// the public surface (callers receive a ready @c datasource).  Throws
  /// on unsupported / unreachable paths.
  virtual std::shared_ptr<io_object> create_io_object(std::string path) = 0;

  /// Hinted variant.  The base implementation ignores @p hint and delegates to
  /// the required @c create_io_object(path); a backend that can act on the hint
  /// (e.g. rest_ioctx's suffix-range footer probe) overrides this.  Kept a
  /// distinct virtual — not a defaulted argument on the pure virtual above — so
  /// the hint dispatches on the dynamic type instead of binding statically.
  virtual std::shared_ptr<io_object> create_io_object(std::string path, open_hint hint);

  /// Known-size variant.  The base implementation ignores @p known_size and
  /// delegates to the required @c create_io_object(path); a backend whose size
  /// discovery would otherwise cost a round-trip overrides this to build the
  /// io_object without one.  Same distinct-virtual rationale as the hint
  /// variant above.
  virtual std::shared_ptr<io_object> create_io_object(std::string path, std::uint64_t known_size);

  /// Backend hook behind @ref open_io_object_for_write (scheme already
  /// stripped).  The default throws @c not_implemented_error
  /// (@c std::errc::not_supported).
  virtual std::shared_ptr<io_object> create_io_object_for_write(std::string path,
                                                                write_open_options options);

  /// Owned by this ioctx.  Built by @ref initialize_cache, shut down and released
  /// by @ref shutdown_cache (or the ioctx destructor as a safety net,
  /// though callers are expected to drive the lifecycle explicitly so
  /// reactors stay alive while workers drain).
  std::shared_ptr<cache::fs_cache> _cache;

  /// Weak view updated only on successful @ref initialize_cache (never modified by
  /// @ref shutdown_cache) so lazy operations starting concurrently with cache shutdown can safely
  /// lock without racing on @c _cache.
  std::weak_ptr<cache::fs_cache> _cache_weak;

  /// Independent of the prefetching machinery — exposed via @c metadata_store().  Shared with
  /// the completions of asynchronous writes, which can outlive the ioctx (see
  /// @c ~templated_ioctx).
  std::shared_ptr<cache::metadata_store> _metadata_store{std::make_shared<cache::metadata_store>()};

  /// Per-context attribution ledger; survives @c shutdown_cache / @c reset_caches.
  std::shared_ptr<io_attribution_ledger> _attribution{std::make_shared<io_attribution_ledger>()};
  io_attribution_role _attribution_role{io_attribution_role::none};

 private:
  friend class cache::fs_cache;
  friend struct detail::ioctx_access;
  // Check backend admission on paths that can finish without calling the backend.
  [[nodiscard]] std::exception_ptr read_admission_error(io_object const& obj) const noexcept;

  /// Shared body of the asynchronous write forms: validate, build the write
  /// slices, dispatch lazily to @ref mixed_writev_async_io, and run two-pass
  /// cache/metadata invalidation around the write on start/completion.
  [[nodiscard]] bytes_sender submit_write(const io_object& obj,
                                          std::span<const write_slice> host_slices,
                                          std::span<const write_slice> device_slices,
                                          ::cuda::stream_ref stream,
                                          io_priority priority) noexcept;

  /// Drop what the prefetching cache (when attached) and the metadata store
  /// hold for @p object_path.
  void invalidate_cached(std::string_view object_path) noexcept;

  /// Stamp a freshly opened object with its path's metadata epoch.
  std::shared_ptr<io_object> stamped(std::shared_ptr<io_object> object) noexcept
  {
    if (object != nullptr) _metadata_store->stamp(*object);
    return object;
  }
};

}  // namespace cucascade::io
