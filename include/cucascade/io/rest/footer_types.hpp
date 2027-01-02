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

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace cucascade::io {
class io_object;
}  // namespace cucascade::io

namespace cucascade::io::rest {

// ---------------------------------------------------------------------------
// shared_byte_span
// ---------------------------------------------------------------------------

namespace detail {

/// Owns a byte buffer plus a span over it.  Exists so @ref make_shared_byte_span
/// can hand out a shared_ptr to the *span* (via the aliasing constructor) while
/// the shared_ptr's control block keeps the *buffer* alive.  Never held
/// directly by callers.
struct byte_storage {
  std::vector<std::uint8_t> bytes;
  std::span<const std::uint8_t> view;

  // `bytes` is declared first, so it is already initialised when `view` binds
  // to it — the span never sees a moved-from buffer.
  explicit byte_storage(std::vector<std::uint8_t> b) : bytes(std::move(b)), view(bytes) {}

  // Non-copyable, non-movable: `view` points into `bytes`, so copying would
  // deep-copy the buffer and leave the copy's span aimed at the original's
  // allocation.  Only ever built in place by make_shared, so neither is needed.
  byte_storage(byte_storage const&)            = delete;
  byte_storage& operator=(byte_storage const&) = delete;
  byte_storage(byte_storage&&)                 = delete;
  byte_storage& operator=(byte_storage&&)      = delete;
};

}  // namespace detail

/// A shared, immutable view over a byte buffer.
///
/// Deliberately a span rather than a @c vector: consumers only ever read
/// through it (@c data / @c size / @c subspan), so exposing the container type —
/// and with it its allocator, growth policy and mutation API — would leak an
/// implementation detail into the interface.  Ownership still rides along: the
/// shared_ptr is built with the aliasing constructor, so the control block
/// retains the underlying buffer while the pointer itself refers to the span.
using shared_byte_span = std::shared_ptr<const std::span<const std::uint8_t>>;

/// Take ownership of @p bytes and return a @ref shared_byte_span over it.
/// A single allocation: the buffer and its span live in one control block.
[[nodiscard]] shared_byte_span make_shared_byte_span(std::vector<std::uint8_t> bytes);

// ---------------------------------------------------------------------------
// footer_resolve_result
// ---------------------------------------------------------------------------

/// One resolved entry of a batched footer resolve
/// (@c ioctx::resolve_footer_objects).  Exactly one of {object, error}
/// is set.
///
/// @c object is stashless — identity, size and validation tag only.  The
/// suffix window bytes arrive in @c footer instead, whose buffer is the byte
/// lease: it is allocated against the ioctx-wide footer budget
/// (@c config::footer_resolve_stash_budget) and the bytes return to that
/// budget when the buffer is freed, so the intended lifetime is parse-only.
/// Reads on @c object inside the window re-GET over the network.  @c footer
/// is null on the HEAD-fallback path (probe unusable), where @c window_lo
/// stays 0.
struct footer_resolve_result {
  std::size_t index{0};               ///< position in the submitted span
  std::string path;                   ///< the submitted path, verbatim
  std::shared_ptr<io_object> object;  ///< stashless: size + validation tag
  shared_byte_span footer;            ///< suffix window bytes (the lease)
  std::size_t window_lo{0};           ///< file offset of footer->front()
  std::exception_ptr error;           ///< per-entry failure, isolated
};

}  // namespace cucascade::io::rest
