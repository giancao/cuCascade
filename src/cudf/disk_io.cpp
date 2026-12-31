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

#include "disk_io.hpp"

#include <cucascade/io/io_context.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace cucascade {
namespace detail {
namespace {

template <typename Slice>
[[nodiscard]] std::size_t total_bytes(std::span<Slice const> slices) noexcept
{
  std::size_t bytes = 0;
  for (auto const& slice : slices) {
    bytes += slice.size();
  }
  return bytes;
}

void check_transferred(std::size_t transferred,
                       std::size_t expected,
                       char const* what,
                       std::string const& path)
{
  if (transferred != expected) {
    throw std::runtime_error(std::string("disk tier: ") + what + " of '" + path + "' transferred " +
                             std::to_string(transferred) + " of " + std::to_string(expected) +
                             " bytes");
  }
}

[[nodiscard]] io::write_open_options batch_file_open_options(std::size_t file_size) noexcept
{
  io::write_open_options options;
  // generate_disk_file_path() created the file; never re-create a path that was removed since.
  options.mode      = io::write_mode::open_existing;
  options.size_hint = file_size;
  return options;
}

}  // namespace

void write_disk_file_device(io::ioctx& ctx,
                            std::string const& path,
                            std::span<io::write_slice const> slices,
                            ::cuda::stream_ref stream,
                            std::size_t file_size)
{
  if (!ctx.supports_device_write()) {
    throw std::logic_error(
      "disk tier: the io context of the DISK memory space cannot write device memory");
  }
  if (slices.empty()) { return; }
  auto const expected = total_bytes(slices);
  auto const object   = ctx.open_io_object_for_write(path, batch_file_open_options(file_size));
  auto const written  = io::sync_wait(ctx.device_writev_async(*object, slices, stream));
  check_transferred(written, expected, "write", path);
}

void write_disk_file_host(io::ioctx& ctx,
                          std::string const& path,
                          std::span<io::write_slice const> slices,
                          std::size_t file_size)
{
  if (!ctx.supports_write()) {
    throw std::logic_error("disk tier: the io context of the DISK memory space cannot write");
  }
  if (slices.empty()) { return; }
  auto const expected = total_bytes(slices);
  auto const object   = ctx.open_io_object_for_write(path, batch_file_open_options(file_size));
  auto const written  = io::sync_wait(ctx.host_writev_async(*object, slices));
  check_transferred(written, expected, "write", path);
}

void read_disk_file_device(io::ioctx& ctx,
                           std::string const& path,
                           std::span<io::slice const> slices,
                           ::cuda::stream_ref stream)
{
  if (!ctx.supports_device_read()) {
    throw std::logic_error(
      "disk tier: the io context of the DISK memory space cannot read into device memory");
  }
  if (slices.empty()) { return; }
  auto const expected = total_bytes(slices);
  auto const object   = ctx.open_io_object(path);
  // The cache-unaware primitive: spill files are read once and must never enter (or be served
  // from) a prefetching cache the context may share with a scan.
  auto const bytes_read = io::sync_wait(ctx.device_readv_async_io(*object, slices, stream));
  check_transferred(bytes_read, expected, "read", path);
}

void read_disk_file_host(io::ioctx& ctx, std::string const& path, std::span<io::slice const> slices)
{
  if (slices.empty()) { return; }
  auto const expected   = total_bytes(slices);
  auto const object     = ctx.open_io_object(path);
  auto const bytes_read = io::sync_wait(ctx.host_readv_async_io(*object, slices));
  check_transferred(bytes_read, expected, "read", path);
}

}  // namespace detail
}  // namespace cucascade
