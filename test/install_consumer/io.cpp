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

#include <cucascade/io/config.hpp>
#include <cucascade/io/datasource_factory.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/io_sender.hpp>
#include <cucascade/io/uring/uring_reactor.hpp>

#include <stdexec/execution.hpp>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

static_assert(stdexec::sender<cucascade::io::bytes_sender>);
static_assert(stdexec::sender<cucascade::io::done_sender>);

struct consumer_io_object final : cucascade::io::io_object {
  [[nodiscard]] std::string const& raw_file_cache_id() const noexcept override { return _path; }
  [[nodiscard]] std::string const& object_path() const noexcept override { return _path; }
  [[nodiscard]] std::size_t size() const noexcept override { return 0; }

 private:
  std::string _path{"consumer://empty"};
};

struct consumer_ioctx final : cucascade::io::ioctx {
  consumer_ioctx() : cucascade::io::ioctx() {}

  void shutdown() noexcept override {}

  [[nodiscard]] cucascade::io::io_context_type type() const noexcept override
  {
    return cucascade::io::io_context_type::uring;
  }

  [[nodiscard]] bool supports(std::string_view) const noexcept override { return true; }
  [[nodiscard]] bool supports_device_read() const noexcept override { return false; }
  [[nodiscard]] bool supports_host_to_device_read() const noexcept override { return false; }
  [[nodiscard]] bool supports_vector_host_read() const noexcept override { return true; }
  [[nodiscard]] bool supports_device_range_read() const noexcept override { return false; }

  [[nodiscard]] std::vector<cucascade::io::byte_range> align_and_coalesce(
    std::span<cucascade::io::byte_range const> ranges,
    std::optional<std::size_t>) const noexcept override
  {
    return {ranges.begin(), ranges.end()};
  }

  std::size_t host_read_io(cucascade::io::io_object const&,
                           std::size_t,
                           std::size_t,
                           std::uint8_t*) override
  {
    return 0;
  }

  [[nodiscard]] cucascade::io::bytes_sender mixed_readv_async_io(
    cucascade::io::io_object const&,
    std::vector<cucascade::io::prepared_io_slice>&&) noexcept override
  {
    return cucascade::io::detail::make_value_sender<std::size_t>(0);
  }

  std::shared_ptr<cucascade::io::io_object> create_io_object(std::string) override
  {
    return std::make_shared<consumer_io_object>();
  }
};

struct capture_receiver {
  using receiver_concept = stdexec::receiver_t;

  std::size_t* out{nullptr};
  bool* done{nullptr};

  void set_value(std::size_t n) && noexcept
  {
    if (out != nullptr) { *out = n; }
    if (done != nullptr) { *done = true; }
  }
  void set_value() && noexcept
  {
    if (done != nullptr) { *done = true; }
  }
  void set_error(std::exception_ptr) && noexcept {}
  void set_stopped() && noexcept {}
};

}  // namespace

int main()
{
  // Storing the address through a volatile forces the linker to resolve the symbol against the
  // installed library.
  bool (*volatile supports)(std::string_view) = &cucascade::io::uring::uring_reactor::supports;
  auto* volatile factory                      = &cucascade::io::make_uring_ioctx_factory;
  if (supports == nullptr || factory == nullptr) { return 1; }

  // Cross-library sender return, connect, start, sync_wait, and destruction.
  auto ctx = std::make_shared<consumer_ioctx>();
  auto obj = ctx->open_io_object("consumer://empty");

  auto sender = ctx->host_read_async(*obj, 0, 0, nullptr);
  static_assert(std::is_same_v<decltype(sender), cucascade::io::bytes_sender>);

  std::size_t got = 99;
  bool finished   = false;
  auto op         = stdexec::connect(std::move(sender), capture_receiver{&got, &finished});
  stdexec::start(op);
  if (!finished || got != 0) { return 2; }

  auto done_s = cucascade::io::detail::make_done_sender();
  static_assert(std::is_same_v<decltype(done_s), cucascade::io::done_sender>);
  cucascade::io::sync_wait(std::move(done_s));
  return 0;
}
