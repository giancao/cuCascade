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

#include <cucascade/cudf/builtin_converters.hpp>
#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/io_sender.hpp>

#include <stdexec/execution.hpp>

#include <cstddef>
#include <future>
#include <memory>
#include <type_traits>

using cucascade::representation_converter_registry;

static_assert(stdexec::sender<cucascade::io::bytes_sender>);
static_assert(
  std::is_same_v<decltype(std::declval<cucascade::io::datasource&>().host_read_ranges_async(
                   std::declval<std::span<cucascade::io::slice const>>())),
                 cucascade::io::bytes_sender>);
static_assert(
  std::is_same_v<decltype(std::declval<cucascade::io::datasource&>().device_read_ranges_async(
                   std::declval<std::span<cucascade::io::slice const>>(),
                   std::declval<::cuda::stream_ref>())),
                 cucascade::io::bytes_sender>);
static_assert(std::is_same_v<decltype(std::declval<cucascade::io::datasource&>().host_read_async(
                               std::size_t{0}, std::size_t{0})),
                             std::future<std::unique_ptr<cudf::io::datasource::buffer>>>);

int main()
{
  // Storing the address through a volatile forces the linker to resolve the symbol against the
  // installed library.
  void (*volatile register_converters)(representation_converter_registry&) =
    &cucascade::register_builtin_converters;
  if (register_converters == nullptr) { return 1; }
  return cucascade::io::sync_wait(cucascade::io::detail::make_value_sender<std::size_t>(7)) == 7
           ? 0
           : 2;
}
