// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cucascade/io/engine_ioctx.hpp>

#include <kvikio/io/local_file.hpp>

namespace cucascade::io {
/// Borrow this context's running io_uring engine and staging resources. The
/// owning ioctx must outlive requests, streams, and scheduled submissions.
inline kvikio::io::local::io_context local_file_io(ioctx& ctx,
                                                   kvikio::io::local::context_options opts = {})
{
  auto* adapter = dynamic_cast<engine_ioctx*>(&ctx);
  if (!adapter || ctx.type() != io_context_type::uring)
    throw std::invalid_argument("local_file_io requires an io_uring context");
  return kvikio::io::local::io_context{adapter->engine(), std::move(opts)};
}
}  // namespace cucascade::io
