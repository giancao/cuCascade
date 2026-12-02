// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cucascade/io/engine_ioctx.hpp>

#include <kvikio/io/local_read.hpp>

namespace cucascade::io {
/// Open a local file with this context's existing engine. Hold the context until the
/// reads finish or shutdown returns. This direct API uses the caller's buffer budget.
inline kvikio::io::local_file_reader open_local_reader(ioctx& ctx, std::string path)
{
  auto* adapter = dynamic_cast<engine_ioctx*>(&ctx);
  if (!adapter ||
      (ctx.type() != io_context_type::uring && ctx.type() != io_context_type::cufile_posix &&
       ctx.type() != io_context_type::cufile))
    throw std::invalid_argument("open_local_reader requires a local file engine context");
  return {adapter->engine(), ctx.open_io_object(std::move(path))};
}
}  // namespace cucascade::io
