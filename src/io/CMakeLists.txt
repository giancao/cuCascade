# =============================================================================
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

target_sources(
  cucascade_io_objects
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/uri_parser.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/io_context.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/datasource_factory.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/object_identity.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/detail/local_descriptor.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/advising_reader.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/column_admission.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/scan_cache.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/config.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/object_store_lister.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/reactor_placement.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/rest_ioctx.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/rest_reactor.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/shared_services.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/s3rdma/s3rdma_ioctx.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/uring/uring_ioctx.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/uring/uring_reactor.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/s3/sigv4.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/s3/sigv4_authorizer.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/s3/list_parser.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cache/types.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cache/metadata_store.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cache/fs_cache.cpp)

# Modules of the io_uring REST transport.  Each fragment adds its own sources to
# cucascade_io_objects.
target_sources(cucascade_io_objects
               PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/rest/errc.cpp)
include(${CMAKE_CURRENT_SOURCE_DIR}/tls/sources.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/rest/http/sources.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/rest/net/sources.cmake)

# Local and HTTP/S3 read-only io_uring contexts through KvikIO: the only sources
# that include KvikIO's headers, with the private copy's namespace (see
# cmake/kvikio_private.cmake).
if(CUCASCADE_ENABLE_KVIKIO)
  set(_cucascade_kvikio_sources
      ${CMAKE_CURRENT_SOURCE_DIR}/detail/kvikio_adapter.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/uring/kvikio_local_ioctx.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/rest/kvikio_rest_ioctx.cpp)
  target_sources(cucascade_io_objects PRIVATE ${_cucascade_kvikio_sources})
  set_source_files_properties(
    ${_cucascade_kvikio_sources} TARGET_DIRECTORY cucascade_io_objects
    PROPERTIES
      COMPILE_DEFINITIONS "${CUCASCADE_KVIKIO_DEFINITION}"
      OBJECT_DEPENDS
      "${CUCASCADE_KVIKIO_HEADER_SENTINEL};${CUCASCADE_KVIKIO_HTTP_HEADER_SENTINEL}"
  )
  # BEFORE: KvikIO's (and its stdexec's) headers, ahead of the environment's
  # include/kvikio, which libcudf's KvikIO installed. No other source of this
  # target includes from it.
  target_include_directories(cucascade_io_objects SYSTEM BEFORE
                             PRIVATE "${CUCASCADE_KVIKIO_INCLUDE_DIR}")
endif()

# Sources include src-private headers (io/detail/..., the transport modules'
# headers) from src/.
target_include_directories(cucascade_io_objects
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)

# The cuFile / GDS reactor loads libcufile at run time; building it needs only
# cufile.h (see CUCASCADE_CUFILE_INCLUDE_DIR in the top-level CMakeLists.txt).
if(CUCASCADE_CUFILE_INCLUDE_DIR)
  target_sources(
    cucascade_io_objects
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cufile/cufile_api.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/cufile/cufile_ioctx.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/cufile/cufile_reactor.cpp)
endif()
