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

# KvikIO from the kvikio submodule, for the local and HTTP/S3 read-only io_uring
# contexts (src/io/detail/kvikio_adapter.cpp,
# src/io/uring/kvikio_local_ioctx.cpp, src/io/rest/kvikio_rest_ioctx.cpp). It is
# built in its own CMake project as a static library whose namespace is renamed
# at compile time, so it never meets the libkvikio.so that libcudf loads: the
# two copies share no symbol name, and no kvikio::kvikio target appears in this
# project for libcudf's or libcuvs's package configuration to collide with.
#
# Defines cucascade_kvikio, a link-only imported target, and
# CUCASCADE_KVIKIO_INCLUDE_DIR / CUCASCADE_KVIKIO_DEFINITION for the adapter
# sources that include KvikIO's headers.

include(ExternalProject)

if(NOT TARGET rapids_logger::rapids_logger)
  find_package(rapids_logger REQUIRED CONFIG)
endif()

set(CUCASCADE_KVIKIO_SOURCE_DIR
    "${PROJECT_SOURCE_DIR}/kvikio/cpp"
    CACHE PATH "Path to KvikIO cpp/ source tree")
if(NOT EXISTS "${CUCASCADE_KVIKIO_SOURCE_DIR}/CMakeLists.txt")
  message(
    FATAL_ERROR
      "CUCASCADE_ENABLE_KVIKIO needs the kvikio submodule: git submodule update --init kvikio"
  )
endif()

set(CUCASCADE_KVIKIO_DEFINITION "kvikio=cucascade_kvikio")
set(_kvikio_prefix "${CMAKE_BINARY_DIR}/kvikio-private")
set(CUCASCADE_KVIKIO_INCLUDE_DIR "${_kvikio_prefix}/include")
set(_kvikio_archive "${_kvikio_prefix}/lib/libkvikio.a")
set(CUCASCADE_KVIKIO_ARCHIVE
    "${_kvikio_archive}"
    CACHE INTERNAL "Path to private KvikIO static archive")
set(CUCASCADE_KVIKIO_HEADER_SENTINEL
    "${CUCASCADE_KVIKIO_INCLUDE_DIR}/kvikio/experimental/io_context.hpp")
set(CUCASCADE_KVIKIO_HTTP_HEADER_SENTINEL
    "${CUCASCADE_KVIKIO_INCLUDE_DIR}/kvikio/experimental/http_options.hpp")

if(CMAKE_BUILD_TYPE)
  set(_kvikio_build_type "${CMAKE_BUILD_TYPE}")
else()
  set(_kvikio_build_type Release)
endif()

string(REPLACE ";" "|" _kvikio_prefix_path "${CMAKE_PREFIX_PATH}")

set(_kvikio_stdexec_cmake_args)
if(CUCASCADE_STDEXEC_EXTERNAL)
  list(APPEND _kvikio_stdexec_cmake_args
       "-Dstdexec_DIR=${CUCASCADE_STDEXEC_CONFIG_DIR}" "-UCPM_stdexec_SOURCE")
else()
  list(APPEND _kvikio_stdexec_cmake_args
       "-DCPM_stdexec_SOURCE=${CUCASCADE_STDEXEC_SOURCE_DIR}"
       "-Dstdexec_DIR=stdexec_DIR-NOTFOUND")
endif()

ExternalProject_Add(
  cucascade_kvikio_build
  SOURCE_DIR "${CUCASCADE_KVIKIO_SOURCE_DIR}"
  BINARY_DIR "${CMAKE_BINARY_DIR}/kvikio-private-build"
  INSTALL_DIR "${_kvikio_prefix}"
  BUILD_ALWAYS ON
  LIST_SEPARATOR "|"
  CMAKE_ARGS
    -DCMAKE_BUILD_TYPE=${_kvikio_build_type}
    -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
    -DCMAKE_INSTALL_LIBDIR=lib
    "-DCMAKE_PREFIX_PATH=${_kvikio_prefix_path}"
    -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
    "-DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS} -D${CUCASCADE_KVIKIO_DEFINITION}"
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DBUILD_SHARED_LIBS=OFF
    -DKvikIO_BUILD_TESTS=OFF
    -DKvikIO_BUILD_BENCHMARKS=OFF
    -DKvikIO_BUILD_EXAMPLES=OFF
    -DKvikIO_BUILD_NSYS_PLUGIN=OFF
    -DKvikIO_REMOTE_SUPPORT=OFF
    -DKvikIO_IO_URING_SUPPORT=ON
    -DKvikIO_IO_URING_HTTP_SUPPORT=ON
    ${_kvikio_stdexec_cmake_args}
    INSTALL_BYPRODUCTS
    "${_kvikio_archive}"
    "${CUCASCADE_KVIKIO_HEADER_SENTINEL}"
    "${CUCASCADE_KVIKIO_HTTP_HEADER_SENTINEL}"
  USES_TERMINAL_CONFIGURE ON
  USES_TERMINAL_BUILD ON)

ExternalProject_Add_Step(
  cucascade_kvikio_build verify_stdexec_origin
  DEPENDEES configure
  DEPENDERS build
  ALWAYS ON
  COMMAND
    ${CMAKE_COMMAND}
    "-DKVIKIO_BUILD_DIR=${CMAKE_BINARY_DIR}/kvikio-private-build"
    "-DEXPECTED_EXTERNAL=${CUCASCADE_STDEXEC_EXTERNAL}"
    "-DEXPECTED_CONFIG_DIR=${CUCASCADE_STDEXEC_CONFIG_DIR}"
    "-DEXPECTED_SOURCE_DIR=${CUCASCADE_STDEXEC_SOURCE_DIR}" -P
    "${PROJECT_SOURCE_DIR}/cmake/verify_kvikio_stdexec.cmake")

# The imported target's include directory must exist at configure time.
file(MAKE_DIRECTORY "${CUCASCADE_KVIKIO_INCLUDE_DIR}")

add_library(cucascade_kvikio STATIC IMPORTED GLOBAL)
set_target_properties(
  cucascade_kvikio
  PROPERTIES
    IMPORTED_LOCATION "${_kvikio_archive}"
    INTERFACE_LINK_LIBRARIES
    "PkgConfig::LIBURING;OpenSSL::SSL;OpenSSL::Crypto;rapids_logger::rapids_logger;Threads::Threads;${CMAKE_DL_LIBS}"
)
add_dependencies(cucascade_kvikio cucascade_kvikio_build)
