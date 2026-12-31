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

# Resolves NVIDIA/stdexec v0.11.0 for cucascade_io_thirdparty (single source
# shared by cuCascade public io headers and the private KvikIO build).
#
# Mode A (pre-installed): uses find_package(stdexec 0.11.0 EXACT CONFIG). Mode B
# (bundled): downloads & verifies the pinned v0.11.0 tarball (offline- safe on
# reconfigure when the verified archive is already present), extracts cleanly,
# generates stdexec_version_config.hpp, attaches usage requirements directly
# onto cucascade_io_thirdparty, and installs headers + LICENSE.txt.

set(_cucascade_stdexec_version "0.11.0")
set(_cucascade_stdexec_url
    "https://github.com/NVIDIA/stdexec/archive/refs/tags/v${_cucascade_stdexec_version}.tar.gz"
)
set(_cucascade_stdexec_sha256
    "6dbc47da4cbc0ca50bbcf6812eb63a195de298f5091ffbc55d30074d81ee91a4")

# Reset internal outputs every configure.
set(CUCASCADE_STDEXEC_EXTERNAL OFF)
set(CUCASCADE_STDEXEC_SOURCE_DIR "")
set(CUCASCADE_STDEXEC_CONFIG_DIR "")
set(CUCASCADE_STDEXEC_ORIGIN_ID "")

function(_cucascade_verify_stdexec_version_header header_path expected_major
         expected_minor expected_patch)
  if(NOT EXISTS "${header_path}")
    message(
      FATAL_ERROR "cucascade-io: missing stdexec version header: ${header_path}"
    )
  endif()
  file(READ "${header_path}" _hdr_content)
  if(NOT _hdr_content MATCHES
     "#define[ \t]+STDEXEC_VERSION_MAJOR[ \t]+${expected_major}(\n|\r|$)"
     OR NOT _hdr_content MATCHES
        "#define[ \t]+STDEXEC_VERSION_MINOR[ \t]+${expected_minor}(\n|\r|$)"
     OR NOT _hdr_content MATCHES
        "#define[ \t]+STDEXEC_VERSION_PATCH[ \t]+${expected_patch}(\n|\r|$)")
    message(
      FATAL_ERROR
        "cucascade-io: ${header_path} does not match required stdexec ${_cucascade_stdexec_version}"
    )
  endif()
endfunction()

function(_cucascade_check_external_stdexec_target target_name)
  if(NOT TARGET "${target_name}")
    message(
      FATAL_ERROR
        "cucascade-io: stdexec package did not define required target ${target_name}"
    )
  endif()

  get_target_property(_inc_dirs "${target_name}" INTERFACE_INCLUDE_DIRECTORIES)
  if(NOT _inc_dirs)
    message(
      FATAL_ERROR
        "cucascade-io: ${target_name} has empty INTERFACE_INCLUDE_DIRECTORIES; cannot verify stdexec origin"
    )
  endif()

  set(_stdexec_include "")
  foreach(_raw_dir IN LISTS _inc_dirs)
    # Strip $<BUILD_INTERFACE:...> / $<INSTALL_INTERFACE:...> wrappers if any.
    string(REGEX REPLACE "^\\$<BUILD_INTERFACE:(.*)>$" "\\1" _dir "${_raw_dir}")
    string(REGEX REPLACE "^\\$<INSTALL_INTERFACE:(.*)>$" "\\1" _dir "${_dir}")
    if(EXISTS "${_dir}/stdexec" OR EXISTS "${_dir}/stdexec_version_config.hpp")
      file(REAL_PATH "${_dir}" _origin)
      if(NOT EXISTS "${_origin}/stdexec/execution.hpp"
         OR NOT EXISTS "${_origin}/stdexec_version_config.hpp"
         OR (_stdexec_include AND NOT _stdexec_include STREQUAL _origin))
        message(
          FATAL_ERROR
            "cucascade-io: mixed or incomplete stdexec include roots: ${_inc_dirs}"
        )
      endif()
      set(_stdexec_include "${_origin}")
    endif()
  endforeach()
  if(NOT _stdexec_include)
    message(
      FATAL_ERROR "cucascade-io: no verifiable stdexec headers in ${_inc_dirs}")
  endif()
  _cucascade_verify_stdexec_version_header(
    "${_stdexec_include}/stdexec_version_config.hpp" 0 11 0)

  # An imported target can already exist when the parent redirects stdexec_DIR.
  # Require both consumers to resolve to the same installation.
  file(REAL_PATH "${stdexec_DIR}" _config)
  cmake_path(GET _stdexec_include PARENT_PATH _prefix)
  cmake_path(IS_PREFIX _prefix "${_config}" NORMALIZE _under_prefix)
  if(NOT _under_prefix)
    message(
      FATAL_ERROR
        "cucascade-io: target headers ${_stdexec_include} conflict with stdexec_DIR=${_config}"
    )
  endif()
  if(stdexec_ROOT)
    file(REAL_PATH "${stdexec_ROOT}" _root)
    cmake_path(IS_PREFIX _root "${_config}" NORMALIZE _under_root)
    if(NOT _under_root)
      message(
        FATAL_ERROR
          "cucascade-io: stdexec_ROOT=${_root} conflicts with ${_config}")
    endif()
  endif()

  # Guard against unguarded GNU-only flags leaking into CUDA translation units.
  get_target_property(_opts "${target_name}" INTERFACE_COMPILE_OPTIONS)
  if(_opts)
    string(REGEX REPLACE "\\$<\\$<COMPILE_LANG(UAGE|_AND_ID):CXX[^>]*>:[^>]*>"
                         "" _unguarded_opts "${_opts}")
    if(_unguarded_opts MATCHES "-f(coroutines|concepts-diagnostics-depth)")
      message(
        FATAL_ERROR
          "cucascade-io: external ${target_name} propagates unguarded CXX flag in '${_opts}' that would leak to CUDA compilers"
      )
    endif()
  endif()
endfunction()

# Detect pre-existing conflicting STDEXEC::stdexec targets before our lookup.
set(_cucascade_preexisting_stdexec FALSE)
if(TARGET STDEXEC::stdexec)
  set(_cucascade_preexisting_stdexec TRUE)
  if(NOT DEFINED stdexec_VERSION
     OR NOT stdexec_VERSION VERSION_EQUAL "${_cucascade_stdexec_version}"
     OR NOT DEFINED stdexec_DIR
     OR NOT EXISTS "${stdexec_DIR}/stdexec-config.cmake")
    message(
      FATAL_ERROR
        "cucascade-io: pre-existing target STDEXEC::stdexec has unknown origin or version (stdexec_VERSION='${stdexec_VERSION}', stdexec_DIR='${stdexec_DIR}'); expected verified stdexec ${_cucascade_stdexec_version}"
    )
  endif()
  _cucascade_check_external_stdexec_target(STDEXEC::stdexec)
  file(REAL_PATH "${stdexec_DIR}" _cucascade_stdexec_real_dir)
  set(CUCASCADE_STDEXEC_EXTERNAL ON)
  set(CUCASCADE_STDEXEC_CONFIG_DIR "${_cucascade_stdexec_real_dir}")
  set(CUCASCADE_STDEXEC_ORIGIN_ID "external:${_cucascade_stdexec_real_dir}")
endif()

if(NOT _cucascade_preexisting_stdexec)
  set(_cucascade_explicit_stdexec_hint FALSE)
  if((DEFINED stdexec_DIR
      AND NOT "${stdexec_DIR}" STREQUAL ""
      AND NOT "${stdexec_DIR}" STREQUAL "stdexec_DIR-NOTFOUND")
     OR (DEFINED stdexec_ROOT AND NOT "${stdexec_ROOT}" STREQUAL ""))
    set(_cucascade_explicit_stdexec_hint TRUE)
  endif()

  # find_package may silently replace an incompatible stdexec_DIR with a
  # different package from CMAKE_PREFIX_PATH. Verify the original request.
  set(_requested_config "")
  if(stdexec_DIR)
    file(REAL_PATH "${stdexec_DIR}" _requested_config)
  endif()
  find_package(stdexec ${_cucascade_stdexec_version} EXACT QUIET CONFIG)

  if(stdexec_FOUND)
    if(NOT stdexec_VERSION VERSION_EQUAL "${_cucascade_stdexec_version}")
      message(
        FATAL_ERROR
          "cucascade-io: found stdexec ${stdexec_VERSION}, but exact ${_cucascade_stdexec_version} is required"
      )
    endif()
    _cucascade_check_external_stdexec_target(STDEXEC::stdexec)
    file(REAL_PATH "${stdexec_DIR}" _cucascade_stdexec_real_dir)
    if(_requested_config AND NOT _requested_config STREQUAL
                             _cucascade_stdexec_real_dir)
      message(
        FATAL_ERROR
          "cucascade-io: explicit stdexec hint conflicts with ${_cucascade_stdexec_real_dir}"
      )
    endif()
    set(CUCASCADE_STDEXEC_EXTERNAL ON)
    set(CUCASCADE_STDEXEC_CONFIG_DIR "${_cucascade_stdexec_real_dir}")
    set(CUCASCADE_STDEXEC_ORIGIN_ID "external:${_cucascade_stdexec_real_dir}")
  elseif(_cucascade_explicit_stdexec_hint)
    message(
      FATAL_ERROR
        "cucascade-io: explicit stdexec_DIR='${stdexec_DIR}' / stdexec_ROOT='${stdexec_ROOT}' did not provide exact stdexec ${_cucascade_stdexec_version} CONFIG package"
    )
  endif()
endif()

if(CUCASCADE_STDEXEC_EXTERNAL)
  message(
    STATUS
      "cucascade-io: using pre-installed stdexec ${_cucascade_stdexec_version} (Mode A, ${CUCASCADE_STDEXEC_CONFIG_DIR})"
  )
  target_link_libraries(cucascade_io_thirdparty INTERFACE STDEXEC::stdexec)
else()
  # Mode B: bundled pinned v0.11.0 tarball with offline reconfigure support and
  # full archive/extraction integrity verification.
  set(_cucascade_stdexec_deps_dir "${CMAKE_BINARY_DIR}/_deps")
  set(_cucascade_stdexec_archive
      "${_cucascade_stdexec_deps_dir}/stdexec-v${_cucascade_stdexec_version}.tar.gz"
  )
  string(RANDOM LENGTH 16 _extraction_id)
  set(_cucascade_stdexec_extract_root
      "${CMAKE_BINARY_DIR}/CMakeFiles/cucascade-stdexec-${_extraction_id}")
  set(_cucascade_stdexec_src_dir "${_cucascade_stdexec_deps_dir}/stdexec-src")
  set(_cucascade_stdexec_stamp
      "${_cucascade_stdexec_deps_dir}/stdexec-v${_cucascade_stdexec_version}.manifest"
  )
  set(_cucascade_stdexec_gen_dir "${CMAKE_BINARY_DIR}/stdexec/include")

  file(MAKE_DIRECTORY "${_cucascade_stdexec_deps_dir}")

  if(EXISTS "${_cucascade_stdexec_archive}")
    file(SHA256 "${_cucascade_stdexec_archive}" _actual_sha256)
    if(NOT _actual_sha256 STREQUAL "${_cucascade_stdexec_sha256}")
      message(
        FATAL_ERROR
          "cucascade-io: corrupted bundled stdexec archive ${_cucascade_stdexec_archive}: expected SHA256 ${_cucascade_stdexec_sha256}, got ${_actual_sha256}"
      )
    endif()
  else()
    message(
      STATUS
        "cucascade-io: downloading stdexec v${_cucascade_stdexec_version} tarball (Mode B)"
    )
    file(
      DOWNLOAD "${_cucascade_stdexec_url}" "${_cucascade_stdexec_archive}"
      EXPECTED_HASH "SHA256=${_cucascade_stdexec_sha256}"
      STATUS _dl_status)
    list(GET _dl_status 0 _dl_code)
    list(GET _dl_status 1 _dl_msg)
    if(NOT _dl_code EQUAL 0)
      file(REMOVE "${_cucascade_stdexec_archive}")
      message(
        FATAL_ERROR
          "cucascade-io: failed to download stdexec v${_cucascade_stdexec_version}: ${_dl_msg}"
      )
    endif()
  endif()

  # Compare with the authenticated archive, never with a mutable list of
  # filenames. Do not remove or overwrite a parent project's FetchContent tree.
  if(EXISTS "${_cucascade_stdexec_src_dir}" AND NOT EXISTS
                                                "${_cucascade_stdexec_stamp}")
    message(
      FATAL_ERROR
        "cucascade-io: cannot claim existing ${_cucascade_stdexec_src_dir}")
  endif()
  file(ARCHIVE_EXTRACT INPUT "${_cucascade_stdexec_archive}" DESTINATION
       "${_cucascade_stdexec_extract_root}")
  set(_pristine
      "${_cucascade_stdexec_extract_root}/stdexec-${_cucascade_stdexec_version}"
  )
  if(NOT EXISTS "${_cucascade_stdexec_src_dir}")
    file(RENAME "${_pristine}" "${_cucascade_stdexec_src_dir}")
  else()
    foreach(_tree IN ITEMS _pristine _cucascade_stdexec_src_dir)
      file(
        GLOB_RECURSE ${_tree}_files
        RELATIVE "${${_tree}}"
        "${${_tree}}/include/*")
    endforeach()
    list(APPEND _pristine_files "LICENSE.txt")
    foreach(_file IN LISTS _cucascade_stdexec_src_dir_files)
      if(NOT _file IN_LIST _pristine_files)
        message(
          FATAL_ERROR
            "cucascade-io: unexpected bundled stdexec header: ${_file}")
      endif()
    endforeach()
    foreach(_file IN LISTS _pristine_files)
      set(_installed "${_cucascade_stdexec_src_dir}/${_file}")
      if(NOT EXISTS "${_installed}")
        get_filename_component(_parent "${_installed}" DIRECTORY)
        file(MAKE_DIRECTORY "${_parent}")
        file(COPY_FILE "${_pristine}/${_file}" "${_installed}")
      endif()
      file(SHA256 "${_pristine}/${_file}" _expected)
      file(SHA256 "${_installed}" _actual)
      if(NOT _actual STREQUAL _expected)
        message(
          FATAL_ERROR
            "cucascade-io: modified bundled stdexec file: ${_installed}")
      endif()
    endforeach()
  endif()
  file(REMOVE_RECURSE "${_cucascade_stdexec_extract_root}")
  file(WRITE "${_cucascade_stdexec_stamp}"
       "SHA256=${_cucascade_stdexec_sha256}\n")

  # Generate stdexec_version_config.hpp matching KvikIO's rapids_cmake layout.
  file(MAKE_DIRECTORY "${_cucascade_stdexec_gen_dir}")
  set(_cucascade_stdexec_ver_hdr
      "${_cucascade_stdexec_gen_dir}/stdexec_version_config.hpp")
  file(
    WRITE "${_cucascade_stdexec_ver_hdr}"
    "/*\n"
    " * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.\n"
    " * SPDX-License-Identifier: Apache-2.0\n"
    " */\n"
    "#pragma once\n"
    "\n"
    "#define STDEXEC_VERSION_MAJOR 0\n"
    "#define STDEXEC_VERSION_MINOR 11\n"
    "#define STDEXEC_VERSION_PATCH 0\n"
    "\n"
    "#ifndef STDEXEC_VERSION\n"
    "#define STDEXEC_VERSION \"0.11.0\"\n"
    "#endif\n"
    "\n"
    "#ifndef STDEXEC_VERSION_GT\n"
    "#define STDEXEC_VERSION_GT(maj, min, pat) \\\n"
    "  ((STDEXEC_VERSION_MAJOR > (maj)) || \\\n"
    "   ((STDEXEC_VERSION_MAJOR == (maj)) && \\\n"
    "    ((STDEXEC_VERSION_MINOR > (min)) || \\\n"
    "     ((STDEXEC_VERSION_MINOR == (min)) && (STDEXEC_VERSION_PATCH > (pat))))))\n"
    "#endif\n"
    "\n"
    "#ifndef STDEXEC_VERSION_LT\n"
    "#define STDEXEC_VERSION_LT(maj, min, pat) \\\n"
    "  ((STDEXEC_VERSION_MAJOR < (maj)) || \\\n"
    "   ((STDEXEC_VERSION_MAJOR == (maj)) && \\\n"
    "    ((STDEXEC_VERSION_MINOR < (min)) || \\\n"
    "     ((STDEXEC_VERSION_MINOR == (min)) && (STDEXEC_VERSION_PATCH < (pat))))))\n"
    "#endif\n"
    "\n"
    "#ifndef STDEXEC_VERSION_EQ\n"
    "#define STDEXEC_VERSION_EQ(maj, min, pat) \\\n"
    "  ((STDEXEC_VERSION_MAJOR == (maj)) && \\\n"
    "   (STDEXEC_VERSION_MINOR == (min)) && \\\n"
    "   (STDEXEC_VERSION_PATCH == (pat)))\n"
    "#endif\n")

  file(REAL_PATH "${_cucascade_stdexec_src_dir}" _cucascade_stdexec_real_src)
  set(CUCASCADE_STDEXEC_EXTERNAL OFF)
  set(CUCASCADE_STDEXEC_SOURCE_DIR "${_cucascade_stdexec_real_src}")
  set(CUCASCADE_STDEXEC_ORIGIN_ID
      "bundled:${_cucascade_stdexec_real_src}:${_cucascade_stdexec_sha256}")

  message(
    STATUS
      "cucascade-io: using bundled stdexec ${_cucascade_stdexec_version} (Mode B, ${CUCASCADE_STDEXEC_SOURCE_DIR})"
  )

  target_include_directories(
    cucascade_io_thirdparty SYSTEM
    INTERFACE
      "$<$<COMPILE_LANGUAGE:CXX>:$<BUILD_INTERFACE:${CUCASCADE_STDEXEC_SOURCE_DIR}/include>>"
      "$<$<COMPILE_LANGUAGE:CXX>:$<BUILD_INTERFACE:${_cucascade_stdexec_gen_dir}>>"
      "$<$<COMPILE_LANGUAGE:CXX>:$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>>"
  )
  target_link_libraries(cucascade_io_thirdparty INTERFACE Threads::Threads)
  target_compile_features(cucascade_io_thirdparty INTERFACE cxx_std_20)
  target_compile_options(
    cucascade_io_thirdparty
    INTERFACE
      "$<$<COMPILE_LANG_AND_ID:CXX,GNU>:-fcoroutines>"
      "$<$<COMPILE_LANG_AND_ID:CXX,GNU>:-fconcepts-diagnostics-depth=10>")

  install(DIRECTORY "${CUCASCADE_STDEXEC_SOURCE_DIR}/include/stdexec"
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  install(
    DIRECTORY "${CUCASCADE_STDEXEC_SOURCE_DIR}/include/exec"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    PATTERN "asio" EXCLUDE)
  install(FILES "${_cucascade_stdexec_ver_hdr}"
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  install(FILES "${CUCASCADE_STDEXEC_SOURCE_DIR}/LICENSE.txt"
          DESTINATION "${CMAKE_INSTALL_DOCDIR}/stdexec")
endif()

# Enforce single-origin stability across reconfigures in the same build dir.
if(DEFINED _CUCASCADE_STDEXEC_LOCKED_ORIGIN
   AND NOT "${_CUCASCADE_STDEXEC_LOCKED_ORIGIN}" STREQUAL ""
   AND NOT "${_CUCASCADE_STDEXEC_LOCKED_ORIGIN}" STREQUAL
       "${CUCASCADE_STDEXEC_ORIGIN_ID}")
  message(
    FATAL_ERROR
      "cucascade-io: stdexec origin changed from '${_CUCASCADE_STDEXEC_LOCKED_ORIGIN}' to '${CUCASCADE_STDEXEC_ORIGIN_ID}'. "
      "Switching between pre-installed (Mode A) and bundled (Mode B) or changing stdexec_DIR in an existing build directory is unsupported; configure in a fresh build directory."
  )
endif()

if(NOT DEFINED _CUCASCADE_STDEXEC_LOCKED_ORIGIN
   AND EXISTS "${CMAKE_BINARY_DIR}/kvikio-private-build/CMakeCache.txt")
  message(
    FATAL_ERROR
      "cucascade-io: existing kvikio-private-build cache predates stdexec origin locking; configure in a fresh build directory to avoid mixing stale stdexec headers."
  )
endif()

set(_CUCASCADE_STDEXEC_LOCKED_ORIGIN
    "${CUCASCADE_STDEXEC_ORIGIN_ID}"
    CACHE INTERNAL "Locked stdexec origin for reconfigure verification" FORCE)
