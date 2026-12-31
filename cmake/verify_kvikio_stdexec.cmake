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

# Build-time verification that the private KvikIO ExternalProject resolved the
# exact same stdexec v0.11.0 origin as cuCascade's cucascade_io_thirdparty.

if(NOT EXISTS "${KVIKIO_BUILD_DIR}/CMakeCache.txt")
  message(FATAL_ERROR "Missing KvikIO CMakeCache.txt in ${KVIKIO_BUILD_DIR}")
endif()

file(STRINGS "${KVIKIO_BUILD_DIR}/CMakeCache.txt" _cache_lines)

set(_kv_stdexec_dir "")
set(_kv_cpm_source "")
set(_kv_cpm_pkg_src "")
set(_kv_cpm_version "")

foreach(_line IN LISTS _cache_lines)
  if(_line MATCHES "^stdexec_DIR:[^=]*=(.*)$")
    set(_kv_stdexec_dir "${CMAKE_MATCH_1}")
  elseif(_line MATCHES "^CPM_stdexec_SOURCE:[^=]*=(.*)$")
    set(_kv_cpm_source "${CMAKE_MATCH_1}")
  elseif(_line MATCHES "^CPM_PACKAGE_stdexec_SOURCE_DIR:[^=]*=(.*)$")
    set(_kv_cpm_pkg_src "${CMAKE_MATCH_1}")
  elseif(_line MATCHES "^CPM_PACKAGE_stdexec_VERSION:[^=]*=(.*)$")
    set(_kv_cpm_version "${CMAKE_MATCH_1}")
  endif()
endforeach()

if(EXPECTED_EXTERNAL)
  if(NOT _kv_cpm_version STREQUAL "0.11.0")
    message(
      FATAL_ERROR
        "KvikIO private build resolved external stdexec version '${_kv_cpm_version}', expected '0.11.0'"
    )
  endif()
  if(NOT _kv_cpm_source STREQUAL "" OR NOT _kv_cpm_pkg_src STREQUAL "")
    message(
      FATAL_ERROR
        "KvikIO private build unexpectedly used source stdexec (CPM_stdexec_SOURCE='${_kv_cpm_source}', CPM_PACKAGE_stdexec_SOURCE_DIR='${_kv_cpm_pkg_src}') in Mode A"
    )
  endif()
  if(_kv_stdexec_dir STREQUAL "" OR _kv_stdexec_dir STREQUAL
                                    "stdexec_DIR-NOTFOUND")
    message(
      FATAL_ERROR
        "KvikIO private build did not resolve stdexec_DIR in Mode A (got '${_kv_stdexec_dir}')"
    )
  endif()
  file(REAL_PATH "${_kv_stdexec_dir}" _real_kv_dir)
  file(REAL_PATH "${EXPECTED_CONFIG_DIR}" _real_expected_dir)
  if(NOT _real_kv_dir STREQUAL _real_expected_dir)
    message(
      FATAL_ERROR
        "KvikIO private build stdexec_DIR mismatch: got '${_real_kv_dir}', expected '${_real_expected_dir}'"
    )
  endif()
else()
  if(NOT _kv_stdexec_dir STREQUAL "" AND NOT _kv_stdexec_dir STREQUAL
                                         "stdexec_DIR-NOTFOUND")
    message(
      FATAL_ERROR
        "KvikIO private build unexpectedly resolved external stdexec_DIR='${_kv_stdexec_dir}' in Mode B"
    )
  endif()
  if(_kv_cpm_source STREQUAL "" OR _kv_cpm_pkg_src STREQUAL "")
    message(
      FATAL_ERROR
        "KvikIO private build missing CPM stdexec source in Mode B (CPM_stdexec_SOURCE='${_kv_cpm_source}', CPM_PACKAGE_stdexec_SOURCE_DIR='${_kv_cpm_pkg_src}')"
    )
  endif()
  file(REAL_PATH "${_kv_cpm_source}" _real_kv_src)
  file(REAL_PATH "${_kv_cpm_pkg_src}" _real_kv_pkg_src)
  file(REAL_PATH "${EXPECTED_SOURCE_DIR}" _real_expected_src)
  if(NOT _real_kv_src STREQUAL _real_expected_src
     OR NOT _real_kv_pkg_src STREQUAL _real_expected_src)
    message(
      FATAL_ERROR
        "KvikIO private build stdexec source mismatch: CPM_stdexec_SOURCE='${_real_kv_src}', CPM_PACKAGE_stdexec_SOURCE_DIR='${_real_kv_pkg_src}', expected '${_real_expected_src}'"
    )
  endif()
  set(_kv_ver_hdr
      "${KVIKIO_BUILD_DIR}/stdexec/include/stdexec_version_config.hpp")
  if(NOT EXISTS "${_kv_ver_hdr}")
    message(FATAL_ERROR "KvikIO private build missing generated ${_kv_ver_hdr}")
  endif()
  file(READ "${_kv_ver_hdr}" _ver_content)
  if(NOT _ver_content MATCHES
     "#define[ \t]+STDEXEC_VERSION_MAJOR[ \t]+0(\n|\r|$)"
     OR NOT _ver_content MATCHES
        "#define[ \t]+STDEXEC_VERSION_MINOR[ \t]+11(\n|\r|$)"
     OR NOT _ver_content MATCHES
        "#define[ \t]+STDEXEC_VERSION_PATCH[ \t]+0(\n|\r|$)")
    message(
      FATAL_ERROR
        "KvikIO private build ${_kv_ver_hdr} does not match stdexec 0.11.0")
  endif()
endif()
