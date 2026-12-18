################################################################################
##
## Copyright (c) 2018-2026 Advanced Micro Devices, Inc. All rights reserved.
##
## MIT LICENSE:
## Permission is hereby granted, free of charge, to any person obtaining a copy of
## this software and associated documentation files (the "Software"), to deal in
## the Software without restriction, including without limitation the rights to
## use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
## of the Software, and to permit persons to whom the Software is furnished to do
## so, subject to the following conditions:
##
## The above copyright notice and this permission notice shall be included in all
## copies or substantial portions of the Software.
##
## THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
## IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
## FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
## AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
## LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
## OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
## SOFTWARE.
##
################################################################################

cmake_minimum_required ( VERSION 3.5.0 )
# Prefer RUNPATH (DT_RUNPATH); do not embed $ORIGIN here — CMAKE_BUILD_RPATH / CMAKE_INSTALL_RPATH below are the single source of truth.
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-Wl,--enable-new-dtags" CACHE STRING "Shared linker flags")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-Wl,--enable-new-dtags" CACHE STRING "Executable linker flags")

set( COMP_TYPE "applications" )
set( BUILD_ENABLE_LINTIAN_OVERRIDES ON CACHE BOOL "Enable/Disable Lintian Overrides" )
set( BUILD_DEBIAN_PKGING_FLAG ON CACHE BOOL "Internal Status Flag to indicate Debian Packaging Build" )
project ("rocm-validation-suite"
          VERSION 1.8.0)

# Default libdir to "lib", this skips GNUInstallDirs from trying to take a guess if it's unset:
set(CMAKE_INSTALL_LIBDIR "lib" CACHE STRING "Library install directory")

#including GNUInstall Dir definitions.
include( GNUInstallDirs )

# Set C++ standard as version 20
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if ( ${CMAKE_BINARY_DIR} STREQUAL ${CMAKE_CURRENT_SOURCE_DIR})
  message(FATAL "In-source build is not allowed")
endif ()
enable_testing()
# When ON, link rocm-core: getROCmInstallPath for the ROCm install path, and
# getROCmVersion (rocm_version.h) for the YAML system-overview ROCm string — no
# .info file read for that path. When OFF, use ROCM_PATH and the version file
# under that prefix only.
option(FETCH_ROCMPATH_FROM_ROCMCORE
        "Use rocm-core C API for ROCm path and YAML system-overview ROCm version" OFF)

# Prerequisite - Check if rocblas was already installed
find_package (rocblas)
if(rocblas_FOUND)
  message(STATUS "rocblas found")
  message(STATUS "rocblas Version: ${rocblas_VERSION}")
  set(RVS_ROCBLAS_VERSION ${rocblas_VERSION} )
  set(RVS_ROCBLAS_VERSION_MAJ ${rocblas_VERSION_MAJOR} )
  set(RVS_ROCBLAS_VERSION_MIN ${rocblas_VERSION_MINOR} )
  set(RVS_ROCBLAS_VERSION_PAT ${rocblas_VERSION_PATCH} )
  set(ROCBLAS_INC_DIR ${rocblas_INCLUDE_DIR} )
  get_filename_component(ROCBLAS_LIB_DIR "${ROCBLAS_INC_DIR}/../lib" ABSOLUTE)

  if( (RVS_ROCBLAS_VERSION_MAJ GREATER 999) OR (RVS_ROCBLAS_VERSION_MIN GREATER 999) OR (RVS_ROCBLAS_VERSION_PAT GREATER 999) )
    message(FATAL_ERROR "RVS rocblas: Too big ROCBLAS version number(s)" )
  else() #if Valid ROCBLAS Version flags
    math(EXPR RVS_ROCBLAS_VERSION_FLAT  "(${RVS_ROCBLAS_VERSION_MAJ}*1000000+${RVS_ROCBLAS_VERSION_MIN}*1000+${RVS_ROCBLAS_VERSION_PAT})" )
    message( STATUS "rocblas: Version string ${RVS_ROCBLAS_VERSION_FLAT} For Version Check" )
    if(RVS_ROCBLAS_VERSION_FLAT LESS 2044000)
	set(ROCBLAS_MODULE_NM_PREFIX "")
	message( STATUS "ROCBLAS PRE-REORG VERSION: ${RVS_ROCBLAS_VERSION_FLAT}" )
    else() #If Reorg Version
	set(ROCBLAS_MODULE_NM_PREFIX "rocblas/")
	message( STATUS "ROCBLAS REORG VERSION: ${RVS_ROCBLAS_VERSION_FLAT}" )
    endif() #ROCBLAS Version check reorg or not
  endif() #ROCBLAS Valid Version flag check
else() #If ROCBLAS not found
  message(FATAL_ERROR "rocblas not found !!! Install rocblas to proceed ...")
endif(rocblas_FOUND)

find_package (hipblaslt)
if(hipblaslt_FOUND)
  message(STATUS "hipblaslt found")
  set(HIPBLASLT_INC_DIR ${hipblaslt_INCLUDE_DIR} )
  get_filename_component(HIPBLASLT_LIB_DIR "${HIPBLASLT_INC_DIR}/../lib" ABSOLUTE)
else() #If HIPBLASLT not found
  message(FATAL_ERROR "hipblaslt not found !!! Install hipblaslt to proceed ...")
endif(hipblaslt_FOUND)

find_package (hsa-runtime64)
if(hsa-runtime64_FOUND)
  message(STATUS "hsa-runtime64 found")
  get_target_property(HSA_INC_DIR hsa-runtime64::hsa-runtime64 INTERFACE_INCLUDE_DIRECTORIES)
  get_filename_component(HSA_PATH "${HSA_INC_DIR}/.." ABSOLUTE)
  get_filename_component(HSA_LIB_DIR "${HSA_PATH}/lib" ABSOLUTE)
  set(ROCR_INC_DIR ${HSA_INC_DIR})
  set(ROCR_LIB_DIR ${HSA_LIB_DIR})
else() #If HSA not found
  message(FATAL_ERROR "hsa not found !!! Install hsa to proceed ...")
endif(hsa-runtime64_FOUND)

find_package (hip)
if(hip_FOUND)
  set(HIP_INC_DIR ${hip_INCLUDE_DIR})
  set(HIP_LIB_DIR ${hip_LIB_INSTALL_DIR})
else() #If HIP not found
  message(FATAL_ERROR "hip not found !!! Install hip to proceed ...")
endif(hip_FOUND)

find_package (amd_smi)
if(amd_smi_FOUND)
  message(STATUS "amd_smi found")
  set(AMD_SMI_INC_DIR ${amd_smi_INCLUDE_DIR} )
  set(AMD_SMI_LIB_DIR ${amd_smi_LIB_DIR} )
else() #If AMD_SMI not found
  message(FATAL_ERROR "amd-smi not found !!! Install amd-smi to proceed ...")
endif(amd_smi_FOUND)

find_package (hiprand)
if(hiprand_FOUND)
  message(STATUS "hiprand found")
  set(HIPRAND_INC_DIR ${hiprand_INCLUDE_DIR} )
  get_filename_component(HIPRAND_LIB_DIR "${hiprand_INCLUDE_DIR}/../lib" ABSOLUTE)
else() #If HIPRAND not found
  message(FATAL_ERROR "hiprand not found !!! Install hiprand to proceed ...")
endif(hiprand_FOUND)

find_package (rocrand)
if(rocrand_FOUND)
  message(STATUS "rocrand found")
  set(ROCRAND_INC_DIR ${rocrand_INCLUDE_DIR} )
  get_filename_component(ROCRAND_LIB_DIR "${rocrand_INCLUDE_DIR}/../lib" ABSOLUTE)
else() #If ROCRAND not found
  message(FATAL_ERROR "rocrand not found !!! Install rocrand to proceed ...")
endif(rocrand_FOUND)

find_package(hipblas-common)
if(hipblas-common_FOUND)
  message(STATUS "hipblas-common found")
else() #If hipblas-common not found
  message(FATAL_ERROR "hipblas-common not found !!! Install hipblas-common to proceed ...")
endif(hipblas-common_FOUND)

# ROCm major version for package naming and install paths (per RFC0012)
set(ROCM_MAJOR_VERSION "0" CACHE STRING "ROCm major version (e.g. 7 for ROCm 7.x)")

# Auto-compute patch version: count commits since last v<major>.<minor>.* tag
find_program(GIT_EXECUTABLE git)
if(GIT_EXECUTABLE)
    # When cmake runs under sudo (e.g. Ubuntu CI), git refuses to operate in a
    # directory owned by a different user. Mark the source dir as safe.
    execute_process(
        COMMAND ${GIT_EXECUTABLE} config --global --get-all safe.directory
        OUTPUT_VARIABLE _SAFE_DIRS
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    string(FIND "${_SAFE_DIRS}" "${CMAKE_SOURCE_DIR}" _SAFE_DIR_IDX)
    if(_SAFE_DIR_IDX EQUAL -1)
        execute_process(
            COMMAND ${GIT_EXECUTABLE} config --global --add safe.directory "${CMAKE_SOURCE_DIR}"
            ERROR_QUIET
        )
    endif()
    set(_TAG_PATTERN "v${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}.*")
    execute_process(
        COMMAND ${GIT_EXECUTABLE} describe --tags --match "${_TAG_PATTERN}" --long
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE _GIT_DESCRIBE_OUTPUT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _GIT_DESCRIBE_RESULT
        ERROR_QUIET
    )
    if(_GIT_DESCRIBE_RESULT EQUAL 0)
        string(REGEX MATCH "-([0-9]+)-g[0-9a-f]+$" _MATCH "${_GIT_DESCRIBE_OUTPUT}")
        set(RVS_PATCH_FROM_TAG "${CMAKE_MATCH_1}")
        message(STATUS "RVS patch from tag: ${RVS_PATCH_FROM_TAG} (${_GIT_DESCRIBE_OUTPUT})")
    else()
        set(RVS_PATCH_FROM_TAG "0")
        message(STATUS "No matching v${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}.* tag found, patch defaults to 0")
    endif()
else()
    set(RVS_PATCH_FROM_TAG "0")
    message(STATUS "git not found, patch version defaults to 0")
endif()

# Making ROCM_PATH, CMAKE_INSTALL_PREFIX, CPACK_PACKAGING_INSTALL_PREFIX as CACHE
# variables since we will pass them as cmake params appropriately, and 
# all find_packages relevant to this build will be in ROCM path hence appending it to CMAKE_PREFIX_PATH 
set(ROCM_PATH "/opt/rocm" CACHE PATH "ROCM install path")
set(CMAKE_INSTALL_PREFIX "/opt/rocm/extras-${ROCM_MAJOR_VERSION}" CACHE PATH "CMAKE installation directory")
set(CPACK_PACKAGING_INSTALL_PREFIX "/opt/rocm/extras-${ROCM_MAJOR_VERSION}" CACHE PATH "Prefix used in built packages")
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")

# RPATH (build tree + install): canonical list in cmake_modules/RVSPackagedRpath.cmake.
# Packaged DEB/RPM/TGZ artifacts are normalized again via CPACK_PRE_BUILD_SCRIPTS.
set(CMAKE_SKIP_RPATH FALSE CACHE BOOL "Skip RPATH for build targets")
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE CACHE BOOL "Append link paths to install RPATH")
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake_modules/RVSPackagedRpath.cmake)
rvs_get_packaged_rpath_list(_RVS_INSTALL_RPATH)
set(CMAKE_INSTALL_RPATH "${_RVS_INSTALL_RPATH}"
  CACHE STRING "RPATH for installed RVS binaries and modules")
set(CMAKE_BUILD_RPATH "${CMAKE_INSTALL_RPATH}")

# CI (GitHub Actions): GITHUB_ACTIONS flags below need CMake 3.9+ / 3.16+ at configure time.
if("$ENV{GITHUB_ACTIONS}" STREQUAL "true")
  message(STATUS "RVS RPATH (GitHub Actions): CMake ${CMAKE_VERSION}")
  if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.9")
    set(CMAKE_SKIP_BUILD_RPATH TRUE CACHE BOOL "On GitHub Actions, skip CMake build-tree RPATH")
    message(STATUS "RVS RPATH (GitHub Actions): CMAKE_SKIP_BUILD_RPATH=${CMAKE_SKIP_BUILD_RPATH}")
  else()
    message(STATUS "RVS RPATH (GitHub Actions): CMAKE_SKIP_BUILD_RPATH not applied (need CMake 3.9+)")
  endif()
  if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.16")
    set(CMAKE_INSTALL_REMOVE_ENVIRONMENT_RPATH TRUE CACHE BOOL "On GitHub Actions, strip implicit link-dir RPATH on install")
    message(STATUS "RVS RPATH (GitHub Actions): CMAKE_INSTALL_REMOVE_ENVIRONMENT_RPATH=${CMAKE_INSTALL_REMOVE_ENVIRONMENT_RPATH}")
  else()
    message(STATUS "RVS RPATH (GitHub Actions): CMAKE_INSTALL_REMOVE_ENVIRONMENT_RPATH not applied (need CMake 3.16+)")
  endif()
endif()

# Compile-time default used by rvs_get_rocm_install_path_string() after
# getROCmInstallPath (if FETCH_*) and $ROCM_PATH env are considered.
add_definitions(-DROCM_PATH="${ROCM_PATH}")
if(FETCH_ROCMPATH_FROM_ROCMCORE)
  add_compile_options(-DFETCH_ROCMPATH_FROM_ROCMCORE=${FETCH_ROCMPATH_FROM_ROCMCORE})
  set(ROCM_CORE "rocm-core")
else()
  set(ROCM_CORE "")
endif()
# RVS module .so and shared data (conf) live under the RVS install prefix, not under ROCm.
add_definitions(-DRVS_LIB_PATH="${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/rvs")
add_definitions(-DRVS_DATA_ROOT="${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_DATADIR}/${CMAKE_PROJECT_NAME}")
# Suffixes relative to that prefix for runtime resolution from the rvs binary path.
add_definitions(-DRVS_RELPATH_DATA_DIR="${CMAKE_INSTALL_DATADIR}/${CMAKE_PROJECT_NAME}")
add_definitions(-DRVS_RELPATH_MODULE_LIB_DIR="${CMAKE_INSTALL_LIBDIR}/rvs")
#
# If the user specifies -DCMAKE_BUILD_TYPE on the command line, take their
# definition and dump it in the cache along with proper documentation,
# otherwise set CMAKE_BUILD_TYPE to Debug prior to calling PROJECT()
#
if(DEFINED CMAKE_BUILD_TYPE)
   set(CMAKE_BUILD_TYPE ${CMAKE_BUILD_TYPE} CACHE STRING "Choose the type of
     build, options are: None(CMAKE_CXX_FLAGS or CMAKE_C_FLAGS used) Debug
     Release RelWithDebInfo MinSizeRel.")
else()
   set(CMAKE_BUILD_TYPE Debug CACHE STRING "Choose the type of build,
     options are: None(CMAKE_CXX_FLAGS or CMAKE_C_FLAGS used) Debug Release
     RelWithDebInfo MinSizeRel.")
endif()

#include ( CTest )

if(NOT CMAKE_CONFIGURATION_TYPES)
  # Set the possible values of build type for cmake-gui
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
    "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

if(NOT EXISTS "/etc/os-release")
  message(FATAL_ERROR "Could not obtain OS type: /etc/os-release not found")
endif()
file(STRINGS "/etc/os-release" _os_id_line REGEX "^ID=")
if(NOT _os_id_line)
  message(FATAL_ERROR "Could not obtain OS type: ID= missing from /etc/os-release")
endif()
string(REGEX REPLACE "^ID=" "" RVS_OS_TYPE "${_os_id_line}")
string(REPLACE "\"" "" RVS_OS_TYPE "${RVS_OS_TYPE}")
message(STATUS "RVS_OS_TYPE: ${RVS_OS_TYPE}")
if (${RVS_OS_TYPE} STREQUAL "ubuntu")
  set(RVS_OS_TYPE_NUM 1)
elseif ((${RVS_OS_TYPE} STREQUAL "centos") OR (${RVS_OS_TYPE} STREQUAL "rhel")
	OR (${RVS_OS_TYPE} STREQUAL "sles") OR (${RVS_OS_TYPE} STREQUAL "mariner"))
  set(RVS_OS_TYPE_NUM 2)
else()
  set(RVS_OS_TYPE_NUM 0)
endif()
message(STATUS "RVS_OS_TYPE_NUM: ${RVS_OS_TYPE_NUM}")

## Always make our cmake_modules/ searchable: the find_package() calls above may have
## already populated CMAKE_MODULE_PATH (ROCm/TheRock configs do), which would otherwise
## leave include(utils) unresolved. Prepend so our modules win over same-named ones.
set ( CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake_modules/" ${CMAKE_MODULE_PATH} )
list ( REMOVE_DUPLICATES CMAKE_MODULE_PATH )


## Include common cmake modules
include ( utils )

# get_version() in cmake_modules/utils.cmake:
#   - Takes ONE string argument: a baseline semver (here: project(VERSION), e.g. "1.4.0").
#   - Runs parse_version() and sets VERSION_MAJOR/MINOR/PATCH (and related) for legacy uses
#     (doxygen RVSVER, etc.). It does NOT set RVS_VERSION and does not know about git tag distance.
#   - May override VERSION_PATCH from env ROCM_LIBPATCH_VERSION (ROCm xxyy encoding) — unrelated to RVS display semver.
get_version(${PROJECT_VERSION})

# Package Generator  #######################################################
set(PKG_MAINTAINER_NM  "ROCM Validation Suite Support")
set(PKG_MAINTAINER_EMAIL  "rocm-validation-suite.support@amd.com")
set(CPACK_PACKAGE_NAME "rocm-validation-suite" CACHE STRING "Package name for CPack")
set(CMAKE_INSTALL_DOCDIR "${CMAKE_INSTALL_DATAROOTDIR}/doc/${CPACK_PACKAGE_NAME}" CACHE PATH "Documentation install directory" FORCE)
set(CPACK_PACKAGE_DESCRIPTION "ROCm Validation Suite")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Tool for validating AMD GPU functionality, performance, reliability in ROCm.")

# CPack + "rvs -v" string: major/minor from project(), patch from git describe (RVS_PATCH_FROM_TAG) when > 0.
set(CPACK_PACKAGE_VERSION_MAJOR "${PROJECT_VERSION_MAJOR}")
set(CPACK_PACKAGE_VERSION_MINOR "${PROJECT_VERSION_MINOR}")
if(RVS_PATCH_FROM_TAG GREATER "0")
    set(CPACK_PACKAGE_VERSION_PATCH "${RVS_PATCH_FROM_TAG}")
else()
    set(CPACK_PACKAGE_VERSION_PATCH "${PROJECT_VERSION_PATCH}")
endif()
set(RVS_VERSION "${CPACK_PACKAGE_VERSION_MAJOR}.${CPACK_PACKAGE_VERSION_MINOR}.${CPACK_PACKAGE_VERSION_PATCH}")
message(STATUS "RVS_VERSION (rvs -v / CPack, not get_version input): ${RVS_VERSION}")

set(CPACK_PACKAGE_VENDOR "Advanced Micro Devices Inc.")
set(CPACK_PACKAGE_CONTACT "${PKG_MAINTAINER_NM} <${PKG_MAINTAINER_EMAIL}>")

# Package dependencies: support both legacy (ROCm <=6.x) and new amdrocm-* naming (TheRock/ROCm 8.x per RFC0009)
# DEB uses "old | new" OR syntax, RPM uses "(old or new)" boolean dependency syntax
# rocm-llvm: ROCm LLVM (includes libomp used by HIP/RVS); pull OpenMP runtime from the ROCm stack, not host libgomp.
set(ROCM_DEB_DEPS "hip-runtime-amd | amdrocm-runtime, comgr | amdrocm-runtime, hsa-rocr | amdrocm-runtime, rocblas | amdrocm-blas, amd-smi-lib | amdrocm-amdsmi, hiprand | amdrocm-rand, hipblaslt | amdrocm-blas, rocm-llvm | amdrocm-llvm")
set(ROCM_RPM_DEPS "(hip-runtime-amd or amdrocm-runtime), (comgr or amdrocm-runtime), (hsa-rocr or amdrocm-runtime), (rocblas or amdrocm-blas), (amd-smi-lib or amdrocm-amdsmi), (hiprand or amdrocm-rand), (hipblaslt or amdrocm-blas), (rocm-llvm or amdrocm-llvm)")
if(FETCH_ROCMPATH_FROM_ROCMCORE)
  set(ROCM_DEB_DEPS "${ROCM_DEB_DEPS}, ${ROCM_CORE} | amdrocm-base")
  set(ROCM_RPM_DEPS "${ROCM_RPM_DEPS}, (${ROCM_CORE} or amdrocm-base)")
endif()

set(CPACK_ARCHIVE_COMPONENT_INSTALL ON)
set(CPACK_COMPONENTS_ALL applications rvsmodule)

# debian related changes
if (DEFINED ENV{CPACK_DEBIAN_PACKAGE_RELEASE})
   set(CPACK_DEBIAN_PACKAGE_RELEASE $ENV{CPACK_DEBIAN_PACKAGE_RELEASE})
else()
   set(CPACK_DEBIAN_PACKAGE_RELEASE "local")
endif()

# RMP related changes
if(DEFINED ENV{CPACK_RPM_PACKAGE_RELEASE})
  set(CPACK_RPM_PACKAGE_RELEASE $ENV{CPACK_RPM_PACKAGE_RELEASE})
else()
  set(CPACK_RPM_PACKAGE_RELEASE "local")
endif()
set(CPACK_RPM_PACKAGE_LICENSE "MIT")

# distro changes
if(CPACK_RPM_PACKAGE_RELEASE)
  set(CPACK_RPM_PACKAGE_RELEASE_DIST ON)
endif()

set(CPACK_PACKAGE_VERSION "${CPACK_PACKAGE_VERSION_MAJOR}.${CPACK_PACKAGE_VERSION_MINOR}.${CPACK_PACKAGE_VERSION_PATCH}")

set(CPACK_DEBIAN_FILE_NAME "DEB-DEFAULT")
set(CPACK_RPM_FILE_NAME "RPM-DEFAULT")

# TGZ (STGZ): same version + release scheme as DEB/RPM — <name>-<ver>-<release>-Linux.tar.gz
# CPACK_RPM_PACKAGE_RELEASE is set from the build script (e.g. r0711.20260423 or PR suffix)
set(CPACK_PACKAGE_FILE_NAME "${CPACK_PACKAGE_NAME}-${CPACK_PACKAGE_VERSION}-${CPACK_RPM_PACKAGE_RELEASE}-Linux" CACHE STRING "STGZ/CPack output file stem" FORCE)

# Set and Install license file
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
install(FILES ${CPACK_RESOURCE_FILE_LICENSE} DESTINATION ${CPACK_PACKAGING_INSTALL_PREFIX}/${CMAKE_INSTALL_DATADIR}/doc/${CPACK_PACKAGE_NAME})

set(RVS_COVERAGE FALSE CACHE BOOL "TRUE if code coverage is to be provided")
set(RVS_BUILD_TESTS TRUE CACHE BOOL "TRUE if tests are to be built")

set(RVS_DO_TRACE "1" CACHE STRING "Expand RVSTRACE_ macro")
set(RVS_ROCBLAS "0" CACHE STRING "1 = use local rocBLAS")
#set(RVS_ROCMSMI "0" CACHE STRING "1 = use local amd_smi_lib")
set(RVS_AMDSMI "0" CACHE STRING "1 = use local amd_smi_lib")

set(RVS_LIB_DIR "${CMAKE_BINARY_DIR}/rvslib" CACHE PATH "Contains RVS library")

message(STATUS "CMAKE_BUILD_TYPE = ${CMAKE_BUILD_TYPE}")
message(STATUS "RVS_COVERAGE = ${RVS_COVERAGE}")
message(STATUS "RVS_BUILD_TESTS = ${RVS_BUILD_TESTS}")

message(STATUS "CMAKE_BINARY_DIR = ${CMAKE_BINARY_DIR}")
message(STATUS "CMAKE_CURRENT_SOURCE_DIR = ${CMAKE_CURRENT_SOURCE_DIR}")


if (DEFINED RVS_DO_TRACE)
  if (${RVS_DO_TRACE} STREQUAL "1")
    add_definitions(-DRVS_DO_TRACE)
    message(STATUS "RVS_DO_TRACE defined")
  else()
      message(STATUS "RVS_DO_TRACE not defined")
  endif()
else()
    message(STATUS "RVS_DO_TRACE not defined")
endif()


## Set default module path if not already set
if (NOT DEFINED CPACK_GENERATOR )
  if (RVS_OS_TYPE_NUM EQUAL 1)
    set (CPACK_GENERATOR "DEB")
  elseif (RVS_OS_TYPE_NUM EQUAL 2)
    set (CPACK_GENERATOR "RPM")
  else()
    set (CPACK_GENERATOR "DEB;RPM")
  endif()
endif()
message (STATUS "CPACK_GENERATOR ${CPACK_GENERATOR}" )


################################################################################
# check yaml-cpp available at configure time
# First try to find static yaml-cpp library
find_library(YAML_CPP_STATIC_LIB
  NAMES libyaml-cpp.a yaml-cpp.a
  PATHS
    /usr/lib/x86_64-linux-gnu
    /usr/lib64
    /usr/lib
    /usr/local/lib64
    /usr/local/lib
  NO_DEFAULT_PATH # avoid searches in cmake_install_prefix etc
  DOC "Path to yaml-cpp static library"
)

find_path(YAML_CPP_INCLUDE_DIR 
  NAMES yaml-cpp/yaml.h
  PATHS /usr/include /usr/local/include ${CMAKE_PREFIX_PATH}/include
  DOC "Path to yaml-cpp include directory"
)

# Set variables for yaml-cpp linking
set(YAML_CPP_STATIC_FOUND FALSE)
set(YAML_CPP_SHARED_FOUND FALSE)

if (YAML_CPP_STATIC_LIB AND YAML_CPP_INCLUDE_DIR)
  set(YAML_CPP_STATIC_FOUND TRUE)
  message(STATUS "yaml-cpp static library found: ${YAML_CPP_STATIC_LIB}")
  set(YAML_CPP_LIBRARIES ${YAML_CPP_STATIC_LIB})
  get_filename_component(YAML_CPP_LIBRARY_DIR ${YAML_CPP_STATIC_LIB} DIRECTORY)
  
  # Create imported target for static linking
  add_library(yaml-cpp-static STATIC IMPORTED)
  set_target_properties(yaml-cpp-static PROPERTIES
    IMPORTED_LOCATION ${YAML_CPP_STATIC_LIB}
    INTERFACE_INCLUDE_DIRECTORIES ${YAML_CPP_INCLUDE_DIR}
  )
  
  
  # Use static library as the target
  set(YAML_CPP_TARGET yaml-cpp-static)
  
else()
  # Fall back to find_package for shared library
  find_package(yaml-cpp QUIET)
  if (yaml-cpp_FOUND)
    set(YAML_CPP_SHARED_FOUND TRUE)
    message(STATUS "yaml-cpp shared library found: ${YAML_CPP_LIBRARIES}")
    
    if (TARGET yaml-cpp::yaml-cpp)
      set(YAML_CPP_TARGET yaml-cpp::yaml-cpp)
      get_target_property(YAML_CPP_INCLUDE_DIR yaml-cpp::yaml-cpp INTERFACE_INCLUDE_DIRECTORIES)
      if (NOT YAML_CPP_INCLUDE_DIR)
        set(YAML_CPP_INCLUDE_DIR ${YAML_CPP_INCLUDE_DIRS})
      endif()
    else()
      # Legacy variables from find_package
      set(YAML_CPP_TARGET ${YAML_CPP_LIBRARIES})
    endif()
  else()
    message(FATAL_ERROR "yaml-cpp not found !!! Install yaml-cpp (preferably static version) to proceed ...")
  endif()
endif()

# Final status message
if (YAML_CPP_STATIC_FOUND)
  message(STATUS "Using yaml-cpp STATIC library: ${YAML_CPP_LIBRARIES}")
elseif (YAML_CPP_SHARED_FOUND)
  message(STATUS "Using yaml-cpp SHARED library: ${YAML_CPP_LIBRARIES}")
endif()


# Package dependencies - libpci3 is no longer a runtime dep (statically linked);
# yaml-cpp is conditionally required based on linking type
# RPM NUMA/yaml-cpp names differ by distro:
#   RHEL/CentOS/Mariner: numactl-libs (runtime), yaml-cpp (dynamic)
#   SLES 15/16: libnuma1 (runtime), libyaml-cpp0_6 (dynamic)
set(RVS_RPM_NUMA_DEPS "(numactl-libs or libnuma1)")
if (YAML_CPP_STATIC_FOUND)
  # Static linking - no runtime yaml-cpp dependency needed
  if (${RVS_OS_TYPE} STREQUAL "ubuntu")
    set(CPACK_DEBIAN_PACKAGE_DEPENDS "${ROCM_DEB_DEPS}, libnuma1")
  else ()
    # RPM distros - RHEL, CentOS, SLES, Mariner (manylinux-built RPM)
    set(CPACK_RPM_PACKAGE_REQUIRES "${ROCM_RPM_DEPS}, ${RVS_RPM_NUMA_DEPS}")
  endif()
  message(STATUS "Package dependencies: yaml-cpp statically linked, no runtime dependency")
else()
  # Dynamic linking - yaml-cpp runtime dependency required
  if (${RVS_OS_TYPE} STREQUAL "ubuntu")
    set(CPACK_DEBIAN_PACKAGE_DEPENDS "${ROCM_DEB_DEPS}, libyaml-cpp-dev, libnuma1")
  else ()
    set(CPACK_RPM_PACKAGE_REQUIRES "${ROCM_RPM_DEPS}, (yaml-cpp or libyaml-cpp0_6), ${RVS_RPM_NUMA_DEPS}")
  endif()
  message(STATUS "Package dependencies: yaml-cpp dynamically linked, runtime dependency included")
endif()

################################################################################
## GOOGLE TEST
if(RVS_BUILD_TESTS)
  # Download and unpack googletest at configure time
  configure_file(CMakeGtestDownload.cmake googletest-download/CMakeLists.txt)
  execute_process(COMMAND ${CMAKE_COMMAND} -G "${CMAKE_GENERATOR}" .
    RESULT_VARIABLE result
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/googletest-download )
  if(result)
    message(FATAL_ERROR "CMake step for googletest failed: ${result}")
  endif()
  execute_process(COMMAND ${CMAKE_COMMAND} --build .
    RESULT_VARIABLE result
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/googletest-download )
  if(result)
    message(FATAL_ERROR "Build step for googletest failed: ${result}")
  endif()
  execute_process(COMMAND ${CMAKE_COMMAND} ${CMAKE_BINARY_DIR}/googletest-src -B${CMAKE_BINARY_DIR}/googletest-build
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    RESULT_VARIABLE result
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/googletest-src )
  if(result)
    message(FATAL_ERROR "Config step for googletest-src failed: ${result}")
  endif()

  add_custom_target(rvs_gtest_target
    DEPENDS ${CMAKE_BINARY_DIR}/googletest-build/lib/libgtest_main.a
  )

  add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/googletest-build/lib/libgtest_main.a
    COMMAND make -C ${CMAKE_BINARY_DIR}/googletest-build
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/googletest-src
    COMMENT "Generating googletest targets"
    VERBATIM)

  ## Set default unit test framework include path
  if (NOT DEFINED UT_INC)
      set (UT_INC "${CMAKE_BINARY_DIR}/googletest-src/googletest/include")
      message ("UT_INC ${UT_INC}")
  endif ()

  ## Set default unit test framework include path
  if (NOT DEFINED UT_LIB)
      set (UT_LIB "${CMAKE_BINARY_DIR}/googletest-build/lib")
      message ("UT_LIB ${UT_LIB}")
  endif()

endif()
################################################################################

################################################################################
# mxDataGenerator Download
if (NOT DEFINED MXDATAGENERATOR_INC_DIR)
configure_file(CMakeMXDataGeneratorDownload.cmake mxDataGenerator-download/CMakeLists.txt)
  execute_process(COMMAND ${CMAKE_COMMAND} -G "${CMAKE_GENERATOR}" .
      RESULT_VARIABLE result
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/mxDataGenerator-download )
if(result)
  message(FATAL_ERROR "CMake step for mxDataGenerator failed: ${result}")
endif()
  execute_process(COMMAND ${CMAKE_COMMAND} --build .
      RESULT_VARIABLE result
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/mxDataGenerator-download )
if(result)
  message(FATAL_ERROR "Build step for mxDataGenerator failed: ${result}")
endif()
  execute_process(COMMAND ${CMAKE_COMMAND} ${CMAKE_BINARY_DIR}/mxDataGenerator-src -B${CMAKE_BINARY_DIR}/mxDataGenerator-build
      RESULT_VARIABLE result
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/mxDataGenerator-src )
if(result)
  message(FATAL_ERROR "Config step for mxDataGenerator-src failed: ${result}")
endif()

  set (MXDATAGENERATOR_INC_DIR "${CMAKE_BINARY_DIR}/mxDataGenerator-src/lib/include")
  message ("MXDATAGENERATOR_INC_DIR ${MXDATAGENERATOR_INC_DIR}")
endif ()
################################################################################

################################################################################
# pciutils - build libpci.a from source to ensure ABI consistency across distros
# (pci_dev struct layout changed between libpci 3.7.0/Ubuntu-22.04 and
#  3.10.0/Ubuntu-24.04; pinning to v3.7.0 and static linking eliminates the
#  runtime ABI mismatch and guarantees a clean build on Ubuntu 22.04 kernel headers)
if (NOT DEFINED PCIUTILS_SRC_DIR)
  configure_file(CMakePciutilsDownload.cmake pciutils-download/CMakeLists.txt)
  execute_process(COMMAND ${CMAKE_COMMAND} -G "${CMAKE_GENERATOR}" .
      RESULT_VARIABLE result
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/pciutils-download )
  if(result)
    message(FATAL_ERROR "CMake step for pciutils failed: ${result}")
  endif()
  execute_process(COMMAND ${CMAKE_COMMAND} --build .
      RESULT_VARIABLE result
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/pciutils-download )
  if(result)
    message(FATAL_ERROR "Clone step for pciutils failed: ${result}")
  endif()
  set(PCIUTILS_SRC_DIR "${CMAKE_BINARY_DIR}/pciutils-src")
endif()

# pciutils uses a Makefile; SHARED=no produces libpci.a (static archive only).
# CFLAGS=-fPIC is required because libpci.a is linked into .so modules.
# ZLIB=no disables gzip ID-database support (gzopen/gzgets) - not needed by RVS.
# HWDB=no disables udev hardware-DB lookups (udev_new etc.) - not needed by RVS.
execute_process(
  COMMAND make lib/libpci.a SHARED=no ZLIB=no HWDB=no CFLAGS=-fPIC
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${PCIUTILS_SRC_DIR}
)
if(result)
  message(FATAL_ERROR "Build step for pciutils (libpci.a) failed: ${result}")
endif()

# Arrange headers into include/pci/ so #include <pci/pci.h> resolves correctly
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/pciutils-install/include/pci)
file(GLOB PCIUTILS_HEADERS "${PCIUTILS_SRC_DIR}/lib/*.h")
file(COPY ${PCIUTILS_HEADERS} DESTINATION "${CMAKE_BINARY_DIR}/pciutils-install/include/pci/")

# Imported target used by all modules via ${LIBPCI_TARGET}
add_library(pci-static STATIC IMPORTED GLOBAL)
set_target_properties(pci-static PROPERTIES
  IMPORTED_LOCATION "${PCIUTILS_SRC_DIR}/lib/libpci.a"
  INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_BINARY_DIR}/pciutils-install/include"
)
set(LIBPCI_TARGET pci-static)
message(STATUS "pciutils: statically linking libpci.a built from v3.7.0")
################################################################################

################################################################################
# TransferBench (vendored as a git submodule under external/TransferBench)
#
# Headers are consumed directly from the submodule by the PEBB and PBQT modules.
# The TransferBench CLI binary is built as an isolated sub-build and installed
# alongside rvs when BUILD_TRANSFERBENCH_CLI is ON (default).
################################################################################
set(TRANSFERBENCH_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/TransferBench")

if(NOT EXISTS "${TRANSFERBENCH_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR
    "TransferBench submodule not initialised. Run:\n"
    "  git submodule update --init --recursive\n"
    "from the repository root and re-run cmake.")
endif()

if(NOT DEFINED TRANSFERBENCH_INC_DIR)
  set(TRANSFERBENCH_INC_DIR "${TRANSFERBENCH_SOURCE_DIR}/src/header")
  message(STATUS "TRANSFERBENCH_INC_DIR ${TRANSFERBENCH_INC_DIR}")
endif()

# TransferBench v1.69+: TransferBench.hpp includes IbvDynLoad.hpp from third-party/ibverbs.
# Omit when folder absent so older submodule pins remain buildable.
set(TRANSFERBENCH_IBVERBS_INC_DIR "")
if(EXISTS "${TRANSFERBENCH_SOURCE_DIR}/third-party/ibverbs")
  set(TRANSFERBENCH_IBVERBS_INC_DIR "${TRANSFERBENCH_SOURCE_DIR}/third-party/ibverbs")
  message(STATUS "TRANSFERBENCH_IBVERBS_INC_DIR ${TRANSFERBENCH_IBVERBS_INC_DIR}")
endif()

option(BUILD_TRANSFERBENCH_CLI
       "Build and install the TransferBench CLI alongside rvs" OFF)

if(BUILD_TRANSFERBENCH_CLI)
  include(${CMAKE_CURRENT_SOURCE_DIR}/CMakeTransferBenchCLI.cmake)
endif()
################################################################################

## rocBLAS

if(RVS_ROCBLAS EQUAL 1)

  # Download and unpack rocBLAS at configure time
  configure_file(CMakeRBLASDownload.cmake rvs_rblas-download/CMakeLists.txt)
  execute_process(COMMAND ${CMAKE_COMMAND} -G "${CMAKE_GENERATOR}" .
    RESULT_VARIABLE result
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/rvs_rblas-download )
  if(result)
    message(FATAL_ERROR "CMake step for rocBLAS failed: ${result}")
  endif()
  execute_process(COMMAND ${CMAKE_COMMAND} --build .
    RESULT_VARIABLE result
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/rvs_rblas-download )
  if(result)
    message(FATAL_ERROR "Build step for rocBLAS failed: ${result}")
  endif()

  add_custom_target(rvs_rblas_target
    DEPENDS ${CMAKE_BINARY_DIR}/rvs_rblas-src/build/release/rocblas-install/lib/librocblas.so
  )
  add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/rvs_rblas-src/build/release/rocblas-install/lib/librocblas.so
    COMMAND ${CMAKE_BINARY_DIR}/rvs_rblas-src/install.sh
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/rvs_rblas-src
    COMMENT "Generating rocBLAS libraries"
    VERBATIM)

endif()  # if(RVS_ROCBLAS EQUAL 1)

################################################################################
## amd_smi_lib

if (RVS_AMDSMI EQUAL 1)

# This is in order to avoid unneccessary rebuild of amd_smi_lib
# (there is glitch in cmake when the included project also generates files in
#  the buld process)
if(NOT EXISTS ${CMAKE_BINARY_DIR}/amd_smi-build/libamd_smi.so)

execute_process(COMMAND rm -rf "${CMAKE_BINARY_DIR}/amd_smi-src"
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/amd_smi-download )
# if(result)
#   message(FATAL_ERROR "Error removing amd_smi-src build folder: ${result}")
# else()
#   message( "amd_smi-src folders removed: ${result}")
# endif()

execute_process(COMMAND rm -rf "${CMAKE_BINARY_DIR}/amd_smi-download"
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/amd_smi-download )
# if(result)
#   message(FATAL_ERROR "Error removing amd_smi-download build folder: ${result}")
# else()
#   message( "amd_smi-download folders removed: ${result}")
# endif()

execute_process(COMMAND rm -rf "${CMAKE_BINARY_DIR}/amd_smi-build"
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/amd_smi-build )
# if(result)
#   message(FATAL_ERROR "Error removing amd_smi-build build folder: ${result}")
# else()
#   message( "amd_smi-build folders removed: ${result}")
# endif()


# Download and unpack amd_smi_lib at configure time
configure_file(CMakeRSMIDownload.cmake amd_smi-download/CMakeLists.txt)
execute_process(COMMAND ${CMAKE_COMMAND} -G "${CMAKE_GENERATOR}" .
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/amd_smi-download )
if(result)
  message(FATAL_ERROR "CMake step for amd_smi-download failed: ${result}")
endif()

# execute download
execute_process(COMMAND ${CMAKE_COMMAND} --build .
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/amd_smi-download )
if(result)
  message(FATAL_ERROR "Build step for amd_smi-download failed: ${result}")
endif()


# generate MAKE script
execute_process(COMMAND ${CMAKE_COMMAND} ${CMAKE_BINARY_DIR}/amd_smi-src -B${CMAKE_BINARY_DIR}/amd_smi-build
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/amd_smi-src )
if(result)
  message(FATAL_ERROR "CMake step for amd_smi-src failed: ${result}")
endif()

# post build step to create symbolic link
# (we want .so i /bin folder to simplify packaging when local smi lib is used)
# add_custom_command(TARGET rvs_smi_target POST_BUILD
#   COMMAND rm -f ${CMAKE_BINARY_DIR}/bin/libamd_smi64*
#   COMMAND ln -s ${CMAKE_BINARY_DIR}/amd_smi-build/libamd_smi64.so ${CMAKE_BINARY_DIR}/bin/libamd_smi64.so
# )

endif()  # if(NOT EXISTS ${CMAKE_BINARY_DIR}/amd_smi-build/libamd_smi64.so)

# Add target for amd_smi_lib
add_custom_target(rvs_smi_target
  DEPENDS ${CMAKE_BINARY_DIR}/amd_smi-build/libamd_smi.so
)

# Define build command for amd_smi_lib
add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/amd_smi-build/libamd_smi.so
  COMMAND make -C ${CMAKE_BINARY_DIR}/amd_smi-build
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/amd_smi-src
  COMMENT "Generating amd_smi_lib targets"
  VERBATIM
)

endif()  # if (RVS_AMDSMI EQUAL 1)

if (RVS_ROCBLAS EQUAL 1)
  set(ROCBLAS_INC_DIR "${CMAKE_BINARY_DIR}/rvs_rblas-src/build/release/rocblas-install")
  set(ROCBLAS_LIB_DIR "${CMAKE_BINARY_DIR}/rvs_rblas-src/build/release/rocblas-install/lib/")
endif()

if (RVS_ROCMSMI EQUAL 1)
  set(AMD_SMI_INC_DIR "${CMAKE_BINARY_DIR}/amd_smi-src/include")
  set(AMD_SMI_LIB_DIR "${CMAKE_BINARY_DIR}/amd_smi-build")
endif()
set(AMD_SMI_LIB "amd_smi" CACHE STRING "amd_smi library name")

# Determine HSA_PATH
if(NOT DEFINED HSA_PATH)
     if(NOT DEFINED ENV{HSA_PATH})
          set(HSA_PATH "${ROCM_PATH}" CACHE PATH "Path to which HSA runtime has been installed")
     else()
          set(HSA_PATH $ENV{HSA_PATH} CACHE PATH "Path to which HSA runtime has been installed")
     endif()
endif()

set(RVS_BINTEST_FOLDER ${CMAKE_BINARY_DIR}/bintest)
# Check if Address Sanitizer enabled.
if(BUILD_ADDRESS_SANITIZER)
  set(ASAN_CXX_FLAGS "-fsanitize=address  -shared-libasan -O0")
  set(ASAN_LD_FLAGS "-fuse-ld=lld")
endif()

set(HCC_CXX_FLAGS "-fno-gpu-rdc --offload-arch=gfx90a --offload-arch=gfx1030 --offload-arch=gfx803 --offload-arch=gfx900 --offload-arch=gfx906 --offload-arch=gfx908 --offload-arch=gfx1101 --offload-arch=gfx942 --offload-arch=gfx1200 --offload-arch=gfx1201 --offload-arch=gfx1151 --offload-arch=gfx1100 --offload-arch=gfx950 --offload-arch=gfx1250")

# gfx1250-strict is newer than gfx1250. Older hipcc rejects the unknown arch
# and the build fails, so add it only when this compiler accepts it.
# Resolve hipcc the same way the modules do.
if(DEFINED HIPCC_PATH)
  set(_rvs_hipcc_root "${HIPCC_PATH}")
elseif(DEFINED ENV{HIPCC_PATH})
  set(_rvs_hipcc_root "$ENV{HIPCC_PATH}")
else()
  set(_rvs_hipcc_root "${ROCM_PATH}")
endif()
set(_rvs_hipcc "${_rvs_hipcc_root}/bin/hipcc")

if(EXISTS "${_rvs_hipcc}")
  set(_gfx1250_strict_probe "${CMAKE_BINARY_DIR}/CMakeFiles/rvs_gfx1250_strict_probe.hip")
  file(WRITE "${_gfx1250_strict_probe}" "")
  # -nogpulib keeps the probe to arch recognition, so a missing device
  # library does not look like an unsupported arch.
  execute_process(
    COMMAND "${_rvs_hipcc}" -nogpulib --offload-arch=gfx1250-strict
            -x hip -c "${_gfx1250_strict_probe}" -o "${_gfx1250_strict_probe}.o"
    RESULT_VARIABLE _gfx1250_strict_rc
    OUTPUT_QUIET ERROR_QUIET)
  file(REMOVE "${_gfx1250_strict_probe}" "${_gfx1250_strict_probe}.o")
  if(_gfx1250_strict_rc EQUAL 0)
    set(HCC_CXX_FLAGS "${HCC_CXX_FLAGS} --offload-arch=gfx1250-strict")
    message(STATUS "Compiler supports gfx1250-strict; adding --offload-arch=gfx1250-strict")
  else()
    message(STATUS "Compiler does not support gfx1250-strict; omitting --offload-arch=gfx1250-strict")
  endif()
else()
  message(STATUS "hipcc not found at ${_rvs_hipcc}; omitting --offload-arch=gfx1250-strict")
endif()

# Compile the per-arch device code of each source in parallel. Jobs beyond the
# arch count stay idle, and this multiplies with make -j, so cap it at both the
# arch count and the logical core count. Compilers before LLVM 21 reject
# --offload-jobs, so add it only when this compiler accepts it.
string(REGEX MATCHALL "--offload-arch=" _rvs_offload_archs "${HCC_CXX_FLAGS}")
list(LENGTH _rvs_offload_archs _rvs_num_archs)
cmake_host_system_information(RESULT _rvs_num_cores QUERY NUMBER_OF_LOGICAL_CORES)
if(_rvs_num_cores LESS _rvs_num_archs)
  set(_rvs_offload_jobs ${_rvs_num_cores})
else()
  set(_rvs_offload_jobs ${_rvs_num_archs})
endif()
if(_rvs_offload_jobs GREATER 1 AND EXISTS "${_rvs_hipcc}")
  set(_offload_jobs_probe "${CMAKE_BINARY_DIR}/CMakeFiles/rvs_offload_jobs_probe.hip")
  file(WRITE "${_offload_jobs_probe}" "")
  execute_process(
    COMMAND "${_rvs_hipcc}" -nogpulib --offload-jobs=${_rvs_offload_jobs}
            -x hip -c "${_offload_jobs_probe}" -o "${_offload_jobs_probe}.o"
    RESULT_VARIABLE _offload_jobs_rc
    OUTPUT_QUIET ERROR_QUIET)
  file(REMOVE "${_offload_jobs_probe}" "${_offload_jobs_probe}.o")
  if(_offload_jobs_rc EQUAL 0)
    set(HCC_CXX_FLAGS "${HCC_CXX_FLAGS} --offload-jobs=${_rvs_offload_jobs}")
    message(STATUS "Compiling HIP device code with --offload-jobs=${_rvs_offload_jobs}")
  else()
    message(STATUS "Compiler does not support --offload-jobs; compiling device code serially")
  endif()
endif()

add_subdirectory(rvslib)
add_subdirectory(rvs)
add_subdirectory(gpup.so)
add_subdirectory(gst.so)
add_subdirectory(iet.so)
add_subdirectory(pebb.so)
add_subdirectory(peqt.so)
add_subdirectory(pbqt.so)
add_subdirectory(rcqt.so)
add_subdirectory(mem.so)
add_subdirectory(babel.so)
add_subdirectory(tst.so)
add_subdirectory(pulse.so)

if (RVS_BUILD_TESTS)
  add_subdirectory(testif.so)
endif()

if(RVS_ROCMSMI EQUAL 1)
  add_dependencies(iet rvs_smi_target)
  add_dependencies(pulse rvs_smi_target)
endif()

if(RVS_ROCBLAS EQUAL 1)
  add_dependencies(rvslib rvs_rblas_target)
  add_dependencies(gst rvs_rblas_target)
  add_dependencies(iet rvs_rblas_target)
  add_dependencies(pulse rvs_rblas_target)
endif()

add_custom_target(rvs_bin_folder ALL
COMMAND ${CMAKE_COMMAND} -E make_directory "bin"
COMMAND rm -f ${CMAKE_BINARY_DIR}/bin/.rvsmodules.config
COMMAND ln -s ${CMAKE_CURRENT_SOURCE_DIR}/rvs/.rvsmodules.config ${CMAKE_BINARY_DIR}/bin/.rvsmodules.config
COMMAND rm -f ${CMAKE_BINARY_DIR}/bin/conf
COMMAND ln -s ${CMAKE_CURRENT_SOURCE_DIR}/rvs/conf ${CMAKE_BINARY_DIR}/bin
WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
COMMENT "Create the bin directory"
VERBATIM)

if (RVS_BUILD_TESTS)
  add_custom_target(rvs_bintest_folder ALL
  COMMAND ${CMAKE_COMMAND} -E make_directory ${RVS_BINTEST_FOLDER}
  COMMAND rm -f ${RVS_BINTEST_FOLDER}/.rvsmodules.config
  COMMAND ln -s ${CMAKE_CURRENT_SOURCE_DIR}/rvs/.rvsmodules.config ${RVS_BINTEST_FOLDER}/.rvsmodules.config
  COMMAND rm -f ${RVS_BINTEST_FOLDER}/conf
  COMMAND ln -s ${CMAKE_CURRENT_SOURCE_DIR}/rvs/conf ${RVS_BINTEST_FOLDER}
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
  COMMENT "Create the bintest directory"
  VERBATIM)
  add_dependencies(rvs_bintest_folder rvs_gtest_target)
endif()

add_custom_target(rvs_doc ALL
COMMAND ${CMAKE_COMMAND} -E make_directory "doc"
WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
COMMENT "Create the doc directory"
VERBATIM)

add_custom_target(copy-files ALL
  COMMAND ${CMAKE_COMMAND} -E copy
      ${CMAKE_SOURCE_DIR}/testscripts/*.sh
      ${CMAKE_BINARY_DIR}/bin/)

find_package(Doxygen)
if (DOXYGEN_FOUND)
message(STATUS "Doxygen: ${DOXYGEN_EXECUTABLE}")
add_custom_target(rvs_progguide ALL
    COMMAND RVSVER=${VERSION_STRING} RVSBUILD=${CMAKE_BINARY_DIR} ${DOXYGEN_EXECUTABLE}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Generating RVS Programmer's Reference Guide"
    VERBATIM)
add_dependencies(rvs_progguide rvs_doc)

add_custom_target(rvs_man1 ALL
    COMMAND RVSVER=${VERSION_STRING} RVSBUILD=${CMAKE_BINARY_DIR} ${DOXYGEN_EXECUTABLE} DoxyMan1
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Generating RVS man.1 files"
    VERBATIM)
add_dependencies(rvs_man1 rvs_doc)

add_custom_target(rvs_userguide ALL
    COMMAND RVSVER=${VERSION_STRING} RVSBUILD=${CMAKE_BINARY_DIR} ${DOXYGEN_EXECUTABLE} DoxyGuide
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Generating RVS User Guide"
    VERBATIM)
add_dependencies(rvs_userguide rvs_doc)

install(DIRECTORY "${CMAKE_BINARY_DIR}/doc/man/man1/"
	DESTINATION ${CPACK_PACKAGING_INSTALL_PREFIX}/${CMAKE_INSTALL_DATADIR}/man/man1
  COMPONENT applications 
)

install(DIRECTORY ${CMAKE_BINARY_DIR}/doc/userguide/html
	DESTINATION ${CPACK_PACKAGING_INSTALL_PREFIX}/${CMAKE_INSTALL_DATADIR}/${CMAKE_PROJECT_NAME}/userguide
  COMPONENT applications
)

else()
  message("Doxygen is not found. Will not generate documentation.")
endif(DOXYGEN_FOUND)

# make changes to deviceid.sh.in and rename it to deviceid.sh
configure_file(${CMAKE_SOURCE_DIR}/rvs/conf/deviceid.sh.in 
  ${CMAKE_SOURCE_DIR}/rvs/conf/deviceid.sh
  @ONLY)
install(FILES ${CMAKE_SOURCE_DIR}/rvs/conf/deviceid.sh
	DESTINATION ${CPACK_PACKAGING_INSTALL_PREFIX}/${CMAKE_INSTALL_DATADIR}/${CMAKE_PROJECT_NAME}/conf/
        COMPONENT rvsmodule
)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/testscripts/
	DESTINATION ${CPACK_PACKAGING_INSTALL_PREFIX}/${CMAKE_INSTALL_DATADIR}/${CMAKE_PROJECT_NAME}/testscripts
  COMPONENT rvsmodule
)

if(RVS_ROCMSMI EQUAL 1)
  install(FILES "${AMD_SMI_LIB_DIR}/libamd_smi64.so"
          DESTINATION ${CPACK_PACKAGING_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}
          COMPONENT rvsmodule)
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/rvsso.conf"
	  DESTINATION /${CMAKE_INSTALL_SYSCONFDIR}/ld.so.conf.d
          COMPONENT rvsmodule)
  set( COMP_TYPE "rvsmodule" )
endif()  # if(RVS_ROCMSMI EQUAL 1)


# Create and install rvs-config.cmake & rvs-config-version.cmake file
include(CMakePackageConfigHelpers)

set(LIB_INSTALL_DIR  "${CMAKE_INSTALL_LIBDIR}")
set(INCLUDE_INSTALL_DIR  "${CMAKE_INSTALL_INCLUDEDIR}")
set(BIN_INSTALL_DIR  "${CMAKE_INSTALL_BINDIR}")

configure_package_config_file(rvs-config.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/rvs-config.cmake
    INSTALL_DESTINATION ${CPACK_PACKAGING_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/cmake/rvs
    PATH_VARS LIB_INSTALL_DIR INCLUDE_INSTALL_DIR BIN_INSTALL_DIR)

write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/rvs-config-version.cmake
    VERSION "${VERSION_MAJOR}.${VERSION_MINOR}.${VERSION_PATCH}"
    COMPATIBILITY SameMajorVersion)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/rvs-config.cmake ${CMAKE_CURRENT_BINARY_DIR}/rvs-config-version.cmake
    DESTINATION
    ${CPACK_PACKAGING_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/cmake/rvs
    COMPONENT dev)

# TEST SECTION

#add_test(NAME test1 COMMAND rvs)

set(CPACK_RPM_PACKAGE_AUTOREQ 0)

configure_pkg( ${CPACK_PACKAGE_NAME} ${COMP_TYPE} ${CPACK_PACKAGE_VERSION} ${PKG_MAINTAINER_NM} ${PKG_MAINTAINER_EMAIL} )

# Normalize RUNPATH on staged ELF before DEB/RPM/TGZ (strips build-machine SDK paths).
rvs_get_packaged_rpath_colon(RVS_PACKAGED_RPATH_COLON)
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake_modules/cpack-patch-rpath.cmake.in
  ${CMAKE_BINARY_DIR}/cpack-patch-rpath.cmake
  @ONLY)
set(CPACK_PRE_BUILD_SCRIPTS "${CMAKE_BINARY_DIR}/cpack-patch-rpath.cmake")

include (CPack)
