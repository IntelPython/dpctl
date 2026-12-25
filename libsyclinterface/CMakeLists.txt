cmake_minimum_required(VERSION 3.21...3.22 FATAL_ERROR)

project(
    "libDPCTLSYCLInterface"
    LANGUAGES C CXX
    DESCRIPTION "A C API for a subset of SYCL"
)

# Load our CMake modules to search for DPCPP and Level Zero
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules/")

find_package(Git REQUIRED)

# set by the top-level project, defaulted for a standalone build
set(DPCTL_SYCL_PROVIDER "Intel" CACHE STRING "SYCL compiler provider (Intel or AdaptiveCpp)")

if(DPCTL_SYCL_PROVIDER STREQUAL "Intel")
    if(NOT DEFINED IntelSYCL_FOUND OR NOT IntelSYCL_FOUND)
       find_package(IntelSYCL REQUIRED)
    endif()
elseif(DPCTL_SYCL_PROVIDER STREQUAL "AdaptiveCpp")
    if(NOT DEFINED AdaptiveCpp_FOUND OR NOT AdaptiveCpp_FOUND)
       find_package(AdaptiveCpp CONFIG REQUIRED)
    endif()
    # the package version file only accepts requests of the same major version
    if(AdaptiveCpp_VERSION VERSION_LESS 23.10)
        message(FATAL_ERROR
            "AdaptiveCpp ${AdaptiveCpp_VERSION} found, 23.10 or later is required"
        )
    endif()
endif()

# Option to turn on support for creating Level Zero interoperability kernel
# bundles from a SPIR-V binary file.
option(DPCTL_ENABLE_L0_KERNEL_BUNDLE_CREATION
    "Enable Level Zero kernel bundle creation from SPIR-V"
    ON
)
if(DEFINED DPCTL_ENABLE_L0_PROGRAM_CREATION)
    message(DEPRECATION
        "DPCTL_ENABLE_L0_PROGRAM_CREATION is deprecated and will be removed in "
        "a future release. Use DPCTL_ENABLE_L0_KERNEL_BUNDLE_CREATION instead."
    )
    set(DPCTL_ENABLE_L0_KERNEL_BUNDLE_CREATION
        ${DPCTL_ENABLE_L0_PROGRAM_CREATION}
        CACHE BOOL
        "Enable Level Zero kernel bundle creation from SPIR-V"
        FORCE
    )
    unset(DPCTL_ENABLE_L0_PROGRAM_CREATION)
    unset(DPCTL_ENABLE_L0_PROGRAM_CREATION CACHE)
endif()
# Option to generate code coverage report using llvm-cov and lcov.
option(DPCTL_GENERATE_COVERAGE
    "Build dpctl C API with coverage instrumentation"
    OFF
)
# Option to output html coverage report at a specific location.
option(DPCTL_COVERAGE_REPORT_OUTPUT_DIR
    "Save the generated lcov html report to the specified location"
    OFF
)
# Option to build the Gtests for dpctl C API
option(DPCTL_BUILD_CAPI_TESTS
    "Build dpctl C API google tests"
    OFF
)
# Option to turn on logging support for dpctl C API
option(DPCTL_ENABLE_GLOG
    "Enable the Google logging module"
    OFF
)

set(DPCTL_LEVEL_ZERO_INCLUDE_DIR "" CACHE STRING "Level zero header path")

set(LIBZE_SET_LOADER_FILENAME "" CACHE STRING "User-provided Level Zero Loader filename")

set(LIBZE_DEFAULT_LOADER_FILENAME "libze_loader.so.1" CACHE STRING "Default Level Zero Loader filename")

set(LIBCL_SET_LOADER_FILENAME "" CACHE STRING "User-provided OpenCL ICD Loader filename")

set(LIBCL_DEFAULT_LOADER_FILENAME "libOpenCL.so.1" CACHE STRING "Default OpenCL ICD Loader filename")

# SYCL RT driver discovery
if(DPCTL_SYCL_PROVIDER STREQUAL "Intel")
    # Minimum version requirement only when oneAPI dpcpp is used.
    if(DPCTL_DPCPP_FROM_ONEAPI)
        find_package(IntelSyclCompiler 2026.0.0 REQUIRED)
    else()
        find_package(IntelSyclCompiler REQUIRED)
    endif()
endif()

if(DPCTL_ENABLE_L0_KERNEL_BUNDLE_CREATION)
    set(DPCTL_ENABLE_L0_KERNEL_BUNDLE_CREATION 1)
    if(DPCTL_LEVEL_ZERO_INCLUDE_DIR)
        set(LEVEL_ZERO_INCLUDE_DIR ${DPCTL_LEVEL_ZERO_INCLUDE_DIR})
    else()
        include(GetLevelZeroHeaders)
        get_level_zero_headers()
    endif()
    if (UNIX)
        if ("x${LIBZE_SET_LOADER_FILENAME}" STREQUAL "x")
            find_library(LEVEL_ZERO_LIB
                NAMES ur_adapter_level_zero
                HINTS ${IntelSyclCompiler_LIBRARY_DIR}
            )
            if (LEVEL_ZERO_LIB)
                find_program(READELF_PROG readelf)
                find_program(GREP_PROG grep)
                execute_process(
                    COMMAND ${READELF_PROG} -d ${LEVEL_ZERO_LIB}
                    COMMAND ${GREP_PROG} libze_loader
                    COMMAND ${GREP_PROG} -Po "libze_loader[^\]]*"
                    OUTPUT_VARIABLE LIBZE_LOADER_FILENAME
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_STRIP_TRAILING_WHITESPACE
                )
            endif()
            # empty if the adapter was not found or if it links the Level Zero
            # loader statically
            if ("x${LIBZE_LOADER_FILENAME}" STREQUAL "x")
                set(LIBZE_LOADER_FILENAME ${LIBZE_DEFAULT_LOADER_FILENAME})
            endif()
        else ()
            set(LIBZE_LOADER_FILENAME ${LIBZE_SET_LOADER_FILENAME})
        endif()
    endif()
    set(LIBZE_LOADER_FILENAME ${LIBZE_LOADER_FILENAME} PARENT_SCOPE)
endif()

if (UNIX)
  if ("x${LIBCL_SET_LOADER_FILENAME}" STREQUAL "x")
    find_library(OPENCL_LIB
        NAMES ur_adapter_opencl OpenCL
        HINTS ${IntelSyclCompiler_LIBRARY_DIR}
    )
    if (OPENCL_LIB)
      find_program(READELF_PROG readelf)
      find_program(GREP_PROG grep)
      execute_process(
        COMMAND ${READELF_PROG} -d ${OPENCL_LIB}
        COMMAND ${GREP_PROG} OpenCL
        COMMAND ${GREP_PROG} -Po "libOpenCL[^\]]*"
        OUTPUT_VARIABLE LIBCL_LOADER_FILENAME
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_STRIP_TRAILING_WHITESPACE
      )
    endif()
    # Empty if the adapter was not found or if it links the ICD loader
    # statically
    if ("x${LIBCL_LOADER_FILENAME}" STREQUAL "x")
      set(LIBCL_LOADER_FILENAME ${LIBCL_DEFAULT_LOADER_FILENAME})
    endif()
  else ()
    set(LIBCL_LOADER_FILENAME ${LIBCL_SET_LOADER_FILENAME})
  endif()
  set(LIBCL_LOADER_FILENAME ${LIBCL_LOADER_FILENAME} PARENT_SCOPE)
endif()

message(STATUS "LIB_ZE: ${LIBZE_LOADER_FILENAME}")
message(STATUS "LIB_CL: ${LIBCL_LOADER_FILENAME}")


# --- IPC Memory support detection ---
option(DPCTL_ENABLE_IPC_MEMORY
    "Enable IPC memory support (requires SYCL IPC runtime)"
    ON
)
if(DPCTL_ENABLE_IPC_MEMORY)
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_FLAGS "${SYCL_FLAGS}")
    set(CMAKE_REQUIRED_INCLUDES "${SYCL_INCLUDE_DIR}")
    check_cxx_source_compiles("
        #include <sycl/ext/oneapi/experimental/ipc_memory.hpp>
        int main() { return 0; }
    " DPCTL_IPC_MEMORY_HEADER_FOUND)
    if(DPCTL_IPC_MEMORY_HEADER_FOUND)
        # Header found; enable IPC memory support
        set(DPCTL_HAS_IPC_MEMORY 1)
        set(DPCTL_HAS_IPC_MEMORY 1 PARENT_SCOPE)
        message(STATUS "SYCL IPC memory support: ENABLED (ipc_memory.hpp found)")
    else()
        message(STATUS "SYCL IPC memory support: DISABLED (ipc_memory.hpp not found)")
    endif()
    unset(CMAKE_REQUIRED_FLAGS)
    unset(CMAKE_REQUIRED_INCLUDES)
    unset(CMAKE_REQUIRED_LIBRARIES)
else()
    message(STATUS "SYCL IPC memory support: DISABLED (DPCTL_ENABLE_IPC_MEMORY=OFF)")
endif()

# release part of the dpctl version, e.g. 0.24.0 for 0.24.0.dev1+101.g1234abcd
if(DEFINED SKBUILD_PROJECT_VERSION)
    set(_dpctl_version ${SKBUILD_PROJECT_VERSION})
elseif(DEFINED dpctl_VERSION)
    set(_dpctl_version ${dpctl_VERSION})
else()
    # standalone build
    set(_dpctl_version 0.0.0)
endif()
if(NOT _dpctl_version MATCHES "^([0-9]+)\\.([0-9]+)(\\.([0-9]+))?")
    message(FATAL_ERROR "Cannot parse dpctl version '${_dpctl_version}'")
endif()
set(DPCTL_VERSION_MAJOR ${CMAKE_MATCH_1})
set(DPCTL_VERSION_MINOR ${CMAKE_MATCH_2})
if(CMAKE_MATCH_4)
    set(DPCTL_VERSION_PATCH ${CMAKE_MATCH_4})
else()
    set(DPCTL_VERSION_PATCH 0)
endif()

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/include/syclinterface/Config/dpctl_config.h.in
    ${CMAKE_CURRENT_SOURCE_DIR}/include/syclinterface/Config/dpctl_config.h
)

# Set the C++ standard to C++17
set(CMAKE_CXX_STANDARD 17)

if(WIN32)
    # clang-cl reads -Wall as /Wall, i.e. -Weverything
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|DPClang)$")
        set(_dpctl_wall_flag "/W3 ")
    else()
        set(_dpctl_wall_flag "-Wall ")
    endif()
    string(CONCAT WARNING_FLAGS
        "${_dpctl_wall_flag}"
        "-Wextra "
        "-Winit-self "
        "-Wunused-function "
        "-Wuninitialized "
        "-Wmissing-declarations "
        "-Wstrict-prototypes "
        "-Wno-unused-parameter "
    )
    string(CONCAT SDL_FLAGS
        "/GS "
	"/DynamicBase "
    )
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${WARNING_FLAGS} ${SDL_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${WARNING_FLAGS} ${SDL_FLAGS}")
    set(CMAKE_C_FLAGS_DEBUG
        "${CMAKE_C_FLAGS_DEBUG} ${WARNING_FLAGS} -O0 -ggdb3 -DDEBUG"
    )
    set(CMAKE_CXX_FLAGS_DEBUG
        "${CMAKE_CXX_FLAGS_DEBUG} ${WARNING_FLAGS} -O0 -ggdb3 -DDEBUG"
    )
    set(CMAKE_C_FLAGS_COVERAGE
        "${CMAKE_C_FLAGS_DEBUG} ${CFLAGS} -O1 -g1 -DDEBUG"
    )
    set(CMAKE_CXX_FLAGS_COVERAGE
        "${CMAKE_CXX_FLAGS_DEBUG} ${CFLAGS} -O1 -g1 -DDEBUG"
    )
    set(CMAKE_MODULE_LINKER_FLAGS_COVERAGE
        "${CMAKE_MODULE_LINKER_FLAGS_DEBUG}"
    )
    mark_as_advanced(
        CMAKE_CXX_FLAGS_COVERAGE
        CMAKE_C_FLAGS_COVERAGE
        CMAKE_MODULE_LINKER_FLAGS_COVERAGE
    )
elseif(UNIX)
    string(CONCAT WARNING_FLAGS
        "-Wall "
        "-Wextra "
        "-Winit-self "
        "-Wunused-function "
        "-Wuninitialized "
        "-Wmissing-declarations "
        "-Wstrict-prototypes "
        "-Wno-unused-parameter "
        "-fdiagnostics-color=auto "
    )
    string(CONCAT SDL_FLAGS
        "-fstack-protector "
        "-fstack-protector-all "
        "-fpic "
        "-fPIC "
        "-D_FORTIFY_SOURCE=2 "
        "-Wformat "
        "-Wformat-security "
#       "-fno-strict-overflow "  # implied by -fwrapv
        "-fno-delete-null-pointer-checks "
        "-fwrapv "
    )
    string(CONCAT CFLAGS
        "${WARNING_FLAGS}"
        "${SDL_FLAGS}"
    )
    string(CONCAT CXXFLAGS
        "${WARNING_FLAGS}"
        "${SDL_FLAGS}"
    )
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${CFLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${CXXFLAGS}")
    set(CMAKE_C_FLAGS_DEBUG
        "${CMAKE_C_FLAGS_DEBUG} ${CFLAGS} -O0 -ggdb3 -DDEBUG"
    )
    set(CMAKE_CXX_FLAGS_DEBUG
        "${CMAKE_CXX_FLAGS_DEBUG} ${CXXFLAGS} -O0 -ggdb3 -DDEBUG"
    )
    set(CMAKE_C_FLAGS_COVERAGE
        "${CMAKE_C_FLAGS_DEBUG} ${CFLAGS} -O1 -g1 -DDEBUG"
    )
    set(CMAKE_CXX_FLAGS_COVERAGE
        "${CMAKE_CXX_FLAGS_DEBUG} ${CFLAGS} -O1 -g1 -DDEBUG"
    )
    set(CMAKE_MODULE_LINKER_FLAGS_COVERAGE
        "${CMAKE_MODULE_LINKER_FLAGS_DEBUG}"
    )
    mark_as_advanced(
        CMAKE_CXX_FLAGS_COVERAGE
        CMAKE_C_FLAGS_COVERAGE
        CMAKE_MODULE_LINKER_FLAGS_COVERAGE
    )
else()
    message(FATAL_ERROR "Unsupported system.")
endif()

file(GLOB_RECURSE sources
    ${CMAKE_CURRENT_SOURCE_DIR}/source/*.cpp
)

# Exclude from sources
list(REMOVE_ITEM
    sources
    "${CMAKE_CURRENT_SOURCE_DIR}/source/dpctl_vector_templ.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/source/dpctl_sycl_ipc_memory_interface.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/source/dpctl_sycl_ipc_memory_stubs.cpp"
)

# IPC memory: use real implementation or stubs depending on header availability.
if(DPCTL_HAS_IPC_MEMORY)
    list(APPEND sources
        "${CMAKE_CURRENT_SOURCE_DIR}/source/dpctl_sycl_ipc_memory_interface.cpp"
    )
else()
    list(APPEND sources
        "${CMAKE_CURRENT_SOURCE_DIR}/source/dpctl_sycl_ipc_memory_stubs.cpp"
    )
    message(STATUS "Using IPC memory stubs (header not found)")
endif()

file(GLOB_RECURSE helper_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/source/*.cpp
)

# Enable code coverage related settings
if(DPCTL_GENERATE_COVERAGE)
    include(SetupCoverage)
    setup_coverage_generation()

    # Turn on DPCTL_BUILD_CAPI_TESTS as building tests is needed to generate
    # coverage reports.
    set(DPCTL_BUILD_CAPI_TESTS "ON")
    if(DPCTL_COVERAGE_REPORT_OUTPUT_DIR)
        set(COVERAGE_OUTPUT_DIR ${DPCTL_COVERAGE_REPORT_OUTPUT_DIR})
    else()
        set(COVERAGE_OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR})
    endif()
    message(STATUS "Coverage reports to be saved at ${COVERAGE_OUTPUT_DIR}")
endif()

add_library(DPCTLSyclInterface
    SHARED
    ${sources}
    ${helper_sources}
)
add_sycl_to_target(TARGET DPCTLSyclInterface SOURCES ${sources} ${helper_sources})
# make fat binary
if(_dpctl_sycl_targets)
    target_compile_options(
        DPCTLSyclInterface
        PRIVATE
        ${_dpctl_sycl_target_compile_options}
    )
    target_link_options(
        DPCTLSyclInterface
        PRIVATE
        ${_dpctl_sycl_target_link_options}
    )
endif()

if(DPCTL_GENERATE_COVERAGE)
    target_link_options(DPCTLSyclInterface
        PRIVATE -fprofile-instr-generate -fcoverage-mapping
    )
endif()

target_include_directories(DPCTLSyclInterface
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include/syclinterface
    ${CMAKE_CURRENT_SOURCE_DIR}/include/syclinterface/Support
    ${CMAKE_CURRENT_SOURCE_DIR}/include/syclinterface/Config
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/include/
)
target_include_directories(DPCTLSyclInterface
    SYSTEM PRIVATE
    ${SYCL_INCLUDE_DIR}
)

if(DPCTL_ENABLE_GLOG)
    find_package(glog REQUIRED)

    target_include_directories(DPCTLSyclInterface
        PRIVATE
        glog::glog
    )
    target_compile_definitions(DPCTLSyclInterface PRIVATE ENABLE_GLOG)
    target_link_libraries(DPCTLSyclInterface
        PRIVATE glog::glog
    )
endif()


set(build_so_version 0)
if (build_so_version)
    include(GetProjectVersion)
    # the get_version function is defined in the GetProjectVersion module and
    # defines: VERSION, SEMVER, MAJOR, MINOR, PATCH. These variables are populated
    # by parsing the output of git describe.
    get_version()
    set_target_properties(DPCTLSyclInterface
        PROPERTIES
            VERSION ${VERSION_MAJOR}.${VERSION_MINOR}
            SOVERSION ${VERSION_MAJOR}
    )
endif()

if(DPCTL_ENABLE_L0_KERNEL_BUNDLE_CREATION)
    target_include_directories(DPCTLSyclInterface
        SYSTEM PRIVATE
        ${LEVEL_ZERO_INCLUDE_DIR}
    )
endif()

target_include_directories(DPCTLSyclInterface INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
add_library(DPCTLSyclInterfaceHeaders INTERFACE)
add_dependencies(DPCTLSyclInterfaceHeaders DPCTLSyclInterface)
target_include_directories(DPCTLSyclInterfaceHeaders INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if (DPCTL_WITH_REDIST)
   cmake_path(RELATIVE_PATH CMAKE_SOURCE_DIR BASE_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} OUTPUT_VARIABLE _relative_path)
   set_target_properties(DPCTLSyclInterface PROPERTIES INSTALL_RPATH "$ORIGIN/${_relative_path}/../../")
endif()

install(TARGETS
    DPCTLSyclInterface
    LIBRARY
    DESTINATION dpctl
    ARCHIVE
    DESTINATION dpctl
    RUNTIME
    DESTINATION dpctl
)
install(DIRECTORY
    ${CMAKE_CURRENT_SOURCE_DIR}/include/
    DESTINATION dpctl/include
    FILES_MATCHING REGEX "\\.h(pp)?$"
)

# Add sub-directory to build the dpctl C API test cases
if(DPCTL_BUILD_CAPI_TESTS)
    add_subdirectory(tests)
endif()
