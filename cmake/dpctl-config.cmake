#.rst:
#
# Find the include directory for ``dpctl_capi.h``, ``dpctl4pybind11.hpp``.
#
# This module sets the following variables:
#
# ``Dpctl_FOUND``
#   True if DPCTL was found.
# ``Dpctl_INCLUDE_DIR``
#   The include directory needed to use dpctl.
# ``Dpctl_VERSION``
#   The version of dpctl found.
#
# The module will also explicitly define two cache variables:
#
# ``Dpctl_INCLUDE_DIR``
#
# The package directory is located relative to this file when it is installed
# in ``<site-packages>/dpctl/cmake`` or ``<prefix>/lib/cmake/dpctl``. Otherwise
# it is queried from ``python -m dpctl``.
#

set(_dpctl_pkg_dir)
if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/../include/dpctl_capi.h")
  # <site-packages>/dpctl/cmake
  get_filename_component(_dpctl_pkg_dir "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
else()
  # <prefix>/lib/cmake/dpctl, with dpctl in <prefix>/lib/python3.X/site-packages
  # (POSIX) or <prefix>/Lib/site-packages (Windows)
  file(GLOB _dpctl_pkg_dirs LIST_DIRECTORIES true
    "${CMAKE_CURRENT_LIST_DIR}/../../python*/site-packages/dpctl"
    "${CMAKE_CURRENT_LIST_DIR}/../../site-packages/dpctl"
  )
  list(LENGTH _dpctl_pkg_dirs _dpctl_n)
  if(_dpctl_n EQUAL 1 AND EXISTS "${_dpctl_pkg_dirs}/include/dpctl_capi.h")
    get_filename_component(_dpctl_pkg_dir "${_dpctl_pkg_dirs}" ABSOLUTE)
  endif()
endif()

if(_dpctl_pkg_dir)
  set(_dpctl_include_dir "${_dpctl_pkg_dir}/include")
else()
  if(NOT Python_EXECUTABLE)
    find_package(Python 3.11 QUIET COMPONENTS Interpreter)
  endif()
  if(Python_EXECUTABLE)
    execute_process(COMMAND "${Python_EXECUTABLE}"
      -m dpctl --include-dir
      OUTPUT_VARIABLE _dpctl_include_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      )
    execute_process(COMMAND "${Python_EXECUTABLE}"
      -c "import dpctl; print(dpctl.__version__)"
      OUTPUT_VARIABLE Dpctl_VERSION
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      )
  endif()
endif()

find_path(Dpctl_INCLUDE_DIR
  dpctl_capi.h dpctl4pybind11.hpp dpctl_sycl_interface.h
  HINTS "${_dpctl_include_dir}"
  NO_DEFAULT_PATH
  )

set(Dpctl_INCLUDE_DIRS ${Dpctl_INCLUDE_DIR})

# handle the QUIETLY and REQUIRED arguments and set Dpctl_FOUND to TRUE if
# all listed variables are TRUE
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Dpctl
                                  REQUIRED_VARS
                                    Dpctl_INCLUDE_DIR VERSION_VAR
                                  Dpctl_VERSION
                                  )

mark_as_advanced(Dpctl_INCLUDE_DIR)
