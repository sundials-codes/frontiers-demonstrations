cmake_minimum_required (VERSION 3.20)

project (FRONTIERS-demonstrations C CXX)

# prohibit in-source build
if("${CMAKE_SOURCE_DIR}" STREQUAL "${CMAKE_BINARY_DIR}")
  message(FATAL_ERROR "In-source build prohibited.")
endif()

# default build type
set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Build type")

# Show/hide compiler and flags based on the current build type
macro(show_language_flags lang)
  set(_build_types DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _cmake_build_type)
  foreach(build_type ${_build_types})
    if(${_cmake_build_type} MATCHES "${build_type}")
      message(STATUS "Appending ${lang} ${build_type} flags: ${CMAKE_${lang}_FLAGS_${build_type}}")
      mark_as_advanced(CLEAR CMAKE_${lang}_FLAGS_${build_type})
    else()
      mark_as_advanced(FORCE CMAKE_${lang}_FLAGS_${build_type})
    endif()
  endforeach()
  # show the language compiler and flags
  mark_as_advanced(CLEAR CMAKE_${lang}_COMPILER CMAKE_${lang}_FLAGS)
  # print implicit includes
  message(STATUS "Implicit ${lang} includes: ${CMAKE_${lang}_IMPLICIT_INCLUDE_DIRECTORIES}")
endmacro()

# Simple function to add a given prefix to a list of files
function(add_prefix var prefix)
  set(result)
  foreach(item ${${var}})
    list(APPEND result "${prefix}${item}")
  endforeach()
  set(${var} ${result} PARENT_SCOPE)
endfunction()

show_language_flags(CXX)
set(CMAKE_CXX_STANDARD "17" CACHE STRING "C++ standard to use")

# Append to the runtime search path (rpath) of installed binaries any
# directories outside the project that are in the linker search path or contain
# linked library files.
option(CMAKE_INSTALL_RPATH_USE_LINK_PATH "Set rpath" ON)
mark_as_advanced(FORCE CMAKE_INSTALL_RPATH_USE_LINK_PATH)

# set installation folders
set(demonstration_bin "${CMAKE_CURRENT_SOURCE_DIR}/bin")

# -------------
# Build options
# -------------

option(USE_CUDA "Use CUDA for GPU acceleration" OFF)

option(USE_HIP "Use HIP for GPU acceleration" OFF)

if(USE_CUDA)
  enable_language(CUDA)
  show_language_flags(CUDA)
  set(CMAKE_CUDA_ARCHITECTURES "70" CACHE STRING "CUDA Architecture")
  set(CMAKE_CUDA_STANDARD ${CMAKE_CXX_STANDARD})
endif()

# ---------
# SUNDIALS
# ---------

set(SUNDIALS_ROOT "$ENV{SUNDIALS_ROOT}"
  CACHE PATH "Root directory of SUNDIALS install")

find_package(SUNDIALS REQUIRED
  PATHS
  "${SUNDIALS_ROOT}/lib64/cmake/sundials"
  "${SUNDIALS_ROOT}/lib/cmake/sundials"
  "${SUNDIALS_ROOT}")

message(STATUS "Found SUNDIALS: ${SUNDIALS_DIR}")

# Add the SUNDIALS library folder to the rpath of the installed executables.
# CMAKE_INSTALL_RPATH_USE_LINK_PATH skips folders inside the project, so it
# misses a SUNDIALS installed in deps/sundials-install. SUNDIALS_DIR is
# <prefix>/lib/cmake/sundials (or lib64), so the library folder is two levels up.
get_filename_component(SUNDIALS_LIBRARY_DIR "${SUNDIALS_DIR}/../.." ABSOLUTE)
list(APPEND CMAKE_INSTALL_RPATH "${SUNDIALS_LIBRARY_DIR}")

# Read the logging level of the SUNDIALS install from sundials_config.h.
# Logging (level 3 or higher) slows SUNDIALS down, so a logging install is used
# only for the step size history plots of the hyperbolic relaxation example:
#   level < 3:  build all examples (used for the timing runs)
#   level >= 3: build only hyperbolic_relaxation_logging
# Both builds install into the same "bin" folder, so build this repository twice
# (in separate build folders) to get all executables.
set(SUNDIALS_CONFIG_HEADER "")
foreach(_core_target SUNDIALS::core_shared SUNDIALS::core_static)
  if(TARGET ${_core_target} AND NOT SUNDIALS_CONFIG_HEADER)
    get_target_property(_include_dirs ${_core_target} INTERFACE_INCLUDE_DIRECTORIES)
    foreach(_dir ${_include_dirs})
      if(EXISTS "${_dir}/sundials/sundials_config.h")
        set(SUNDIALS_CONFIG_HEADER "${_dir}/sundials/sundials_config.h")
        break()
      endif()
    endforeach()
  endif()
endforeach()
if(NOT SUNDIALS_CONFIG_HEADER)
  message(FATAL_ERROR "sundials/sundials_config.h not found in the include "
    "directories of the SUNDIALS install in ${SUNDIALS_DIR}")
endif()
file(STRINGS "${SUNDIALS_CONFIG_HEADER}" _logging_line
  REGEX "^#define SUNDIALS_LOGGING_LEVEL [0-9]+")
if(_logging_line)
  string(REGEX REPLACE "^#define SUNDIALS_LOGGING_LEVEL ([0-9]+).*" "\\1"
    SUNDIALS_LOGGING_LEVEL "${_logging_line}")
else()
  set(SUNDIALS_LOGGING_LEVEL 0)
endif()

if(SUNDIALS_LOGGING_LEVEL GREATER_EQUAL 3)
  set(SUNDIALS_LOGGING_BUILD TRUE)
  message(STATUS "SUNDIALS logging level ${SUNDIALS_LOGGING_LEVEL}: building only "
    "hyperbolic_relaxation_logging (for the step size history plots)")
else()
  set(SUNDIALS_LOGGING_BUILD FALSE)
  message(STATUS "SUNDIALS logging level ${SUNDIALS_LOGGING_LEVEL}: building all "
    "examples except hyperbolic_relaxation_logging")
endif()

# ----------------------------------------------------------------------------
# IMEX SSP Butcher tables
#
# Compile every example with imex_ssp_tables/imex_ssp_tables.hpp, so that the
# five IMEX SSP methods (SSP212, SSP312, SSPL312 with the updated embedding,
# SSP423, SSP923) always use the tables from this repository, whichever SUNDIALS
# branch is installed. Turn off with -DUSE_IMEX_SSP_TABLES=OFF.
# ----------------------------------------------------------------------------

option(USE_IMEX_SSP_TABLES "Use the in-repo IMEX SSP Butcher tables" ON)

if(USE_IMEX_SSP_TABLES)
  set(IMEX_SSP_TABLES_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/imex_ssp_tables/imex_ssp_tables.hpp")
  if(NOT EXISTS "${IMEX_SSP_TABLES_HEADER}")
    message(FATAL_ERROR "IMEX SSP tables header not found: ${IMEX_SSP_TABLES_HEADER}")
  endif()
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include \"${IMEX_SSP_TABLES_HEADER}\">")
  message(STATUS "Using IMEX SSP tables from ${IMEX_SSP_TABLES_HEADER}")
endif()

# --------------------------------------------------------
# add subdirectories for specific demonstration test codes
# --------------------------------------------------------

# (hyperbolic_relaxation checks SUNDIALS_LOGGING_BUILD itself)
if(NOT SUNDIALS_LOGGING_BUILD)
  add_subdirectory(population)
  add_subdirectory(linear_advection_reaction)
endif()
add_subdirectory(hyperbolic_relaxation)

# -----------------------------------------------------------
# install the script that runs all the examples into "bin"
# -----------------------------------------------------------

if(NOT SUNDIALS_LOGGING_BUILD)
  install(PROGRAMS run-all-examples.sh DESTINATION ${demonstration_bin})
endif()
