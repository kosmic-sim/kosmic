cmake_minimum_required(VERSION 3.24)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" _kosmic_version_raw)
string(STRIP "${_kosmic_version_raw}" KOSMIC_PROJECT_VERSION)
project(kosmic VERSION ${KOSMIC_PROJECT_VERSION} LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(KOSMIC_BUILD_CORE            "Build Kosmic Core C++20 modules"                  ON)
option(KOSMIC_BUILD_STDLIB          "Build Kosmic Stdlib C++20 modules"                ON)
option(KOSMIC_BUILD_KODAT           "Build Kodat C++20 schema and optional HDF5 layer" ON)
option(KOSMIC_BUILD_TESTS           "Build C++20 unit and integration tests"           ON)
option(KOSMIC_BUILD_PYTHON_BINDINGS "Build native Python extension (kosmic._native)"   OFF)
option(KOSMIC_WITH_HDF5             "Enable HDF5 C++ persistence in Kodat if found"    ON)
option(KOSMIC_WITH_OPENMP           "Enable OpenMP CPU parallel backend"               OFF)
option(KOSMIC_WITH_CUDA             "Enable CUDA GPU backend"                          OFF)
option(KOSMIC_WITH_KOKKOS           "Enable Kokkos portable backend"                   OFF)
option(KOSMIC_WITH_MPI              "Enable MPI distributed backend"                   OFF)
option(KOSMIC_INSTALL_CLI           "Install the kosmic CLI binary and Python runtime" ON)

set(KOSMIC_MONOREPO_INSTALL ON)

# Place build-tree outputs in a clean layout mirroring the install prefix.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}")

if(KOSMIC_WITH_CUDA)
  enable_language(CUDA)
endif()

if(KOSMIC_BUILD_TESTS)
  enable_testing()
endif()

# Kokkos portability target must be declared before Kosmic::Utils when enabled
if(KOSMIC_WITH_KOKKOS)
  add_subdirectory(cpp/backends/kokkos)
endif()

if(KOSMIC_BUILD_CORE)
  add_subdirectory(cpp/core)
endif()

# Register remaining opt-in backends
add_library(kosmic_backends INTERFACE)
add_library(Kosmic::Backends ALIAS kosmic_backends)
set_target_properties(kosmic_backends PROPERTIES EXPORT_NAME Backends)
if(KOSMIC_WITH_OPENMP)
  if(SKBUILD)
    find_package(OpenMP COMPONENTS CXX QUIET)
    if(OpenMP_CXX_FOUND)
      add_subdirectory(cpp/backends/openmp)
      target_link_libraries(kosmic_backends INTERFACE Kosmic::Backends::OpenMP)
    else()
      message(STATUS "Kosmic: OpenMP not found during wheel build; falling back to Serial backend")
    endif()
  else()
    add_subdirectory(cpp/backends/openmp)
    target_link_libraries(kosmic_backends INTERFACE Kosmic::Backends::OpenMP)
  endif()
endif()
if(KOSMIC_WITH_CUDA)
  add_subdirectory(cpp/backends/cuda)
  target_link_libraries(kosmic_backends INTERFACE Kosmic::Backends::CUDA)
endif()
if(KOSMIC_WITH_KOKKOS)
  target_link_libraries(kosmic_backends INTERFACE Kosmic::Backends::Kokkos)
endif()
if(KOSMIC_WITH_MPI)
  add_subdirectory(cpp/backends/mpi)
  target_link_libraries(kosmic_backends INTERFACE Kosmic::Backends::MPI)
endif()
install(TARGETS kosmic_backends EXPORT KosmicTargets)

if(KOSMIC_BUILD_STDLIB)
  set(KOSMIC_STDLIB_BUILD_TESTS ${KOSMIC_BUILD_TESTS} CACHE BOOL "" FORCE)
  add_subdirectory(cpp/stdlib)
endif()

set(KOSMIC_HDF5_FOUND OFF)
if(KOSMIC_BUILD_KODAT)
  set(KODAT_BUILD_HDF5 ${KOSMIC_WITH_HDF5} CACHE BOOL "" FORCE)
  set(KODAT_BUILD_TESTS ${KOSMIC_BUILD_TESTS} CACHE BOOL "" FORCE)
  add_subdirectory(kodat)
  if(TARGET kodat::hdf5)
    set(KOSMIC_HDF5_FOUND ON)
  endif()
endif()

if(KOSMIC_BUILD_PYTHON_BINDINGS)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module NumPy)
  Python_add_library(_native MODULE python/kosmic/_native/_native_module.cc WITH_SOABI)
  target_link_libraries(_native PRIVATE Kosmic::Core Kosmic::Stdlib Kosmic::Backends Python::NumPy)
  target_compile_options(_native PRIVATE -O2 -fno-fast-math -ffp-contract=off)
  set_target_properties(_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/kosmic/python/kosmic/_native"
  )
  if(SKBUILD)
    # In scikit-build-core wheels (wheel.install-dir = "kosmic/_prefix"), place _native
    # directly inside site-packages/kosmic/_native/ and point its RPATH to _prefix/<libdir>
    # so auditwheel (Linux) and delocate (macOS) resolve libkosmic cleanly.
    if(APPLE)
      set_target_properties(_native PROPERTIES
        INSTALL_RPATH "@loader_path/../_prefix/${CMAKE_INSTALL_LIBDIR}"
      )
    elseif(UNIX)
      set_target_properties(_native PROPERTIES
        INSTALL_RPATH "$ORIGIN/../_prefix/${CMAKE_INSTALL_LIBDIR}"
      )
    endif()
    install(TARGETS _native
      LIBRARY DESTINATION "../_native"
    )
  else()
    install(TARGETS _native
      LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/kosmic/python/kosmic/_native"
    )
  endif()
endif()

# ─── Unified CLI binary & Python packages ───────────────────────────────────
if(KOSMIC_INSTALL_CLI AND NOT SKBUILD)
  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/kosmic-cli.in"
    "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}/kosmic"
    @ONLY
  )
  file(CHMOD "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}/kosmic"
    PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
                GROUP_READ GROUP_EXECUTE
                WORLD_READ WORLD_EXECUTE
  )
  install(PROGRAMS "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}/kosmic"
    DESTINATION "${CMAKE_INSTALL_BINDIR}"
  )
  install(DIRECTORY
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/kosmic_tools"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/kosmic"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/kosmic_dsl"
      "${CMAKE_CURRENT_SOURCE_DIR}/kodat/python/kodat"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/kosmic/python"
    PATTERN "__pycache__" EXCLUDE
    PATTERN "*.pyc" EXCLUDE
    PATTERN "*.pyo" EXCLUDE
  )
endif()

# ─── CMake package config & pkg-config exports ──────────────────────────────
install(EXPORT KosmicTargets
  FILE KosmicTargets.cmake
  NAMESPACE Kosmic::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/kosmic"
)

configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/KosmicConfig.cmake.in"
  "${CMAKE_BINARY_DIR}/KosmicConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/kosmic"
)
write_basic_package_version_file(
  "${CMAKE_BINARY_DIR}/KosmicConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_BINARY_DIR}/KosmicConfig.cmake"
    "${CMAKE_BINARY_DIR}/KosmicConfigVersion.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/kosmic"
)

configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/kosmic.pc.in"
  "${CMAKE_BINARY_DIR}/kosmic.pc"
  @ONLY
)
install(FILES "${CMAKE_BINARY_DIR}/kosmic.pc"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)
