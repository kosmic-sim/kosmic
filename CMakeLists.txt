cmake_minimum_required(VERSION 3.24)
project(Kosmic VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(KOSMIC_BUILD_TESTS "Build Kosmic tests" ON)
option(KOSMIC_WITH_MPI "Build the MPI distributed backend" OFF)
option(KOSMIC_WITH_KOKKOS "Build the Kokkos backend (CPU threads / GPU)" OFF)

if(KOSMIC_WITH_KOKKOS)
  # CUDA builds require Kokkos configured with Kokkos_ENABLE_CUDA_LAMBDA and
  # Kokkos_ENABLE_CUDA_CONSTEXPR (std::array and constexpr helpers in kernels).
  find_package(Kokkos REQUIRED)
endif()

add_subdirectory(src)

if(KOSMIC_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
