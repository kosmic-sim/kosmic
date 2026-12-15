# Kosmic Execution & Distribution Backends (opt-in; CPU Serial remains default)

add_library(kosmic_backends INTERFACE)
add_library(Kosmic::Backends ALIAS kosmic_backends)

if(KOSMIC_WITH_OPENMP)
  add_subdirectory(openmp)
  target_link_libraries(kosmic_backends INTERFACE Kosmic::Backends::OpenMP)
endif()

if(KOSMIC_WITH_CUDA)
  add_subdirectory(cuda)
  target_link_libraries(kosmic_backends INTERFACE Kosmic::Backends::CUDA)
endif()

if(KOSMIC_WITH_KOKKOS)
  add_subdirectory(kokkos)
  target_link_libraries(kosmic_backends INTERFACE Kosmic::Backends::Kokkos)
endif()

if(KOSMIC_WITH_MPI)
  add_subdirectory(mpi)
  target_link_libraries(kosmic_backends INTERFACE Kosmic::Backends::MPI)
endif()
