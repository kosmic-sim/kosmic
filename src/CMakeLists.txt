# Portability settings must exist before core: every core target inherits them.
if(KOSMIC_WITH_KOKKOS)
  add_subdirectory(backends/kokkos/portability)
endif()

add_subdirectory(core)

if(KOSMIC_WITH_MPI)
  add_subdirectory(backends/mpi)
endif()

if(KOSMIC_WITH_KOKKOS)
  add_subdirectory(backends/kokkos)
endif()

add_subdirectory(plugins/scalar)
add_subdirectory(plugins/friedmann)
add_subdirectory(plugins/abelian-higgs)
add_subdirectory(apps/scalar-demo)
add_subdirectory(apps/flrw-scalar-demo)
add_subdirectory(apps/abelian-higgs-demo)
