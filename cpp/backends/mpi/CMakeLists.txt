find_package(MPI REQUIRED COMPONENTS CXX)

add_library(kosmic_backend_mpi INTERFACE)
add_library(Kosmic::Backends::MPI ALIAS kosmic_backend_mpi)
target_include_directories(kosmic_backend_mpi INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(kosmic_backend_mpi INTERFACE
  Kosmic::Execution
  Kosmic::Context
  Kosmic::Lattice
  MPI::MPI_CXX
)
target_compile_definitions(kosmic_backend_mpi INTERFACE KOSMIC_WITH_MPI=1)
target_compile_features(kosmic_backend_mpi INTERFACE cxx_std_20)

if(KOSMIC_MONOREPO_INSTALL)
  set_target_properties(kosmic_backend_mpi PROPERTIES EXPORT_NAME backend_mpi)
  install(TARGETS kosmic_backend_mpi EXPORT KosmicTargets)
  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )
endif()
