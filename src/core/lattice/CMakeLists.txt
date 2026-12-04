add_library(KosmicLattice INTERFACE)
add_library(Kosmic::Lattice ALIAS KosmicLattice)

target_include_directories(KosmicLattice
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(KosmicLattice INTERFACE
  Kosmic::Utils
  Kosmic::Spacetime
  Kosmic::Strategy
)
