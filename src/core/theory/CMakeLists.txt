add_library(KosmicTheory INTERFACE)
add_library(Kosmic::Theory ALIAS KosmicTheory)

target_include_directories(KosmicTheory
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(KosmicTheory INTERFACE
  Kosmic::Utils
  Kosmic::Lattice
)
