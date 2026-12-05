add_library(KosmicLaw INTERFACE)
add_library(Kosmic::Law ALIAS KosmiLaw)

target_include_directories(KosmicLaw
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(KosmicLaw INTERFACE
  Kosmic::Utils
  Kosmic::Lattice
)
