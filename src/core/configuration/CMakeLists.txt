add_library(KosmicConfiguration INTERFACE)
add_library(Kosmic::Configuration ALIAS KosmicConfiguration)
add_library(Kosmic::Config ALIAS KosmicConfiguration)

target_include_directories(KosmicConfiguration
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(KosmicConfiguration INTERFACE
  Kosmic::Utils
  Kosmic::Execution
  Kosmic::Lattice
  Kosmic::Theory
)
