add_library(KosmicSpacetime INTERFACE)
add_library(Kosmic::Spacetime ALIAS KosmicSpacetime)

target_include_directories(KosmicSpacetime
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(KosmicSpacetime INTERFACE
  Kosmic::Utils
)
