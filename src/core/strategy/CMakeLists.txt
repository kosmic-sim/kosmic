add_library(KosmicStrategy INTERFACE)
add_library(Kosmic::Strategy ALIAS KosmicStrategy)

target_include_directories(KosmicStrategy
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(KosmicStrategy INTERFACE
  Kosmic::Utils
)
