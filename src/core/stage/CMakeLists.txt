add_library(KosmicStage INTERFACE)
add_library(Kosmic::Stage ALIAS KosmicStage)

target_include_directories(KosmicStage
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(KosmicStage INTERFACE
  Kosmic::Utils
  Kosmic::Strategy
  Kosmic::Constraint
  Kosmic::Configuration
)
