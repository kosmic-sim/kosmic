add_library(KosmicConstraint INTERFACE)
add_library(Kosmic::Constraint ALIAS KosmicConstraint)

target_include_directories(KosmicConstraint
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(KosmicConstraint INTERFACE
  Kosmic::Utils
  Kosmic::Strategy
)
