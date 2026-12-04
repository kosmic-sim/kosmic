add_library(KosmicExecution INTERFACE)
add_library(Kosmic::Execution ALIAS KosmicExecution)

target_include_directories(KosmicExecution
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(KosmicExecution INTERFACE
  Kosmic::Utils
)
