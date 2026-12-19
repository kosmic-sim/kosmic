# Kosmic Standard Library (cpp/stdlib/)
# Header-only C++20 composable physics & numerical primitives built on kosmic::core.

set(_KOSMIC_STDLIB_SUBDIRS
  amr
  background
  diagnostics
  elliptic
  evolvers
  gauge
  gw
  initial_conditions
  laws
  math
  operators
  relativity
  stage
)

foreach(_sub IN LISTS _KOSMIC_STDLIB_SUBDIRS)
  add_subdirectory(${_sub})
  if(KOSMIC_MONOREPO_INSTALL)
    set(_tgt "kosmic_stdlib_${_sub}")
    set_target_properties(${_tgt} PROPERTIES EXPORT_NAME "stdlib_${_sub}")
    install(TARGETS ${_tgt} EXPORT KosmicTargets)
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/${_sub}/include/"
      DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
  endif()
endforeach()

add_library(kosmic_stdlib INTERFACE)
add_library(Kosmic::Stdlib ALIAS kosmic_stdlib)
set_target_properties(kosmic_stdlib PROPERTIES EXPORT_NAME Stdlib)
target_link_libraries(kosmic_stdlib INTERFACE
  Kosmic::Stdlib::Amr
  Kosmic::Stdlib::Background
  Kosmic::Stdlib::Diagnostics
  Kosmic::Stdlib::Elliptic
  Kosmic::Stdlib::Evolvers
  Kosmic::Stdlib::Gauge
  Kosmic::Stdlib::Gw
  Kosmic::Stdlib::InitialConditions
  Kosmic::Stdlib::Laws
  Kosmic::Stdlib::Math
  Kosmic::Stdlib::Operators
  Kosmic::Stdlib::Relativity
  Kosmic::Stdlib::Stage
)
if(KOSMIC_MONOREPO_INSTALL)
  install(TARGETS kosmic_stdlib EXPORT KosmicTargets)
endif()

option(KOSMIC_STDLIB_BUILD_TESTS "Build kosmic-stdlib tests" OFF)
if(KOSMIC_STDLIB_BUILD_TESTS)
  enable_testing()
  foreach(test_name
    FullStdlibIntegrationTests
    GrfAndPowerSpectrumTests
    MultigridAndImexEvolverTests
    OperatorsGaugeBackgroundTests
    TopologicalAndEnergyTests
  )
    add_executable(${test_name} tests/${test_name}.cc)
    target_link_libraries(${test_name} PRIVATE Kosmic::Stdlib Kosmic::Core)
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()
endif()
