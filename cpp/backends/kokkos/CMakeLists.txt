find_package(Kokkos REQUIRED)

# Matches target name referenced in cpp/core/src/core/utils/CMakeLists.txt
add_library(kosmic_kokkos_portability INTERFACE)
add_library(Kosmic::KokkosPortability ALIAS kosmic_kokkos_portability)
target_include_directories(kosmic_kokkos_portability INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(kosmic_kokkos_portability INTERFACE Kokkos::kokkos)
target_compile_definitions(kosmic_kokkos_portability INTERFACE
  KOSMIC_PORTABILITY_HEADER=<Kosmic/Backends/KokkosPortability.h>
  KOSMIC_MATH_HEADER=<Kosmic/Backends/KokkosMath.h>
)

add_library(kosmic_backend_kokkos INTERFACE)
add_library(Kosmic::Backends::Kokkos ALIAS kosmic_backend_kokkos)
target_include_directories(kosmic_backend_kokkos INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(kosmic_backend_kokkos INTERFACE
  Kosmic::KokkosPortability
  Kosmic::Execution
  Kosmic::Context
)
target_compile_definitions(kosmic_backend_kokkos INTERFACE KOSMIC_WITH_KOKKOS=1)
target_compile_features(kosmic_backend_kokkos INTERFACE cxx_std_20)

if(KOSMIC_MONOREPO_INSTALL)
  set_target_properties(kosmic_kokkos_portability PROPERTIES EXPORT_NAME KokkosPortability)
  set_target_properties(kosmic_backend_kokkos PROPERTIES EXPORT_NAME backend_kokkos)
  install(TARGETS kosmic_kokkos_portability kosmic_backend_kokkos EXPORT KosmicTargets)
  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )
endif()
