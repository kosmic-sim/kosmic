add_library(KosmicKokkosPortability INTERFACE)
add_library(Kosmic::KokkosPortability ALIAS KosmicKokkosPortability)

target_include_directories(KosmicKokkosPortability
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(KosmicKokkosPortability INTERFACE Kokkos::kokkos)
target_compile_features(KosmicKokkosPortability INTERFACE cxx_std_20)

target_compile_definitions(KosmicKokkosPortability
  INTERFACE
    KOSMIC_PORTABILITY_HEADER="Kokkos_Macros.hpp"
    KOSMIC_FUNCTION=KOKKOS_FUNCTION
    KOSMIC_LAMBDA=KOKKOS_LAMBDA
    KOSMIC_MATH_HEADER="Kosmic/Backends/Kokkos/KokkosMath.h"
)
