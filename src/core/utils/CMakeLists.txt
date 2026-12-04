add_library(KosmicUtils INTERFACE)
add_library(Kosmic::Utils ALIAS KosmicUtils)

target_include_directories(KosmicUtils
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_features(KosmicUtils INTERFACE cxx_std_20)
