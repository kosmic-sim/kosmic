find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(kosmic_backend_openmp INTERFACE)
add_library(Kosmic::Backends::OpenMP ALIAS kosmic_backend_openmp)
target_include_directories(kosmic_backend_openmp INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(kosmic_backend_openmp INTERFACE Kosmic::Execution Kosmic::Context OpenMP::OpenMP_CXX)
target_compile_definitions(kosmic_backend_openmp INTERFACE KOSMIC_WITH_OPENMP=1)
target_compile_features(kosmic_backend_openmp INTERFACE cxx_std_20)

if(KOSMIC_MONOREPO_INSTALL)
  set_target_properties(kosmic_backend_openmp PROPERTIES EXPORT_NAME backend_openmp)
  install(TARGETS kosmic_backend_openmp EXPORT KosmicTargets)
  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )
endif()
