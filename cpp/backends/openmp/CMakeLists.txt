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
