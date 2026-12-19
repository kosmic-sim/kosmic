find_package(CUDAToolkit REQUIRED)

add_library(kosmic_cuda_portability INTERFACE)
add_library(Kosmic::CudaPortability ALIAS kosmic_cuda_portability)
target_include_directories(kosmic_cuda_portability INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_definitions(kosmic_cuda_portability INTERFACE
  KOSMIC_PORTABILITY_HEADER=<Kosmic/Backends/CudaPortability.h>
  KOSMIC_MATH_HEADER=<Kosmic/Backends/CudaMath.h>
)

add_library(kosmic_backend_cuda INTERFACE)
add_library(Kosmic::Backends::CUDA ALIAS kosmic_backend_cuda)
target_include_directories(kosmic_backend_cuda INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(kosmic_backend_cuda INTERFACE
  Kosmic::CudaPortability
  Kosmic::Execution
  Kosmic::Context
  CUDA::cudart
)
target_compile_definitions(kosmic_backend_cuda INTERFACE KOSMIC_WITH_CUDA=1)
target_compile_features(kosmic_backend_cuda INTERFACE cxx_std_20)

if(KOSMIC_MONOREPO_INSTALL)
  set_target_properties(kosmic_cuda_portability PROPERTIES EXPORT_NAME CudaPortability)
  set_target_properties(kosmic_backend_cuda PROPERTIES EXPORT_NAME backend_cuda)
  install(TARGETS kosmic_cuda_portability kosmic_backend_cuda EXPORT KosmicTargets)
  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )
endif()
