add_library(kodat_kosmic_adapter INTERFACE)
add_library(kodat::kosmic_adapter ALIAS kodat_kosmic_adapter)
target_include_directories(kodat_kosmic_adapter
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(kodat_kosmic_adapter INTERFACE cxx_std_20)
if(TARGET kodat::hdf5)
  target_link_libraries(kodat_kosmic_adapter INTERFACE kodat::hdf5)
else()
  target_link_libraries(kodat_kosmic_adapter INTERFACE kodat::schema)
endif()

if(KOSMIC_MONOREPO_INSTALL)
  set_target_properties(kodat_kosmic_adapter PROPERTIES EXPORT_NAME kodat_kosmic_adapter)
  install(TARGETS kodat_kosmic_adapter EXPORT KosmicTargets)
  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )
endif()
