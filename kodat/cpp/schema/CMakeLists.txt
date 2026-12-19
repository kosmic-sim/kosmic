add_library(kodat_schema INTERFACE)
add_library(kodat::schema ALIAS kodat_schema)
target_include_directories(kodat_schema
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(kodat_schema INTERFACE cxx_std_20)

if(KOSMIC_MONOREPO_INSTALL)
  set_target_properties(kodat_schema PROPERTIES EXPORT_NAME kodat_schema)
  install(TARGETS kodat_schema EXPORT KosmicTargets)
  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )
endif()
