# Registers one test executable per source file.
function(kosmic_add_test name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE ${ARGN})
  add_test(NAME ${name} COMMAND ${name})
endfunction()

kosmic_add_test(FieldCompilation
  core/theory/FieldCompilation.cc
  Kosmic::Theory)

kosmic_add_test(HandleSemantics
  core/execution/HandleSemantics.cc
  Kosmic::Execution)

kosmic_add_test(PipelineAliasing
  core/strategy/PipelineAliasing.cc
  Kosmic::Strategy)

kosmic_add_test(DecompositionAndLocalLattice
  core/lattice/DecompositionAndLocalLattice.cc
  Kosmic::Lattice)

kosmic_add_test(FieldStorage
  core/configuration/FieldStorage.cc
  Kosmic::Configuration)

kosmic_add_test(FieldConfiguration
  core/configuration/FieldConfiguration.cc
  Kosmic::Configuration)
