add_executable(kosmic-abelian-higgs-demo main.cpp)

target_link_libraries(kosmic-abelian-higgs-demo
  PRIVATE
    Kosmic::AbelianHiggs
    Kosmic::Friedmann
    Kosmic::Setup
    Kosmic::Simulation
    Kosmic::Context
    Kosmic::Evolution
    Kosmic::Configuration
    Kosmic::Spacetime
    Kosmic::Operators
    Kosmic::Law
    Kosmic::Lattice
    Kosmic::Execution
    Kosmic::Strategy
    Kosmic::Theory
    Kosmic::Utils
    Kosmic::Stage
)
