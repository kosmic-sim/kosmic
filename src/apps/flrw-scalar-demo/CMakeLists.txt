add_executable(kosmic-flrw-scalar-demo main.cpp)

target_link_libraries(kosmic-flrw-scalar-demo
  PRIVATE
    Kosmic::Scalar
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
