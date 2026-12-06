add_executable(kosmic-scalar-demo main.cpp)

target_link_libraries(kosmic-scalar-demo
  PRIVATE
    Kosmic::Scalar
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
    Kosmic::Context
    Kosmic::Strategy
    Kosmic::Theory
    Kosmic::Utils
    Kosmic::Stage
)
