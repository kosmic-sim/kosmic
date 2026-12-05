find_package(MPI REQUIRED COMPONENTS CXX)

kosmic_add_header_module(KosmicMpi Mpi Kosmic::Context MPI::MPI_CXX)
