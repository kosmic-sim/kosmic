#include "Kosmic/RuntimeInfo.h"

#ifndef KOSMIC_VERSION_STRING
#define KOSMIC_VERSION_STRING "2.0.0"
#endif

#ifndef KOSMIC_INSTALL_PREFIX_STRING
#define KOSMIC_INSTALL_PREFIX_STRING ""
#endif

namespace kosmic {

std::string_view version() noexcept {
  return KOSMIC_VERSION_STRING;
}

BuildInfo buildInfo() noexcept {
  return BuildInfo{
      .version = KOSMIC_VERSION_STRING,
      .installPrefix = KOSMIC_INSTALL_PREFIX_STRING,
      .withHdf5 =
#ifdef KOSMIC_BUILT_WITH_HDF5
          true,
#else
          false,
#endif
      .withOpenMP =
#ifdef KOSMIC_BUILT_WITH_OPENMP
          true,
#else
          false,
#endif
      .withCuda =
#ifdef KOSMIC_BUILT_WITH_CUDA
          true,
#else
          false,
#endif
      .withKokkos =
#ifdef KOSMIC_BUILT_WITH_KOKKOS
          true,
#else
          false,
#endif
      .withMpi =
#ifdef KOSMIC_BUILT_WITH_MPI
          true,
#else
          false,
#endif
  };
}

}  // namespace kosmic
