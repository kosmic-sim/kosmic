#pragma once

#include <string_view>

namespace kosmic {

struct BuildInfo {
  std::string_view version;
  std::string_view installPrefix;
  bool withHdf5;
  bool withOpenMP;
  bool withCuda;
  bool withKokkos;
  bool withMpi;
};

std::string_view version() noexcept;
BuildInfo buildInfo() noexcept;

}  // namespace kosmic
