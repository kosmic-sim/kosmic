#pragma once

#include <Kokkos_Core.hpp>
#include <cmath>

namespace kosmic::utils::math {

KOSMIC_FUNCTION inline double floor(double x) { return Kokkos::floor(x); }
KOSMIC_FUNCTION inline double round(double x) { return Kokkos::round(x); }
KOSMIC_FUNCTION inline double sqrt(double x) { return Kokkos::sqrt(x); }
KOSMIC_FUNCTION inline double log(double x) { return Kokkos::log(x); }
KOSMIC_FUNCTION inline double exp(double x) { return Kokkos::exp(x); }
KOSMIC_FUNCTION inline double sin(double x) { return Kokkos::sin(x); }
KOSMIC_FUNCTION inline double cos(double x) { return Kokkos::cos(x); }
inline bool isFinite(double x) { return std::isfinite(x); }

}  // namespace kosmic::utils::math
