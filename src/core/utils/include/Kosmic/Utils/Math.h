#pragma once

#include <Kosmic/Utils/Portability.h>

/// Device-portable scalar math.
///
/// Default: standard C++. A backend may substitute its own implementation
/// by defining KOSMIC_MATH_HEADER at build level, e.g.
///   KOSMIC_MATH_HEADER=<Kosmic/Backends/Kokkos/KokkosMath.h>
/// That header must define the same functions in kosmic::core::utils::math.
#ifdef KOSMIC_MATH_HEADER
#include KOSMIC_MATH_HEADER
#else

#include <cmath>

namespace kosmic::core::utils::math {

KOSMIC_FUNCTION inline double floor(double x) { return std::floor(x); }

/// Rounds half away from zero (matches std::round).
KOSMIC_FUNCTION inline double round(double x) { return std::round(x); }

inline bool isFinite(double x) { return std::isfinite(x); }  // host-only

} // namespace kosmic::core::utils::math

#endif
