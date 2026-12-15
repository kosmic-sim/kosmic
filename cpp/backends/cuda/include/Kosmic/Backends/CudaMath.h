#pragma once

#include <Kosmic/Utils/Portability.h>
#include <cmath>

namespace kosmic::utils::math {

KOSMIC_FUNCTION inline double floor(double x) { return ::floor(x); }
KOSMIC_FUNCTION inline double round(double x) { return ::round(x); }
KOSMIC_FUNCTION inline double sqrt(double x) { return ::sqrt(x); }
KOSMIC_FUNCTION inline double log(double x) { return ::log(x); }
KOSMIC_FUNCTION inline double exp(double x) { return ::exp(x); }
KOSMIC_FUNCTION inline double sin(double x) { return ::sin(x); }
KOSMIC_FUNCTION inline double cos(double x) { return ::cos(x); }
inline bool isFinite(double x) { return std::isfinite(x); }

}  // namespace kosmic::utils::math
