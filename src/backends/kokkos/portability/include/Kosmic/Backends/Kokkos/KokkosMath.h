#pragma once

#include <Kokkos_Core.hpp>

#include <cmath>

/// Device-portable scalar math for Kokkos builds; substitutes the default
/// implementation in Kosmic/Utils/Math.h (selected via KOSMIC_MATH_HEADER).
/// Defines the complete kosmic::utils::math interface (pi is provided by
/// Math.h itself).
namespace kosmic::utils::math {

KOKKOS_INLINE_FUNCTION double floor(double x) { return Kokkos::floor(x); }

/// Rounds half away from zero (matches std::round).
KOKKOS_INLINE_FUNCTION double round(double x) { return Kokkos::round(x); }

KOKKOS_INLINE_FUNCTION double sqrt(double x) { return Kokkos::sqrt(x); }
KOKKOS_INLINE_FUNCTION double log(double x) { return Kokkos::log(x); }
KOKKOS_INLINE_FUNCTION double exp(double x) { return Kokkos::exp(x); }
KOKKOS_INLINE_FUNCTION double sin(double x) { return Kokkos::sin(x); }
KOKKOS_INLINE_FUNCTION double cos(double x) { return Kokkos::cos(x); }

/// Host-only: used for validation before any kernel runs.
inline bool isFinite(double x) { return std::isfinite(x); }

} // namespace kosmic::utils::math
