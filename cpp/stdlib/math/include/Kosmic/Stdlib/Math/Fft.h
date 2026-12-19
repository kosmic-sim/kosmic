#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <mutex>
#include <numbers>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(KOSMIC_WITH_FFTW3) && __has_include(<fftw3.h>)
#include <fftw3.h>
#define KOSMIC_FFTW3_ENABLED 1
#else
#define KOSMIC_FFTW3_ENABLED 0
#endif

namespace kosmic::stdlib::math {

/// Unified 1D/3D FFT utilities for Kosmic Stdlib diagnostics, GW TT-projection,
/// GRF initial conditions, and split-step spectral evolvers.
///
/// Performance features:
///   - Precomputed & cached bit-reversal and twiddle-factor tables per transform size
///     (avoids trigonometric calls inside inner butterfly loops).
///   - OpenMP-parallelized 1D pencil sweeps along X, Y, and Z axes for 3D grids.
///   - Optional FFTW3 fast-path when compiled with -DKOSMIC_WITH_FFTW3.
///   - Automatic O(N^2) DFT fallback for non-power-of-two extents when FFTW3 is absent.
namespace fft {

inline bool isPowerOfTwo(std::size_t n) noexcept { return n > 0 && (n & (n - 1)) == 0; }

struct Radix2Plan {
  std::size_t n = 0;
  std::vector<std::size_t> bitrev;
  std::vector<std::complex<double>> twiddlesFwd;
  std::vector<std::complex<double>> twiddlesInv;

  explicit Radix2Plan(std::size_t size) : n(size), bitrev(size, 0) {
    for (std::size_t i = 1, j = 0; i < n; ++i) {
      std::size_t bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      bitrev[i] = j;
    }
    twiddlesFwd.reserve(n);
    twiddlesInv.reserve(n);
    for (std::size_t len = 2; len <= n; len <<= 1) {
      const std::size_t half = len >> 1;
      const double baseAng = 2.0 * std::numbers::pi / static_cast<double>(len);
      for (std::size_t j = 0; j < half; ++j) {
        const double ang = baseAng * static_cast<double>(j);
        const double c = std::cos(ang);
        const double s = std::sin(ang);
        twiddlesFwd.emplace_back(c, -s);
        twiddlesInv.emplace_back(c, s);
      }
    }
  }
};

inline const Radix2Plan& cachedRadix2Plan(std::size_t n) {
  static std::mutex mu;
  static std::unordered_map<std::size_t, Radix2Plan> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(n);
  if (it == cache.end()) {
    it = cache.emplace(n, Radix2Plan(n)).first;
  }
  return it->second;
}

inline void fft1dInPlace(std::complex<double>* data, std::size_t n, std::size_t stride,
                         bool inverse) {
  if (n <= 1) return;
  if (!isPowerOfTwo(n)) {
    std::vector<std::complex<double>> tmp(n);
    const double sign = inverse ? 1.0 : -1.0;
    const double twoPiOverN = sign * 2.0 * std::numbers::pi / static_cast<double>(n);
    for (std::size_t k = 0; k < n; ++k) {
      std::complex<double> acc(0.0, 0.0);
      for (std::size_t j = 0; j < n; ++j) {
        const double ang = twoPiOverN * static_cast<double>(k * j);
        acc += data[j * stride] * std::complex<double>(std::cos(ang), std::sin(ang));
      }
      tmp[k] = acc;
    }
    for (std::size_t k = 0; k < n; ++k) data[k * stride] = tmp[k];
    if (inverse) {
      const double invN = 1.0 / static_cast<double>(n);
      for (std::size_t k = 0; k < n; ++k) data[k * stride] *= invN;
    }
    return;
  }

  const Radix2Plan& plan = cachedRadix2Plan(n);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t j = plan.bitrev[i];
    if (i < j) {
      std::swap(data[i * stride], data[j * stride]);
    }
  }

  const auto& tw = inverse ? plan.twiddlesInv : plan.twiddlesFwd;
  std::size_t twOffset = 0;
  for (std::size_t len = 2; len <= n; len <<= 1) {
    const std::size_t half = len >> 1;
    for (std::size_t i = 0; i < n; i += len) {
      for (std::size_t j = 0; j < half; ++j) {
        const std::complex<double> u = data[(i + j) * stride];
        const std::complex<double> v = data[(i + j + half) * stride] * tw[twOffset + j];
        data[(i + j) * stride] = u + v;
        data[(i + j + half) * stride] = u - v;
      }
    }
    twOffset += half;
  }

  if (inverse) {
    const double invN = 1.0 / static_cast<double>(n);
    for (std::size_t i = 0; i < n; ++i) data[i * stride] *= invN;
  }
}

/// 3D complex-to-complex FFT on row-major buffer with axis-0 (x) fastest:
///   index(x, y, z) = x + nx * (y + ny * z).
inline void fft3dInPlace(std::vector<std::complex<double>>& buf,
                         const std::array<std::size_t, 3>& ext,
                         bool inverse = false) {
  const std::size_t nx = ext[0];
  const std::size_t ny = ext[1];
  const std::size_t nz = ext[2];
  if (nx * ny * nz == 0) return;

#if KOSMIC_FFTW3_ENABLED
  {
    auto* ptr = reinterpret_cast<fftw_complex*>(buf.data());
    // FFTW row-major order expects slowest dimension first: (nz, ny, nx).
    fftw_plan p = fftw_plan_dft_3d(static_cast<int>(nz), static_cast<int>(ny), static_cast<int>(nx),
                                   ptr, ptr, inverse ? FFTW_BACKWARD : FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_execute(p);
    fftw_destroy_plan(p);
    if (inverse) {
      const double invTotal = 1.0 / static_cast<double>(nx * ny * nz);
      #pragma omp parallel for schedule(static)
      for (std::size_t i = 0; i < buf.size(); ++i) buf[i] *= invTotal;
    }
    return;
  }
#endif

  // Warm the cached plans on the main thread before entering parallel regions.
  if (isPowerOfTwo(nx)) (void)cachedRadix2Plan(nx);
  if (isPowerOfTwo(ny)) (void)cachedRadix2Plan(ny);
  if (isPowerOfTwo(nz)) (void)cachedRadix2Plan(nz);

  // Axis 0 (x): contiguous stride-1 pencils
  #pragma omp parallel for collapse(2) schedule(static)
  for (std::size_t z = 0; z < nz; ++z) {
    for (std::size_t y = 0; y < ny; ++y) {
      fft1dInPlace(&buf[(z * ny + y) * nx], nx, 1, inverse);
    }
  }

  // Axis 1 (y): stride-nx pencils
  #pragma omp parallel for collapse(2) schedule(static)
  for (std::size_t z = 0; z < nz; ++z) {
    for (std::size_t x = 0; x < nx; ++x) {
      fft1dInPlace(&buf[z * ny * nx + x], ny, nx, inverse);
    }
  }

  // Axis 2 (z): stride-(nx*ny) pencils
  #pragma omp parallel for collapse(2) schedule(static)
  for (std::size_t y = 0; y < ny; ++y) {
    for (std::size_t x = 0; x < nx; ++x) {
      fft1dInPlace(&buf[y * nx + x], nz, nx * ny, inverse);
    }
  }
}

}  // namespace fft
}  // namespace kosmic::stdlib::math
