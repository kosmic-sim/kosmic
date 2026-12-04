#pragma once

/// Annotation for functions callable from host and device kernels.
///
/// Empty in standard C++ builds. A device backend defines it at build level:
///   target_compile_definitions(KosmicKokkos INTERFACE
///       KOSMIC_FUNCTION=KOKKOS_FUNCTION)
///
/// Not `inline`: in-class member definitions are implicitly inline, and
/// header-defined free functions add `inline` explicitly, so the annotation
/// never duplicates it. Each backend must verify its annotation/`inline`
/// combination on its supported compilers.
#ifndef KOSMIC_FUNCTION
#define KOSMIC_FUNCTION
#endif
