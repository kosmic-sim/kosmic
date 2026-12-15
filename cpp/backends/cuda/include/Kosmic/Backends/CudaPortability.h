#pragma once

#if defined(__CUDACC__)
#define KOSMIC_FUNCTION __host__ __device__
#define KOSMIC_LAMBDA [=] __host__ __device__
#else
#define KOSMIC_FUNCTION
#define KOSMIC_LAMBDA [=]
#endif
