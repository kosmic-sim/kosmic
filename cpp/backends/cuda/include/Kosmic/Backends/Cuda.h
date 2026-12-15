#pragma once

#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Execution/Backend.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Utils/Portability.h>
#include <Kosmic/Utils/Range.h>

#if defined(__CUDACC__) || __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define KOSMIC_CUDA_HEADERS_AVAILABLE 1
#else
#define KOSMIC_CUDA_HEADERS_AVAILABLE 0
#endif

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace kosmic::backends::cuda {

#if KOSMIC_CUDA_HEADERS_AVAILABLE

inline void checkCuda(cudaError_t err, const char* context) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("Kosmic CUDA error in ") + context + ": " +
                             cudaGetErrorString(err));
  }
}

namespace detail {

template <typename F>
__global__ void parallelForKernel(std::size_t begin, std::size_t count, F f) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (idx < count) {
    f(begin + idx);
  }
}

template <typename F>
__global__ void parallelSumKernel(std::size_t begin, std::size_t count, F f, double* blockSums) {
  extern __shared__ double sdata[];
  const unsigned int tid = threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
  std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + tid;

  double local = 0.0;
  for (; i < count; i += stride) {
    local += f(begin + i);
  }
  sdata[tid] = local;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    blockSums[blockIdx.x] = sdata[0];
  }
}

}  // namespace detail

/// Device-memory buffer with reference-counted handle semantics matching StorageHandle
/// and HostCopyableBuffer, plus readHost() for SelfConsistentBackground.
template <typename T>
class CudaBuffer {
public:
  CudaBuffer() = default;

  CudaBuffer(std::string_view label, std::size_t n) : size_(n), label_(label) {
    if (n > 0) {
      T* ptr = nullptr;
      checkCuda(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
      checkCuda(cudaMemset(ptr, 0, n * sizeof(T)), "cudaMemset");
      raw_ = ptr;
      owner_ = std::shared_ptr<void>(ptr, [](void* p) {
        if (p) cudaFree(p);
      });
    }
  }

  KOSMIC_FUNCTION std::size_t size() const noexcept { return size_; }
  std::string_view label() const noexcept { return label_; }

  KOSMIC_FUNCTION T& operator[](std::size_t i) const noexcept { return raw_[i]; }

  CudaBuffer clone() const {
    CudaBuffer copy(label_, size_);
    if (size_ > 0) {
      checkCuda(cudaMemcpy(copy.raw_, raw_, size_ * sizeof(T), cudaMemcpyDeviceToDevice),
                "CudaBuffer::clone");
    }
    return copy;
  }

  void copyToHost(std::size_t first, std::size_t count, T* dst) const {
    checkRange(first, count);
    if (count == 0) return;
    checkCuda(cudaMemcpy(dst, raw_ + first, count * sizeof(T), cudaMemcpyDeviceToHost),
              "CudaBuffer::copyToHost");
  }

  void copyFromHost(std::size_t first, std::size_t count, const T* src) const {
    checkRange(first, count);
    if (count == 0) return;
    checkCuda(cudaMemcpy(raw_ + first, src, count * sizeof(T), cudaMemcpyHostToDevice),
              "CudaBuffer::copyFromHost");
  }

  T readHost(std::size_t index) const {
    T out{};
    copyToHost(index, 1, &out);
    return out;
  }

  T* data() const noexcept { return raw_; }

private:
  void checkRange(std::size_t first, std::size_t count) const {
    if (first > size_ || count > size_ - first) {
      throw std::out_of_range("CudaBuffer: range exceeds buffer size");
    }
  }

  T* raw_ = nullptr;
  std::shared_ptr<void> owner_;
  std::size_t size_ = 0;
  std::string label_;
};

struct CudaMemory {
  template <typename T>
  using Buffer = CudaBuffer<T>;

  template <typename T>
  static Buffer<T> allocate(std::string_view label, std::size_t n) {
    return Buffer<T>(label, n);
  }
};

class CudaExecution {
public:
  explicit CudaExecution(int deviceId = 0, unsigned int blockSize = 256, cudaStream_t stream = nullptr)
      : deviceId_(deviceId), blockSize_(blockSize), stream_(stream) {
    checkCuda(cudaSetDevice(deviceId_), "CudaExecution::cudaSetDevice");
  }

  template <typename F>
  void parallelFor(core::utils::Range r, const F& f) const {
    const std::size_t count = r.size();
    if (count == 0) return;
    const unsigned int gridSize =
        static_cast<unsigned int>((count + blockSize_ - 1) / blockSize_);
    detail::parallelForKernel<<<gridSize, blockSize_, 0, stream_>>>(r.begin, count, f);
    checkCuda(cudaGetLastError(), "CudaExecution::parallelFor launch");
  }

  template <typename F>
  double parallelSum(core::utils::Range r, const F& f) const {
    const std::size_t count = r.size();
    if (count == 0) return 0.0;
    const unsigned int gridSize = static_cast<unsigned int>(
        std::min<std::size_t>(1024, (count + blockSize_ - 1) / blockSize_));
    CudaBuffer<double> dSums("cuda_reduction_sums", gridSize);
    detail::parallelSumKernel<<<gridSize, blockSize_, blockSize_ * sizeof(double), stream_>>>(
        r.begin, count, f, dSums.data());
    checkCuda(cudaGetLastError(), "CudaExecution::parallelSum launch");
    fence();
    std::vector<double> hSums(gridSize, 0.0);
    dSums.copyToHost(0, gridSize, hSums.data());
    double total = 0.0;
    for (double v : hSums) total += v;
    return total;
  }

  void fence() const {
    if (stream_) {
      checkCuda(cudaStreamSynchronize(stream_), "CudaExecution::cudaStreamSynchronize");
    } else {
      checkCuda(cudaDeviceSynchronize(), "CudaExecution::cudaDeviceSynchronize");
    }
  }

  int deviceId() const noexcept { return deviceId_; }
  cudaStream_t stream() const noexcept { return stream_; }

private:
  int deviceId_ = 0;
  unsigned int blockSize_ = 256;
  cudaStream_t stream_ = nullptr;
};

#endif  // KOSMIC_CUDA_HEADERS_AVAILABLE

}  // namespace kosmic::backends::cuda

#if KOSMIC_CUDA_HEADERS_AVAILABLE
namespace kosmic::core::execution {

template <>
struct Accessible<kosmic::backends::cuda::CudaExecution, kosmic::backends::cuda::CudaMemory>
    : std::true_type {};

}  // namespace kosmic::core::execution

namespace kosmic::backends::cuda {

using CudaBackend =
    core::execution::Backend<CudaExecution, CudaMemory, core::execution::SingleProcess>;

template <std::size_t D>
using CudaContext = core::context::SingleProcessContext<CudaBackend, D>;

inline CudaBackend makeCudaBackend(int deviceId = 0, unsigned int blockSize = 256) {
  return CudaBackend(CudaExecution(deviceId, blockSize), core::execution::SingleProcess{});
}

}  // namespace kosmic::backends::cuda
#endif
