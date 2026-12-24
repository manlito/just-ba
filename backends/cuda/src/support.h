#pragma once

// Shared by the CUDA backend's sources: error checks and device pointers.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "jba/gpu/device.h"

namespace jba::cuda {

// The text of a CUDA error. cudaGetErrorString can return null: CUDA 13.4's static runtime does for
// cudaErrorInsufficientDriver (a driver older than the runtime), so the name, then the code, stands in.
inline std::string error_text(cudaError_t e) {
  if (const char* s = cudaGetErrorString(e)) return s;
  if (const char* s = cudaGetErrorName(e)) return s;
  return "error " + std::to_string(static_cast<int>(e));
}

inline void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("cuda: ") + what + ": " + error_text(e));
}

// The same, for an allocation: out of memory is DoesNotFit (LinearSolverType::Auto
// can then take the iterative solver, D102).
inline void check_alloc(cudaError_t e, std::size_t bytes) {
  if (e == cudaErrorMemoryAllocation) {
    cudaGetLastError();  // not sticky; clear it
    throw gpu::DoesNotFit("cuda: out of device memory (allocation of " + std::to_string(bytes) + " bytes)");
  }
  check(e, "allocation");
}

template <typename T = void>
T* device_ptr(const gpu::Buffer& b) {
  return reinterpret_cast<T*>(static_cast<std::uintptr_t>(b.address));
}

// Device memory of one owner, freed with it.
class DeviceMemory {
 public:
  explicit DeviceMemory(std::size_t bytes) { check_alloc(cudaMalloc(&p_, bytes > 0 ? bytes : 1), bytes); }
  ~DeviceMemory() { cudaFree(p_); }
  DeviceMemory(const DeviceMemory&) = delete;
  DeviceMemory& operator=(const DeviceMemory&) = delete;
  // The array at a Layout's offset.
  template <typename T>
  T* at(std::size_t offset) const {
    return reinterpret_cast<T*>(static_cast<char*>(p_) + offset);
  }

 private:
  void* p_ = nullptr;
};

// Pinned host memory of one owner.
class PinnedMemory {
 public:
  explicit PinnedMemory(std::size_t bytes) { check_alloc(cudaMallocHost(&p_, bytes > 0 ? bytes : 1), bytes); }
  ~PinnedMemory() { cudaFreeHost(p_); }
  PinnedMemory(const PinnedMemory&) = delete;
  PinnedMemory& operator=(const PinnedMemory&) = delete;
  // The array at a Layout's offset.
  template <typename T>
  T* at(std::size_t offset) const {
    return reinterpret_cast<T*>(static_cast<char*>(p_) + offset);
  }

 private:
  void* p_ = nullptr;
};

// Consecutive arrays in one block of memory: offsets first, then the block.
class Layout {
 public:
  template <typename T>
  std::size_t add(std::size_t count) {
    const std::size_t at = bytes_;
    bytes_ += (count * sizeof(T) + 255) / 256 * 256;
    return at;
  }
  std::size_t bytes() const { return bytes_; }

 private:
  std::size_t bytes_ = 0;
};

// matrix_cg.cu (D176), point_side.cu and tile_lists.cu (D175).
std::unique_ptr<gpu::MatrixSolver> make_matrix_solver(const std::vector<jba_gpu::FBlockDesc>& blocks,
                                                      const std::vector<jba_gpu::Tile>& tiles, cudaStream_t stream);
std::unique_ptr<gpu::PointSide> make_point_side(const gpu::PointSideData& data, cudaStream_t stream);
void list_tiles(const gpu::TileListInput& in, cudaStream_t stream,
                const std::function<gpu::Buffer(std::size_t)>& alloc, gpu::Buffer* entries,
                std::vector<gpu::TileCount>* tiles);

}  // namespace jba::cuda
