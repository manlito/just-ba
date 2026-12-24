// iterative_schur's conjugate gradients on the formed reduced camera matrix, on the
// device (D176): gpu::MatrixSolver. The loop of cpu::pcg (jba/cpu/reduced.h) in double,
// with its preconditioner, residual resets and stopping test, on the tiles as the
// kernels left them.
//
// Every sum has a fixed order: a row's tiles in chunks, a chunk's in order, then the
// chunks in order; a dot product in units of kUnit unknowns, each one group with a
// fixed tree, then the units in order.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "prelude.cuh"
#include "jba/gpu/layout.h"
#include "support.h"

namespace jba::cuda {
namespace {

using u32 = std::uint32_t;

constexpr unsigned kGroup = 256;
constexpr unsigned kUnit = 2048;      // unknowns per group of a dot product
constexpr unsigned kChunkTiles = 16;  // tiles per partial sum of a row
constexpr unsigned kRows = jba_gpu::kMaxParams;
constexpr int kResetPeriod = 10;  // cpu::kResidualResetPeriod

// A tile in a block row: the row's own (rows of the tile), its transpose, or the
// diagonal one, whose upper half stands for both.
enum Side : u32 { kOwn = 0, kTransposed = 1, kDiagonal = 2 };
struct RowTile {
  u32 voff, x, size, side;  // its values, the other block's first unknown and size
};
struct RowChunk {
  u32 t0, t1, rows;  // row tiles, the row block's size
};
struct Unknown {
  u32 c0, c1, row;           // the chunks of its block row, its row in the block
  u32 block, size, pinv;     // the block's first unknown and size, its P^-1
};

struct CgState {
  double rho, rho_prev, alpha, beta, Q0, eta;
  int min_it, max_it, done, ok, indefinite, iterations;
};

struct Cg {
  const float *tiles, *b;
  const RowTile* row_tiles;
  const RowChunk* chunks;
  const Unknown* unknowns;
  double *x, *r, *z, *p, *q, *pinv, *partial, *sums;
  CgState* s;
  unsigned n, nchunks, units;
};

__device__ inline unsigned item_index() { return blockIdx.x * blockDim.x + threadIdx.x; }

struct Block {
  u32 offset, size, pinv, voff;  // voff: its diagonal tile
};

// P^-1 per block (cpu::spd_inverse); a block that is not positive definite ends the solve.
__global__ void invert_blocks(const Cg g, const Block* blocks, unsigned nb) {
  const unsigned at = item_index();
  if (at >= nb) return;
  const Block B = blocks[at];
  const int n = static_cast<int>(B.size);
  constexpr int M = jba_gpu::kMaxParams;
  double L[M * M], Li[M * M];
  const float* v = g.tiles + B.voff;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j <= i; ++j) {
      double s = static_cast<double>(v[j * n + i]);
      for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
      if (i == j) {
        if (!(s > 0) || isinf(s)) {
          atomicExch(&g.s->ok, 0);
          atomicExch(&g.s->done, 1);
          return;
        }
        L[i * n + i] = sqrt(s);
      } else {
        L[i * n + j] = s / L[j * n + j];
      }
    }
  for (int i = 0; i < n; ++i) {
    Li[i * n + i] = 1 / L[i * n + i];
    for (int j = 0; j < i; ++j) {
      double s = 0;
      for (int k = j; k < i; ++k) s -= L[i * n + k] * Li[k * n + j];
      Li[i * n + j] = s / L[i * n + i];
    }
  }
  double* P = g.pinv + B.pinv;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j <= i; ++j) {
      double s = 0;
      for (int k = i; k < n; ++k) s += Li[k * n + i] * Li[k * n + j];
      P[i * n + j] = P[j * n + i] = s;
    }
}

// Runs f over each unit's unknowns and leaves the sum of its values in sums; the last
// step, which needs the whole sum, follows in the same group when there is one unit.
template <typename F, typename Then>
__device__ inline void unit_sum(const Cg& g, F f, Then then) {
  __shared__ double buf[kGroup];
  const unsigned i = threadIdx.x, u = blockIdx.x;
  const unsigned end = min(g.n, (u + 1) * kUnit);
  double acc = 0;
  for (unsigned c = u * kUnit + i; c < end; c += kGroup) acc += f(c);
  buf[i] = acc;
  __syncthreads();
  for (unsigned w = kGroup / 2; w > 0; w /= 2) {
    if (i < w) buf[i] += buf[i + w];
    __syncthreads();
  }
  if (i != 0) return;
  if (g.units == 1) then(*g.s, buf[0]);
  else g.sums[u] = buf[0];
}

__device__ inline double total(const Cg& g) {
  double t = 0;
  for (unsigned u = 0; u < g.units; ++u) t += g.sums[u];
  return t;
}

// What follows each dot product: cpu::pcg's decisions.
__device__ inline void end_loop(CgState& s, int it) {
  s.iterations = it;
  s.done = 1;
}
struct AfterNorm {
  __device__ static void run(CgState& s, double bb, int) {
    if (sqrt(bb) == 0) end_loop(s, 0);
  }
};
struct AfterRho {
  __device__ static void run(CgState& s, double rho, int it) {
    if (rho == 0) return end_loop(s, it);  // exact solution
    s.rho = rho;
    if (!isfinite(rho)) {
      s.ok = 0;
      return end_loop(s, it);
    }
    s.beta = 0;
    if (it == 1) return;
    s.beta = rho / s.rho_prev;
    if (!isfinite(s.beta) || s.beta == 0) {
      s.ok = 0;
      end_loop(s, it);
    }
  }
};
struct AfterCurvature {
  __device__ static void run(CgState& s, double pq, int it) {
    if (!(pq > 0) || isinf(pq)) {
      s.indefinite = 1;
      return end_loop(s, it);
    }
    s.alpha = s.rho / pq;
  }
};
struct AfterModel {
  __device__ static void run(CgState& s, double xbr, int it) {
    const double Q1 = -xbr;
    const double zeta = it * (Q1 - s.Q0) / Q1;
    s.Q0 = Q1;
    s.rho_prev = s.rho;
    if ((zeta < s.eta && it >= s.min_it) || it >= s.max_it) end_loop(s, it);
  }
};
template <typename After>
__global__ void decide(const Cg g, int it) {
  if (threadIdx.x == 0 && !g.s->done) After::run(*g.s, total(g), it);
}

// x = 0, r = b, and b . b.
__global__ void start(const Cg g) {
  if (g.s->done) return;
  unit_sum(
      g,
      [&](unsigned c) {
        const double b = static_cast<double>(g.b[c]);
        g.x[c] = 0;
        g.r[c] = b;
        return b * b;
      },
      [](CgState& s, double v) { AfterNorm::run(s, v, 0); });
}

// z = P^-1 r, and r . z.
__global__ void precondition(const Cg g, int it) {
  if (g.s->done) return;
  unit_sum(
      g,
      [&](unsigned c) {
        const Unknown U = g.unknowns[c];
        const double* P = g.pinv + U.pinv + U.row * U.size;
        double v = 0;
        for (u32 j = 0; j < U.size; ++j) v += P[j] * g.r[U.block + j];
        g.z[c] = v;
        return g.r[c] * v;
      },
      [it](CgState& s, double v) { AfterRho::run(s, v, it); });
}

__global__ void direction(const Cg g, int it) {
  const unsigned c = item_index();
  if (c >= g.n || g.s->done) return;
  g.p[c] = it == 1 ? g.z[c] : g.z[c] + g.s->beta * g.p[c];
}

// One row of a chunk of a block row's tiles, times v.
__global__ void multiply(const Cg g, const double* v) {
  const unsigned at = item_index(), k = at / kRows, i = at % kRows;
  if (k >= g.nchunks || g.s->done) return;
  const RowChunk C = g.chunks[k];
  if (i >= C.rows) return;
  double sum = 0;
  for (u32 t = C.t0; t < C.t1; ++t) {
    const RowTile T = g.row_tiles[t];
    const float* m = g.tiles + T.voff;
    const double* y = v + T.x;
    if (T.side == kOwn)
      for (u32 j = 0; j < T.size; ++j) sum += static_cast<double>(m[i * T.size + j]) * y[j];
    else if (T.side == kTransposed)
      for (u32 j = 0; j < T.size; ++j) sum += static_cast<double>(m[j * C.rows + i]) * y[j];
    else
      for (u32 j = 0; j < T.size; ++j) sum += static_cast<double>(j < i ? m[j * T.size + i] : m[i * T.size + j]) * y[j];
  }
  g.partial[at] = sum;
}

__device__ inline double product_row(const Cg& g, unsigned c) {
  const Unknown U = g.unknowns[c];
  double v = 0;
  for (u32 k = U.c0; k < U.c1; ++k) v += g.partial[k * kRows + U.row];
  return v;
}

// q = S p, and p . q.
__global__ void curvature(const Cg g, int it) {
  if (g.s->done) return;
  unit_sum(
      g,
      [&](unsigned c) {
        const double q = product_row(g, c);
        g.q[c] = q;
        return g.p[c] * q;
      },
      [it](CgState& s, double v) { AfterCurvature::run(s, v, it); });
}

// x += alpha p, r -= alpha q, and x . (b + r).
__global__ void update(const Cg g, int it) {
  if (g.s->done) return;
  const double alpha = g.s->alpha;
  unit_sum(
      g,
      [&](unsigned c) {
        const double x = g.x[c] + alpha * g.p[c], r = g.r[c] - alpha * g.q[c];
        g.x[c] = x;
        g.r[c] = r;
        return x * (static_cast<double>(g.b[c]) + r);
      },
      [it](CgState& s, double v) { AfterModel::run(s, v, it); });
}

// The same in an iteration that resets the residual: x, then r = b - S x.
__global__ void update_x(const Cg g) {
  const unsigned c = item_index();
  if (c < g.n && !g.s->done) g.x[c] += g.s->alpha * g.p[c];
}
__global__ void reset(const Cg g, int it) {
  if (g.s->done) return;
  unit_sum(
      g,
      [&](unsigned c) {
        const double b = static_cast<double>(g.b[c]), r = b - product_row(g, c);
        g.r[c] = r;
        return g.x[c] * (b + r);
      },
      [it](CgState& s, double v) { AfterModel::run(s, v, it); });
}

__global__ void store(const Cg g, float* out) {
  const unsigned c = item_index();
  if (c < g.n) out[c] = static_cast<float>(g.x[c]);
}

class CudaMatrixSolver final : public gpu::MatrixSolver {
 public:
  CudaMatrixSolver(const std::vector<jba_gpu::FBlockDesc>& f, const std::vector<jba_gpu::Tile>& tiles,
                   cudaStream_t stream)
      : stream_(stream) {
    // Each block row's tiles, by increasing other block.
    std::vector<std::vector<RowTile>> rows(f.size());
    std::vector<Block> blocks(f.size());
    for (const auto& T : tiles) {
      const auto &A = f[T.a], &B = f[T.b];
      const auto ao = static_cast<u32>(A.offset), bo = static_cast<u32>(B.offset);
      const auto as = static_cast<u32>(A.size), bs = static_cast<u32>(B.size);
      if (T.a == T.b) {
        rows[T.a].push_back({T.voff, ao, as, kDiagonal});
        blocks[T.a] = {ao, as, static_cast<u32>(A.pinv_offset), T.voff};
      } else {
        rows[T.a].push_back({T.voff, bo, bs, kOwn});
        rows[T.b].push_back({T.voff, ao, as, kTransposed});
      }
    }
    std::vector<RowTile> row_tiles;
    std::vector<RowChunk> chunks;
    std::vector<Unknown> unknowns;
    std::size_t npinv = 0;
    for (std::size_t r = 0; r < f.size(); ++r) {
      std::sort(rows[r].begin(), rows[r].end(), [](const RowTile& a, const RowTile& b) { return a.x < b.x; });
      const auto c0 = static_cast<u32>(chunks.size()), size = static_cast<u32>(f[r].size);
      for (std::size_t t = 0; t < rows[r].size(); t += kChunkTiles) {
        const auto t0 = static_cast<u32>(row_tiles.size());
        const std::size_t end = std::min<std::size_t>(rows[r].size(), t + kChunkTiles);
        row_tiles.insert(row_tiles.end(), rows[r].begin() + static_cast<std::ptrdiff_t>(t),
                         rows[r].begin() + static_cast<std::ptrdiff_t>(end));
        chunks.push_back({t0, static_cast<u32>(row_tiles.size()), size});
      }
      for (u32 i = 0; i < size; ++i)
        unknowns.push_back({c0, static_cast<u32>(chunks.size()), i, static_cast<u32>(f[r].offset), size,
                            static_cast<u32>(f[r].pinv_offset)});
      npinv += static_cast<std::size_t>(size) * size;
    }
    nblocks_ = blocks.size();
    const std::size_t n = unknowns.size();
    g_.n = static_cast<unsigned>(n);
    g_.nchunks = static_cast<unsigned>(chunks.size());
    g_.units = (g_.n + kUnit - 1) / kUnit;
    Layout l;
    const std::size_t o_rt = l.add<RowTile>(row_tiles.size()), o_ch = l.add<RowChunk>(chunks.size()),
                      o_un = l.add<Unknown>(n), o_bl = l.add<Block>(nblocks_), o_x = l.add<double>(n),
                      o_r = l.add<double>(n), o_z = l.add<double>(n), o_p = l.add<double>(n), o_q = l.add<double>(n),
                      o_pi = l.add<double>(npinv), o_pa = l.add<double>(kRows * chunks.size()),
                      o_su = l.add<double>(g_.units), o_s = l.add<CgState>(1);
    memory_ = std::make_unique<DeviceMemory>(l.bytes());
    host_ = std::make_unique<PinnedMemory>(sizeof(CgState));
    state_ = host_->at<CgState>(0);
    const auto up = [&](auto* to, const auto& v) {
      if (!v.empty())
        check(cudaMemcpyAsync(to, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice, stream_), "upload");
    };
    up(memory_->at<RowTile>(o_rt), row_tiles);
    up(memory_->at<RowChunk>(o_ch), chunks);
    up(memory_->at<Unknown>(o_un), unknowns);
    up(memory_->at<Block>(o_bl), blocks);
    blocks_ = memory_->at<Block>(o_bl);
    g_.row_tiles = memory_->at<RowTile>(o_rt);
    g_.chunks = memory_->at<RowChunk>(o_ch);
    g_.unknowns = memory_->at<Unknown>(o_un);
    g_.x = memory_->at<double>(o_x);
    g_.r = memory_->at<double>(o_r);
    g_.z = memory_->at<double>(o_z);
    g_.p = memory_->at<double>(o_p);
    g_.q = memory_->at<double>(o_q);
    g_.pinv = memory_->at<double>(o_pi);
    g_.partial = memory_->at<double>(o_pa);
    g_.sums = memory_->at<double>(o_su);
    g_.s = memory_->at<CgState>(o_s);
  }

  ~CudaMatrixSolver() override { cudaStreamSynchronize(stream_); }

  bool solve(const gpu::Buffer& tile_vals, const gpu::Buffer& b, const gpu::Buffer& x, double eta, int min_it,
             int max_it, int* iterations) override {
    *iterations = 0;
    g_.tiles = device_ptr<float>(tile_vals);
    g_.b = device_ptr<float>(b);
    *state_ = CgState{};
    state_->eta = eta;
    state_->min_it = min_it;
    state_->max_it = max_it;
    state_->ok = 1;
    state_->rho_prev = 1;
    check(cudaMemcpyAsync(g_.s, state_, sizeof(CgState), cudaMemcpyHostToDevice, stream_), "upload");
    items(nblocks_, invert_blocks, g_, blocks_, static_cast<unsigned>(nblocks_));
    sums<AfterNorm>(0, start, g_);
    int i = 1;
    // In batches; after the loop has stopped, the rest of a batch does nothing.
    for (int batch = 8; i <= max_it; batch = std::min(2 * batch, 64)) {
      for (int k = 0; k < batch && i <= max_it; ++k, ++i) iteration(i);
      read_state();
      if (state_->done) break;
    }
    if (max_it < 1) read_state();
    *iterations = state_->iterations;
    if (!state_->ok || state_->indefinite) return false;
    items(g_.n, store, g_, device_ptr<float>(x));
    check(cudaGetLastError(), "kernel launch");
    check(cudaMemcpyAsync(x.host, device_ptr(x), g_.n * sizeof(float), cudaMemcpyDeviceToHost, stream_), "download");
    check(cudaStreamSynchronize(stream_), "conjugate gradients");
    return true;
  }

 private:
  template <typename K, typename... A>
  void items(std::size_t n, K kernel, const A&... a) {
    if (n > 0) kernel<<<static_cast<unsigned>((n + kGroup - 1) / kGroup), kGroup, 0, stream_>>>(a...);
  }

  // A dot product's kernel, and its decision apart when it took several units.
  template <typename After, typename K, typename... A>
  void sums(int it, K kernel, const A&... a) {
    kernel<<<g_.units, kGroup, 0, stream_>>>(a...);
    if (g_.units > 1) decide<After><<<1, 1, 0, stream_>>>(g_, it);
  }

  void iteration(int i) {
    sums<AfterRho>(i, precondition, g_, i);
    items(g_.n, direction, g_, i);
    items(std::size_t{g_.nchunks} * kRows, multiply, g_, static_cast<const double*>(g_.p));
    sums<AfterCurvature>(i, curvature, g_, i);
    if (i % kResetPeriod != 0) return sums<AfterModel>(i, update, g_, i);
    items(g_.n, update_x, g_);
    items(std::size_t{g_.nchunks} * kRows, multiply, g_, static_cast<const double*>(g_.x));
    sums<AfterModel>(i, reset, g_, i);
  }

  void read_state() {
    check(cudaGetLastError(), "kernel launch");
    check(cudaMemcpyAsync(state_, g_.s, sizeof(CgState), cudaMemcpyDeviceToHost, stream_), "download");
    check(cudaStreamSynchronize(stream_), "conjugate gradients");
  }

  cudaStream_t stream_;
  std::unique_ptr<DeviceMemory> memory_;
  std::unique_ptr<PinnedMemory> host_;
  CgState* state_ = nullptr;
  const Block* blocks_ = nullptr;
  std::size_t nblocks_ = 0;
  Cg g_{};
};

}  // namespace

std::unique_ptr<gpu::MatrixSolver> make_matrix_solver(const std::vector<jba_gpu::FBlockDesc>& blocks,
                                                      const std::vector<jba_gpu::Tile>& tiles, cudaStream_t stream) {
  return std::make_unique<CudaMatrixSolver>(blocks, tiles, stream);
}

}  // namespace jba::cuda
