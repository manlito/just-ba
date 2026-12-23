#pragma once

// The reduced camera system as a matrix (D172), and the conjugate gradients every
// backend's host side runs on it.
//
// BlockMatrix holds a symmetric matrix by the camera-side blocks, both triangles, each
// block row's values together: a product reads them in order, each row of the result
// comes from one task, and so it does not depend on the number of threads.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "parallel.h"
#include "system.h"

namespace jba::cpu {

// In-place inverse of a symmetric positive definite n x n matrix (row-major) by
// Cholesky. Returns false if it is not positive definite.
inline bool spd_inverse(double* A, int n) {
  double L[kMaxParams > 6 ? kMaxParams * kMaxParams : 36] = {};
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = A[i * n + j];
      for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
      if (i == j) {
        if (!(s > 0) || !std::isfinite(s)) return false;
        L[i * n + i] = std::sqrt(s);
      } else {
        L[i * n + j] = s / L[j * n + j];
      }
    }
  }
  // Inverse of L, then A^-1 = L^-T L^-1.
  double Li[kMaxParams * kMaxParams] = {};
  for (int i = 0; i < n; ++i) {
    Li[i * n + i] = 1 / L[i * n + i];
    for (int j = 0; j < i; ++j) {
      double s = 0;
      for (int k = j; k < i; ++k) s -= L[i * n + k] * Li[k * n + j];
      Li[i * n + j] = s / L[i * n + i];
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = 0;
      for (int k = i; k < n; ++k) s += Li[k * n + i] * Li[k * n + j];
      A[i * n + j] = A[j * n + i] = s;
    }
  }
  return true;
}

struct BlockMatrix {
  struct Block {
    int offset, size;
  };
  // One block of a row: the other block, and where its values start. With nr rows in
  // the row's block, vals[at + j * nr + i] is the element (i, j).
  struct Entry {
    std::int32_t col;     // the other block's index
    std::int32_t offset;  // and its first unknown
    std::int32_t size;
    std::size_t at;
  };

  std::vector<Block> blocks;
  std::vector<std::size_t> row_begin;  // per block, into entries; one past the end last
  std::vector<Entry> entries;          // per row in increasing col, the diagonal block among them
  std::vector<double> vals;

  // Structure from each block row's blocks (in any order, the diagonal included, both
  // (a, b) and (b, a) present). Values are allocated, not set.
  void set_structure(std::vector<Block> b, std::vector<std::vector<std::int32_t>>& cols) {
    blocks = std::move(b);
    row_begin.assign(1, 0);
    entries.clear();
    std::size_t at = 0;
    for (std::size_t r = 0; r < blocks.size(); ++r) {
      std::sort(cols[r].begin(), cols[r].end());
      for (const std::int32_t c : cols[r]) {
        const Block& bc = blocks[static_cast<std::size_t>(c)];
        entries.push_back({c, bc.offset, bc.size, at});
        at += static_cast<std::size_t>(blocks[r].size) * static_cast<std::size_t>(bc.size);
      }
      row_begin.push_back(entries.size());
    }
    vals.resize(at);
  }

  // Where row r keeps its block with c. The block must be there.
  std::size_t find(std::size_t r, std::int32_t c) const {
    const auto first = entries.begin() + static_cast<std::ptrdiff_t>(row_begin[r]);
    const auto last = entries.begin() + static_cast<std::ptrdiff_t>(row_begin[r + 1]);
    return std::lower_bound(first, last, c, [](const Entry& e, std::int32_t v) { return e.col < v; })->at;
  }

  // y = S x.
  void times(ThreadPool& pool, const double* x, double* y) const {
    // Ranges of about kGrain values, some microseconds each; a small matrix is one
    // range, multiplied by the calling thread.
    constexpr std::size_t kGrain = 16384;
    const std::size_t n = blocks.size();
    if (n == 0) return;
    const std::size_t grain = std::max<std::size_t>(1, n * kGrain / std::max<std::size_t>(1, vals.size()));
    const auto range = [&](std::size_t r0, std::size_t r1) {
      for (std::size_t r = r0; r < r1; ++r) {
        double* yr = y + blocks[r].offset;
        switch (blocks[r].size) {
          case 1: row_times<1>(r, x, yr); break;
          case 2: row_times<2>(r, x, yr); break;
          case 3: row_times<3>(r, x, yr); break;
          case 4: row_times<4>(r, x, yr); break;
          case 5: row_times<5>(r, x, yr); break;
          case 6: row_times<6>(r, x, yr); break;
          case 7: row_times<7>(r, x, yr); break;
          default: row_times<8>(r, x, yr); break;
        }
      }
    };
    if (grain >= n) range(0, n);
    else pool.parallel_for(n, range, grain);
  }

 private:
  template <int NR>
  void row_times(std::size_t r, const double* x, double* y) const {
    // Three sums, taken in turn by the columns, so that an addition need not wait for
    // the one before it.
    double s[3][NR] = {};
    for (std::size_t e = row_begin[r]; e < row_begin[r + 1]; ++e) {
      const Entry& E = entries[e];
      const double* v = &vals[E.at];
      const double* xc = x + E.offset;
      int j = 0;
      for (; j + 3 <= E.size; j += 3, v += 3 * NR) {
        const double x0 = xc[j], x1 = xc[j + 1], x2 = xc[j + 2];
        for (int i = 0; i < NR; ++i) s[0][i] += v[i] * x0;
        for (int i = 0; i < NR; ++i) s[1][i] += v[NR + i] * x1;
        for (int i = 0; i < NR; ++i) s[2][i] += v[2 * NR + i] * x2;
      }
      for (int l = 0; j < E.size; ++j, ++l, v += NR)
        for (int i = 0; i < NR; ++i) s[l][i] += v[i] * xc[j];
    }
    for (int i = 0; i < NR; ++i) y[i] = s[0][i] + s[1][i] + s[2][i];
  }
};

// Dot product by the same blocks of 1,024 as ThreadPool::sum, so with the same result,
// without handing out threads: a camera-side vector is short.
inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double total = 0;
  for (std::size_t i = 0; i < a.size();) {
    const std::size_t end = std::min(a.size(), i + 1024);
    double s = 0;
    for (; i < end; ++i) s += a[i] * b[i];
    total += s;
  }
  return total;
}

constexpr int kResidualResetPeriod = 10;  // Ceres's conjugate gradients default

// Preconditioned conjugate gradients on S x = b, with Ceres's stopping test (Nash and
// Sofer: stop when i * (Q_i - Q_{i-1}) / Q_i < eta). apply(x, y, i) sets y = S x in
// iteration i, precondition(x, y) sets y = P^-1 x. `ok` is false when the system
// broke down. `indefinite`, when given, tells that a direction of no positive curvature
// ended the loop; the solution so far is kept, as in Ceres.
template <typename Apply, typename Precondition>
int pcg(const std::vector<double>& b, std::vector<double>& x, double eta, int min_it, int max_it, bool& ok,
        Apply&& apply, Precondition&& precondition, bool* indefinite = nullptr) {
  ok = true;
  const std::size_t n = b.size();
  std::fill(x.begin(), x.end(), 0.0);
  if (n == 0) return 0;
  const double norm_b = std::sqrt(dot(b, b));
  if (norm_b == 0) return 0;
  std::vector<double> res = b, z(n), p(n), q(n), bpr(n);
  double rho_prev = 1, Q0 = 0;
  int i = 1;
  for (; i <= max_it; ++i) {
    precondition(res.data(), z.data());
    const double rho = dot(res, z);
    if (rho == 0) break;  // exact solution
    if (!std::isfinite(rho)) {
      ok = false;
      break;
    }
    if (i == 1) {
      p = z;
    } else {
      const double beta = rho / rho_prev;
      if (!std::isfinite(beta) || beta == 0) {
        ok = false;
        break;
      }
      for (std::size_t c = 0; c < n; ++c) p[c] = z[c] + beta * p[c];
    }
    apply(p.data(), q.data(), i);
    const double pq = dot(p, q);
    // As in Ceres: no more progress is possible; keep the solution so far.
    if (!(pq > 0) || std::isinf(pq)) {
      if (indefinite) *indefinite = true;
      break;
    }
    const double alpha = rho / pq;
    for (std::size_t c = 0; c < n; ++c) x[c] += alpha * p[c];
    if (i % kResidualResetPeriod == 0) {
      apply(x.data(), q.data(), i);
      for (std::size_t c = 0; c < n; ++c) res[c] = b[c] - q[c];
    } else {
      for (std::size_t c = 0; c < n; ++c) res[c] -= alpha * q[c];
    }
    for (std::size_t c = 0; c < n; ++c) bpr[c] = b[c] + res[c];
    const double Q1 = -dot(x, bpr);
    const double zeta = i * (Q1 - Q0) / Q1;
    if (zeta < eta && i >= min_it) break;
    Q0 = Q1;
    rho_prev = rho;
  }
  return std::min(i, max_it);
}

}  // namespace jba::cpu
