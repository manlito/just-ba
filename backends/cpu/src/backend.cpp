#include "jba/cpu/backend.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "jba/cpu/depth.h"
#include "jba/cpu/reduced.h"
#include "jba/cpu/reprojection.h"
#include "jba/cpu/system.h"
#include "jba/loss.h"

namespace jba::cpu {
namespace {

constexpr double kMinDiagonal = 1e-6;  // Ceres's LM diagonal clamp
constexpr double kMaxDiagonal = 1e32;
// Observations per gather unit (see Impl::units). A pose block rarely has this many, so
// it stays one unit; a shared intrinsics block, which sees every observation, does not.
constexpr std::size_t kGatherUnit = 16384;
// The cost of a pair of a point's observations in forming the reduced camera matrix,
// per column it touches, over that of an observation in an implicit product, per
// Jacobian column (Impl::plan_matrix).
constexpr double kPairCost = 2.0;
constexpr int kUnitFloats = kMaxParams * kMaxParams;  // the widest per-block sum: a preconditioner block

}  // namespace

struct CpuBackend::Impl : System {
  // Depth rows of the observations with a reading: residual and Jacobian blocks
  // (pose 6, point 3, block 2).
  std::vector<double> dr, dJp, dJx, dJc, td;

  // Linearization.
  std::vector<double> r, Jp, Jx, Jk;
  std::vector<double> g_f, g_e, diag_f, diag_e;
  double gmax = 0;

  // Step.
  std::vector<double> d2_f, d2_e, Cinv, Pinv, Sdiag, t, dx_f, dx_e;

  // Where block row A keeps its block with B, and B's row the transpose.
  struct Owned {
    std::int32_t b;
    std::size_t at, mirror;
  };

  // The reduced camera system as a matrix (D172). The implicit product reads every
  // observation's Jacobian, and memory bounds its speed; the matrix is a few hundred
  // times smaller, but forming it costs a term per pair of a point's observations.
  // It is formed once the step's conjugate gradients have taken, or by the last
  // step's count will take, more iterations than its forming costs in products
  // (form_after). That depends on the problem's structure and the iterations, never on
  // time or threads. Both products are of the same system, up to rounding.
  enum class Formed { Undecided, Never, Structure } formed = Formed::Undecided;
  int form_after = 0;
  int last_iterations = 0;
  BlockMatrix S;
  std::vector<std::vector<Owned>> owned;            // per block, the blocks right of the diagonal it forms
  std::vector<std::int32_t> pose_b, intr_b, depth_b;  // per image, its blocks (-1 when fixed)
  // Per point, the intrinsics and depth blocks its observations touch, each once, with
  // E = sum of J^T J_x (size x 3) over the observations that touch it: a block shared
  // by the point's images then costs one product instead of one per image.
  std::vector<std::size_t> side_begin;
  std::vector<std::int32_t> side_block;
  std::vector<double> side_E;  // 3 kMaxParams each
  bool side_current = false;   // of the current linearization
  std::vector<std::int32_t> block_at;               // f offset -> block

  // Gather units: each camera-side block's observations in runs of at least
  // kGatherUnit, extended to the end of a point's observations (the preconditioner
  // sums per point). The per-block sums run in parallel over the units, so a block with
  // far more observations than the others (a shared intrinsics block sees all of them)
  // is no longer one thread's work. A block of one unit is summed exactly as before;
  // the units of a larger one are added in order, so the results do not depend on the
  // number of threads.
  struct Unit {
    std::size_t block, q0, q1;
  };
  std::vector<Unit> units;
  std::vector<std::size_t> block_units;  // per block, its first unit; one past the end last
  std::vector<std::size_t> split_blocks;  // the blocks of more than one unit
  std::vector<double> unit_partial;       // kUnitFloats per unit of a split block

  Impl(const Problem& p, const SolverOptions& o, const Gauge& gauge) : System(p, o, gauge) {
    Pinv.assign(pinv_size, 0.0);
    Sdiag.assign(pinv_size, 0.0);
    block_units.push_back(0);
    for (std::size_t b = 0; b < fblocks.size(); ++b) {
      std::size_t q0, q1;
      const std::vector<std::size_t>* list;
      obs_range(fblocks[b], q0, q1, list);
      std::size_t q = q0;
      do {
        std::size_t end = std::min(q1, q + kGatherUnit);
        while (end < q1 && o_pt[(*list)[end]] == o_pt[(*list)[end - 1]]) ++end;
        units.push_back({b, q, end});
        q = end;
      } while (q < q1);
      block_units.push_back(units.size());
      if (block_units[b + 1] - block_units[b] > 1) split_blocks.push_back(b);
    }
    unit_partial.assign(kUnitFloats * units.size(), 0.0);
    if (has_depth) {
      dr.assign(nobs, 0);
      dJp.assign(6 * nobs, 0);
      dJx.assign(3 * nobs, 0);
      dJc.assign(2 * nobs, 0);
      td.assign(nobs, 0);
    }
    r.assign(2 * nobs, 0);
    Jp.assign(12 * nobs, 0);
    Jx.assign(6 * nobs, 0);
    Jk.assign(2 * static_cast<std::size_t>(np) * nobs, 0);
    t.assign(2 * nobs, 0);
    g_f.assign(nf, 0);
    g_e.assign(ne, 0);
    diag_f.assign(nf, 0);
    diag_e.assign(ne, 0);
    d2_f.assign(nf, 0);
    d2_e.assign(ne, 0);
    dx_f.assign(nf, 0);
    dx_e.assign(ne, 0);
    Cinv.assign(9 * point_off.size(), 0);
  }

  void linearize(bool compute_scaling) {
    update_bases();
    side_current = false;
    pool.parallel_for(nobs, [&](std::size_t k0, std::size_t k1) {
      for (std::size_t k = k0; k < k1; ++k) {
        const std::size_t i = static_cast<std::size_t>(o_img[k]);
        const double* pose = &cur.poses[7 * i];
        double* rk = &r[2 * k];
        double* jp = &Jp[12 * k];
        double* jx = &Jx[6 * k];
        double* jk = &Jk[2 * static_cast<std::size_t>(np) * k];
        reprojection<double>(model, pose, pose + 4, &cur.points[3 * static_cast<std::size_t>(o_pt[k])],
                             &cur.intr[static_cast<std::size_t>(np) * static_cast<std::size_t>(image_block[i])],
                             &o_xy[2 * k], rk, jp, jx, jk);
        if (!basis_image.empty() && basis_of[i] >= 0) apply_basis(&basis[9 * static_cast<std::size_t>(basis_of[i])], jp, 2, 6);
        const double w = o_w[k];
        rk[0] *= w;
        rk[1] *= w;
        for (int a = 0; a < 12; ++a) jp[a] *= w;
        for (int a = 0; a < 6; ++a) jx[a] *= w;
        for (int a = 0; a < 2 * np; ++a) jk[a] *= w;
        if (loss.type != LossType::None) {
          const double s = rk[0] * rk[0] + rk[1] * rk[1];
          double rho[3];
          evaluate_loss(loss, s, rho);
          const Corrector corr(s, rho);
          corr.jacobian(rk, jp, 6);
          corr.jacobian(rk, jx, 3);
          corr.jacobian(rk, jk, np);
          rk[0] *= corr.residual_scaling;
          rk[1] *= corr.residual_scaling;
        }
        // Columns that are not variables are zero.
        const std::uint8_t pmask = o_pose[k] < 0 ? 0x3f : pose_fixed_cols[i];
        for (int c = 0; c < 6; ++c) {
          if (pmask & (1u << c)) jp[c] = jp[6 + c] = 0;
        }
        const std::uint16_t kmask =
            o_intr[k] < 0 ? std::uint16_t(0xffff) : intr_fixed_cols[static_cast<std::size_t>(image_block[i])];
        for (int c = 0; c < np; ++c) {
          if (kmask & (1u << c)) jk[c] = jk[np + c] = 0;
        }
        if (point_off[o_pt[k]] < 0) {
          for (int a = 0; a < 6; ++a) jx[a] = 0;
        }
        if (has_depth && o_dw[k] != 0) linearize_depth_row(k, pmask, &dr[k], &dJp[6 * k], &dJx[3 * k], &dJc[2 * k]);
        // The scale is known from the second linearization on: one pass over the
        // Jacobian instead of two.
        if (have_scaling && !compute_scaling) scale_observation(k);
      }
    });
    linearize_factors();

    const bool scaled = have_scaling && !compute_scaling;  // done above
    if (compute_scaling) {
      // Ceres: scale = 1 / (1 + column norm), computed once from the first Jacobian.
      column_norms_and_gradient(false);
      for (std::size_t c = 0; c < nf; ++c) f_scale[c] = 1 / (1 + std::sqrt(diag_f[c]));
      for (std::size_t c = 0; c < ne; ++c) e_scale[c] = 1 / (1 + std::sqrt(diag_e[c]));
      have_scaling = true;
    }
    if (have_scaling && !scaled) {
      pool.parallel_for(nobs, [&](std::size_t k0, std::size_t k1) {
        for (std::size_t k = k0; k < k1; ++k) scale_observation(k);
      });
    }
    if (have_scaling) scale_factors();
    column_norms_and_gradient(true);

    double m = 0;
    for (std::size_t c = 0; c < nf; ++c) m = std::max(m, std::abs(g_f[c] / f_scale[c]));
    for (std::size_t c = 0; c < ne; ++c) m = std::max(m, std::abs(g_e[c] / e_scale[c]));
    gmax = m;
  }

  // Observation k's Jacobian columns times their scale.
  void scale_observation(std::size_t k) {
    if (o_pose[k] >= 0) {
      for (int c = 0; c < 6; ++c) {
        Jp[12 * k + c] *= f_scale[o_pose[k] + c];
        Jp[12 * k + 6 + c] *= f_scale[o_pose[k] + c];
      }
    }
    if (o_intr[k] >= 0) {
      double* jk = &Jk[2 * static_cast<std::size_t>(np) * k];
      for (int c = 0; c < np; ++c) {
        jk[c] *= f_scale[o_intr[k] + c];
        jk[np + c] *= f_scale[o_intr[k] + c];
      }
    }
    const int e = point_off[o_pt[k]];
    if (e >= 0) {
      for (int c = 0; c < 3; ++c) {
        Jx[6 * k + c] *= e_scale[e + c];
        Jx[6 * k + 3 + c] *= e_scale[e + c];
      }
    }
    if (has_depth && o_dw[k] != 0) {
      if (o_pose[k] >= 0)
        for (int c = 0; c < 6; ++c) dJp[6 * k + c] *= f_scale[o_pose[k] + c];
      if (e >= 0)
        for (int c = 0; c < 3; ++c) dJx[3 * k + c] *= e_scale[e + c];
      if (o_dep[k] >= 0)
        for (int c = 0; c < 2; ++c) dJc[2 * k + c] *= f_scale[o_dep[k] + c];
    }
  }

  // The depth row's Jacobian block for a camera-side block kind, or nullptr when the
  // depth residual does not depend on it (or observation k has no reading).
  const double* depth_row(BlockKind kind, std::size_t k) const {
    if (!has_depth || o_dw[k] == 0) return nullptr;
    if (kind == BlockKind::Pose) return &dJp[6 * k];
    if (kind == BlockKind::Depth) return &dJc[2 * k];
    return nullptr;
  }

  // m = J_factor x for every factor.
  void factors_times(const double* x) {
    for (FactorSet& fs : fsets) {
      pool.parallel_for(fs.count, [&](std::size_t f0, std::size_t f1) {
        for (std::size_t f = f0; f < f1; ++f) {
          const double* J = fs.Jf(f);
          double* m = fs.mf(f);
          for (int row = 0; row < fs.rows; ++row) m[row] = 0;
          for (int slot = 0; slot < fs.nslots; ++slot) {
            const int so = fs.off(f, slot);
            if (so < 0) continue;
            const int n = fs.slot_size[slot], base = fs.slot_base[slot];
            for (int row = 0; row < fs.rows; ++row)
              for (int c = 0; c < n; ++c) m[row] += J[row * fs.cols + base + c] * x[so + c];
          }
        }
      }, fs.grain);
    }
  }

  // Per camera-side block, a sum over its observations, then the rest: unit(u, acc)
  // adds unit u's observations (u.q0 to u.q1 of the block's list) to acc, kUnitFloats
  // values starting at zero; finish(b, acc) takes block b's total.
  template <typename UnitFn, typename FinishFn>
  void gather(UnitFn&& unit, FinishFn&& finish) {
    pool.parallel_for(
        units.size(),
        [&](std::size_t u0, std::size_t u1) {
          for (std::size_t u = u0; u < u1; ++u) {
            const Unit& un = units[u];
            double acc[kUnitFloats] = {};
            unit(un, acc);
            if (block_units[un.block + 1] - block_units[un.block] == 1) finish(un.block, acc);
            else std::copy(acc, acc + kUnitFloats, &unit_partial[kUnitFloats * u]);
          }
        },
        1);
    if (split_blocks.empty()) return;
    pool.parallel_for(
        split_blocks.size(),
        [&](std::size_t s0, std::size_t s1) {
          for (std::size_t s = s0; s < s1; ++s) {
            const std::size_t b = split_blocks[s];
            double acc[kUnitFloats] = {};
            for (std::size_t u = block_units[b]; u < block_units[b + 1]; ++u)
              for (int c = 0; c < kUnitFloats; ++c) acc[c] += unit_partial[kUnitFloats * u + c];
            finish(b, acc);
          }
        },
        1);
  }

  // diag = squared column norms of J; g = J^T r when `gradient` is set.
  void column_norms_and_gradient(bool gradient) {
    gather(
        [&](const Unit& un, double* acc) {
          const FBlock& fb = fblocks[un.block];
          double* d = acc;
          double* g = acc + kMaxParams;
          const int n = fb.size;
          std::size_t q0, q1;
          const std::vector<std::size_t>* list;
          obs_range(fb, q0, q1, list);
          q0 = un.q0;
          q1 = un.q1;
          {
            if (fb.kind != BlockKind::Depth) {
              for (std::size_t q = q0; q < q1; ++q) {
                const std::size_t k = (*list)[q];
                const double* J = fb.kind == BlockKind::Pose ? &Jp[12 * k] : &Jk[2 * static_cast<std::size_t>(np) * k];
                for (int c = 0; c < n; ++c) {
                  d[c] += J[c] * J[c] + J[n + c] * J[n + c];
                  g[c] += J[c] * r[2 * k] + J[n + c] * r[2 * k + 1];
                }
              }
            }
            if (has_depth && fb.kind != BlockKind::Intrinsics) {
              for (std::size_t q = q0; q < q1; ++q) {
                const double* Jd = depth_row(fb.kind, (*list)[q]);
                if (!Jd) continue;
                const double rk = dr[(*list)[q]];
                for (int c = 0; c < n; ++c) {
                  d[c] += Jd[c] * Jd[c];
                  g[c] += Jd[c] * rk;
                }
              }
            }
          }
        },
        [&](std::size_t b, double* acc) {
          const FBlock& fb = fblocks[b];
          double* d = acc;
          double* g = acc + kMaxParams;
          const int n = fb.size;
          {
            for (const FactorSet& fs : fsets) {
              for (std::size_t q = fs.begin[b]; q < fs.begin[b + 1]; ++q) {
                const auto [f, slot] = fs.list[q];
                const double* J = fs.Jf(static_cast<std::size_t>(f));
                const double* rf = fs.rf(static_cast<std::size_t>(f));
                const int base = fs.slot_base[slot];
                for (int row = 0; row < fs.rows; ++row)
                  for (int c = 0; c < n; ++c) {
                    const double v = J[row * fs.cols + base + c];
                    d[c] += v * v;
                    g[c] += v * rf[row];
                  }
              }
            }
            for (int c = 0; c < fb.size; ++c) {
              diag_f[fb.offset + c] = d[c];
              if (gradient) g_f[fb.offset + c] = g[c];
            }
          }
        });
    pool.parallel_for(point_off.size(), [&](std::size_t j0, std::size_t j1) {
      const bool depth = has_depth;
      for (std::size_t j = j0; j < j1; ++j) {
        const int e = point_off[j];
        if (e < 0) continue;
        double d[3] = {}, g[3] = {};
        for (std::size_t k = pt_begin[j]; k < pt_begin[j + 1]; ++k) {
          const double* J = &Jx[6 * k];
          for (int c = 0; c < 3; ++c) {
            d[c] += J[c] * J[c] + J[3 + c] * J[3 + c];
            g[c] += J[c] * r[2 * k] + J[3 + c] * r[2 * k + 1];
          }
          if (depth && o_dw[k] != 0) {
            const double* Jd = &dJx[3 * k];
            for (int c = 0; c < 3; ++c) {
              d[c] += Jd[c] * Jd[c];
              g[c] += Jd[c] * dr[k];
            }
          }
        }
        for (int c = 0; c < 3; ++c) {
          diag_e[e + c] = d[c];
          if (gradient) g_e[e + c] = g[c];
        }
      }
    });
  }

  // ---------------------------------------------------------------------------
  // Products with the camera-side Jacobian.

  // t_k = J_f,k x for every observation.
  void jf_times(const double* x, std::size_t k, double* out) const {
    out[0] = out[1] = 0;
    if (o_pose[k] >= 0) {
      const double* J = &Jp[12 * k];
      const double* v = x + o_pose[k];
      for (int c = 0; c < 6; ++c) {
        out[0] += J[c] * v[c];
        out[1] += J[6 + c] * v[c];
      }
    }
    if (o_intr[k] >= 0) {
      const double* J = &Jk[2 * static_cast<std::size_t>(np) * k];
      const double* v = x + o_intr[k];
      for (int c = 0; c < np; ++c) {
        out[0] += J[c] * v[c];
        out[1] += J[np + c] * v[c];
      }
    }
  }

  // Depth row of observation k times x (camera side): pose and depth block.
  double jf_depth(const double* x, std::size_t k) const {
    double out = 0;
    if (o_pose[k] >= 0) {
      const double* J = &dJp[6 * k];
      const double* v = x + o_pose[k];
      for (int c = 0; c < 6; ++c) out += J[c] * v[c];
    }
    if (o_dep[k] >= 0) {
      const double* J = &dJc[2 * k];
      const double* v = x + o_dep[k];
      out += J[0] * v[0];
      out += J[1] * v[1];
    }
    return out;
  }

  // y = J_f^T t (gathered per camera-side block); with `factors_too`, plus
  // J_factor^T m.
  void jft_times_t(double* y, bool factors_too) {
    gather(
        [&](const Unit& un, double* acc) {
          const FBlock& fb = fblocks[un.block];
          const int n = fb.size;
          std::size_t q0, q1;
          const std::vector<std::size_t>* list;
          obs_range(fb, q0, q1, list);
          q0 = un.q0;
          q1 = un.q1;
          {
            if (fb.kind != BlockKind::Depth) {
              for (std::size_t q = q0; q < q1; ++q) {
                const std::size_t k = (*list)[q];
                const double* J = fb.kind == BlockKind::Pose ? &Jp[12 * k] : &Jk[2 * static_cast<std::size_t>(np) * k];
                for (int c = 0; c < n; ++c) acc[c] += J[c] * t[2 * k] + J[n + c] * t[2 * k + 1];
              }
            }
            if (has_depth && fb.kind != BlockKind::Intrinsics) {
              for (std::size_t q = q0; q < q1; ++q) {
                const std::size_t k = (*list)[q];
                if (const double* Jd = depth_row(fb.kind, k))
                  for (int c = 0; c < n; ++c) acc[c] += Jd[c] * td[k];
              }
            }
          }
        },
        [&](std::size_t b, double* acc) {
          const FBlock& fb = fblocks[b];
          const int n = fb.size;
          {
            if (factors_too) {
              for (const FactorSet& fs : fsets) {
                for (std::size_t q = fs.begin[b]; q < fs.begin[b + 1]; ++q) {
                  const auto [f, slot] = fs.list[q];
                  const double* J = fs.Jf(static_cast<std::size_t>(f));
                  const double* m = fs.mf(static_cast<std::size_t>(f));
                  const int base = fs.slot_base[slot];
                  for (int row = 0; row < fs.rows; ++row)
                    for (int c = 0; c < n; ++c) acc[c] += J[row * fs.cols + base + c] * m[row];
                }
              }
            }
            for (int c = 0; c < n; ++c) y[fb.offset + c] = acc[c];
          }
        });
  }

  // y = S x, S = J_f^T J_f + D_f^2 - J_f^T J_e (J_e^T J_e + D_e^2)^-1 J_e^T J_f.
  void apply_schur(const double* x, double* y) {
    pool.parallel_for(point_off.size(), [&](std::size_t j0, std::size_t j1) {
      const bool depth = has_depth;
      for (std::size_t j = j0; j < j1; ++j) {
        double u[3] = {0, 0, 0};
        const int e = point_off[j];
        for (std::size_t k = pt_begin[j]; k < pt_begin[j + 1]; ++k) {
          jf_times(x, k, &t[2 * k]);
          if (e >= 0) {
            const double* J = &Jx[6 * k];
            for (int c = 0; c < 3; ++c) u[c] += J[c] * t[2 * k] + J[3 + c] * t[2 * k + 1];
          }
          if (depth && o_dw[k] != 0) {
            td[k] = jf_depth(x, k);
            if (e >= 0)
              for (int c = 0; c < 3; ++c) u[c] += dJx[3 * k + c] * td[k];
          }
        }
        if (e < 0) continue;
        const double* Ci = &Cinv[9 * j];
        double w[3];
        for (int a = 0; a < 3; ++a) w[a] = Ci[3 * a] * u[0] + Ci[3 * a + 1] * u[1] + Ci[3 * a + 2] * u[2];
        for (std::size_t k = pt_begin[j]; k < pt_begin[j + 1]; ++k) {
          const double* J = &Jx[6 * k];
          t[2 * k] -= J[0] * w[0] + J[1] * w[1] + J[2] * w[2];
          t[2 * k + 1] -= J[3] * w[0] + J[4] * w[1] + J[5] * w[2];
          if (depth && o_dw[k] != 0) {
            const double* Jd = &dJx[3 * k];
            td[k] -= Jd[0] * w[0] + Jd[1] * w[1] + Jd[2] * w[2];
          }
        }
      }
    });
    factors_times(x);
    jft_times_t(y, true);
    for (std::size_t c = 0; c < nf; ++c) y[c] += d2_f[c] * x[c];
  }

  void apply_preconditioner(const double* x, double* y) const {
    for (const FBlock& fb : fblocks) {
      const double* P = &Pinv[static_cast<std::size_t>(fb.pinv_offset)];
      const int n = fb.size;
      for (int a = 0; a < n; ++a) {
        double s = 0;
        for (int b = 0; b < n; ++b) s += P[a * n + b] * x[fb.offset + b];
        y[fb.offset + a] = s;
      }
    }
  }

  // ---------------------------------------------------------------------------

  bool build_blocks(double radius) {
    for (std::size_t c = 0; c < nf; ++c) d2_f[c] = std::clamp(diag_f[c], kMinDiagonal, kMaxDiagonal) / radius;
    for (std::size_t c = 0; c < ne; ++c) d2_e[c] = std::clamp(diag_e[c], kMinDiagonal, kMaxDiagonal) / radius;

    std::atomic<bool> ok{true};
    // Point blocks C_j = J_e^T J_e + D_e^2, inverted.
    pool.parallel_for(point_off.size(), [&](std::size_t j0, std::size_t j1) {
      const bool depth = has_depth;
      for (std::size_t j = j0; j < j1; ++j) {
        const int e = point_off[j];
        if (e < 0) continue;
        double C[9] = {};
        for (std::size_t k = pt_begin[j]; k < pt_begin[j + 1]; ++k) {
          const double* J = &Jx[6 * k];
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) C[3 * a + b] += J[a] * J[b] + J[3 + a] * J[3 + b];
          if (depth && o_dw[k] != 0) {
            const double* Jd = &dJx[3 * k];
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) C[3 * a + b] += Jd[a] * Jd[b];
          }
        }
        for (int a = 0; a < 3; ++a) C[4 * a] += d2_e[e + a];
        if (!spd_inverse(C, 3)) ok = false;
        std::copy(C, C + 9, &Cinv[9 * j]);
      }
    });
    if (!ok) return false;

    // Preconditioner: camera-side diagonal blocks of the Schur complement,
    // P_b = B_bb + D_b^2 - sum_j E_bj C_j^-1 E_bj^T, inverted. The observations of
    // a block are in point-major order, so those of one point are consecutive.
    gather(
        [&](const Unit& un, double* P) {
          const FBlock& fb = fblocks[un.block];
          const int n = fb.size;
          const bool depth_here = has_depth && fb.kind != BlockKind::Intrinsics;
          std::size_t q, qend;
          const std::vector<std::size_t>* lp;
          obs_range(fb, q, qend, lp);
          q = un.q0;
          qend = un.q1;
          {
            while (q < qend) {
              const auto& list = *lp;
              const std::int32_t j = o_pt[list[q]];
              double E[kMaxParams * 3] = {};
              for (; q < qend && o_pt[list[q]] == j; ++q) {
                const std::size_t k = list[q];
                if (fb.kind != BlockKind::Depth) {
                  const double* J = fb.kind == BlockKind::Pose ? &Jp[12 * k] : &Jk[2 * static_cast<std::size_t>(np) * k];
                  const double* X = &Jx[6 * k];
                  for (int a = 0; a < n; ++a) {
                    for (int c = 0; c < n; ++c) P[a * n + c] += J[a] * J[c] + J[n + a] * J[n + c];
                    for (int c = 0; c < 3; ++c) E[3 * a + c] += J[a] * X[c] + J[n + a] * X[3 + c];
                  }
                }
                if (!depth_here) continue;
                if (const double* Jd = depth_row(fb.kind, k)) {
                  const double* X = &dJx[3 * k];
                  for (int a = 0; a < n; ++a) {
                    for (int c = 0; c < n; ++c) P[a * n + c] += Jd[a] * Jd[c];
                    for (int c = 0; c < 3; ++c) E[3 * a + c] += Jd[a] * X[c];
                  }
                }
              }
              if (point_off[j] < 0) continue;
              const double* Ci = &Cinv[9 * static_cast<std::size_t>(j)];
              double EC[kMaxParams * 3];
              for (int a = 0; a < n; ++a)
                for (int c = 0; c < 3; ++c)
                  EC[3 * a + c] = E[3 * a] * Ci[c] + E[3 * a + 1] * Ci[3 + c] + E[3 * a + 2] * Ci[6 + c];
              for (int a = 0; a < n; ++a)
                for (int c = 0; c < n; ++c)
                  P[a * n + c] -= EC[3 * a] * E[3 * c] + EC[3 * a + 1] * E[3 * c + 1] + EC[3 * a + 2] * E[3 * c + 2];
            }
          }
        },
        [&](std::size_t b, double* P) {
          const FBlock& fb = fblocks[b];
          const int n = fb.size;
          {
            for (const FactorSet& fs : fsets) {
              for (std::size_t qf = fs.begin[b]; qf < fs.begin[b + 1]; ++qf) {
                const auto [f, slot] = fs.list[qf];
                const double* J = fs.Jf(static_cast<std::size_t>(f));
                const int base = fs.slot_base[slot], cols = fs.cols;
                for (int row = 0; row < fs.rows; ++row)
                  for (int a = 0; a < n; ++a)
                    for (int c = 0; c < n; ++c) P[a * n + c] += J[row * cols + base + a] * J[row * cols + base + c];
              }
            }
            for (int a = 0; a < n; ++a) P[a * n + a] += d2_f[fb.offset + a];
            std::copy(P, P + n * n, &Sdiag[static_cast<std::size_t>(fb.pinv_offset)]);
            if (!spd_inverse(P, n)) ok = false;
            std::copy(P, P + n * n, &Pinv[static_cast<std::size_t>(fb.pinv_offset)]);
          }
        });
    return ok;
  }

  // ---------------------------------------------------------------------------
  // The reduced camera system as a matrix.

  // Which block forms the product of two: the one with fewer observations to read, so
  // that a shared intrinsics block's row is not one thread's work.
  bool owns(std::size_t a, std::size_t b) const {
    const auto rank = [&](std::size_t x) {
      const BlockKind k = fblocks[x].kind;
      return k == BlockKind::Pose ? 0 : (k == BlockKind::Intrinsics ? 2 : 1);
    };
    return rank(a) != rank(b) ? rank(a) < rank(b) : a < b;
  }

  // Whether forming the matrix can pay, and after how many products; from the lengths
  // of the points' tracks alone.
  void plan_matrix(int max_it) {
    double pairs = 0;
    for (std::size_t j = 0; j < point_off.size(); ++j) {
      if (point_off[j] < 0) continue;
      const double n = static_cast<double>(pt_begin[j + 1] - pt_begin[j]);
      pairs += n * n / 2;
    }
    // Per pair, the products of the blocks it touches; per observation, those of two
    // passes over its Jacobian.
    const bool intr = std::any_of(intr_off.begin(), intr_off.end(), [](int o) { return o >= 0; });
    const double width = 6 + (intr ? 2 * np : 0);
    const double per_obs = 12 + (intr ? 2 * np : 0);
    const double ratio = kPairCost * pairs * width / (static_cast<double>(std::max<std::size_t>(nobs, 1)) * per_obs);
    formed = ratio < max_it ? Formed::Structure : Formed::Never;
    form_after = std::max(1, static_cast<int>(ratio));
    if (formed == Formed::Structure && !matrix_structure()) formed = Formed::Never;
  }

  // The blocks of the matrix; false when they would take more memory than the Jacobian.
  bool matrix_structure() {
    const std::size_t nb = fblocks.size();
    block_at.assign(nf + 1, -1);
    for (std::size_t b = 0; b < nb; ++b) block_at[static_cast<std::size_t>(fblocks[b].offset)] = static_cast<std::int32_t>(b);
    const auto block_of = [&](int off) { return off < 0 ? -1 : block_at[static_cast<std::size_t>(off)]; };
    const std::size_t n_img = pose_off.size();
    pose_b.resize(n_img);
    intr_b.resize(n_img);
    depth_b.resize(n_img);
    for (std::size_t i = 0; i < n_img; ++i) {
      pose_b[i] = block_of(pose_off[i]);
      intr_b[i] = block_of(intr_off[static_cast<std::size_t>(image_block[i])]);
      depth_b[i] = has_depth ? block_of(depth_off[i]) : -1;
    }
    std::vector<std::vector<std::int32_t>> right(nb);
    pool.parallel_for(
        nb,
        [&](std::size_t a0, std::size_t a1) {
          std::vector<char> seen(nb, 0);
          for (std::size_t A = a0; A < a1; ++A) {
            auto& out = right[A];
            const auto see = [&](std::int32_t b) {
              if (b < 0 || seen[static_cast<std::size_t>(b)] || !owns(A, static_cast<std::size_t>(b))) return;
              seen[static_cast<std::size_t>(b)] = 1;
              out.push_back(b);
            };
            std::size_t q0, q1;
            const std::vector<std::size_t>* list;
            obs_range(fblocks[A], q0, q1, list);
            std::int32_t last = -1;
            for (std::size_t q = q0; q < q1; ++q) {
              const std::size_t k = (*list)[q];
              const std::int32_t j = o_pt[k];
              const auto i = static_cast<std::size_t>(o_img[k]);
              see(intr_b[i]);
              see(depth_b[i]);
              if (j == last || point_off[static_cast<std::size_t>(j)] < 0) continue;
              last = j;
              for (std::size_t kb = pt_begin[static_cast<std::size_t>(j)]; kb < pt_begin[static_cast<std::size_t>(j) + 1]; ++kb) {
                const auto ib = static_cast<std::size_t>(o_img[kb]);
                see(pose_b[ib]);
                see(intr_b[ib]);
                see(depth_b[ib]);
              }
            }
            for (const FactorSet& fs : fsets)
              for (std::size_t q = fs.begin[A]; q < fs.begin[A + 1]; ++q)
                for (int slot = 0; slot < fs.nslots; ++slot)
                  see(block_of(fs.off(static_cast<std::size_t>(fs.list[q][0]), slot)));
            for (const std::int32_t b : out) seen[static_cast<std::size_t>(b)] = 0;
          }
        },
        1);
    std::vector<std::vector<std::int32_t>> cols(nb);
    std::size_t values = pinv_size;
    for (std::size_t A = 0; A < nb; ++A) {
      cols[A].push_back(static_cast<std::int32_t>(A));
      for (const std::int32_t b : right[A]) {
        cols[A].push_back(b);
        cols[static_cast<std::size_t>(b)].push_back(static_cast<std::int32_t>(A));
        values += 2 * static_cast<std::size_t>(fblocks[A].size * fblocks[static_cast<std::size_t>(b)].size);
      }
    }
    if (values > std::max(r.size() + Jp.size() + Jx.size() + Jk.size(), std::size_t{1} << 16)) return false;
    std::vector<BlockMatrix::Block> blocks;
    for (const FBlock& fb : fblocks) blocks.push_back({fb.offset, fb.size});
    S.set_structure(std::move(blocks), cols);
    owned.assign(nb, {});
    for (std::size_t A = 0; A < nb; ++A)
      for (const std::int32_t b : right[A])
        owned[A].push_back({b, S.find(A, b), S.find(static_cast<std::size_t>(b), static_cast<std::int32_t>(A))});
    side_begin.assign(point_off.size() + 1, 0);
    side_block.clear();
    for (std::size_t j = 0; j < point_off.size(); ++j) {
      for (std::size_t k = pt_begin[j]; k < pt_begin[j + 1] && point_off[j] >= 0; ++k) {
        const auto i = static_cast<std::size_t>(o_img[k]);
        for (const std::int32_t b : {intr_b[i], has_depth && o_dw[k] != 0 ? depth_b[i] : -1}) {
          const auto first = side_block.begin() + static_cast<std::ptrdiff_t>(side_begin[j]);
          if (b >= 0 && std::find(first, side_block.end(), b) == side_block.end()) side_block.push_back(b);
        }
      }
      side_begin[j + 1] = side_block.size();
    }
    side_E.assign(3 * kMaxParams * side_block.size(), 0.0);
    side_current = false;
    return true;
  }

  // The points' sums over their intrinsics and depth blocks (side_E).
  void sum_sides() {
    pool.parallel_for(point_off.size(), [&](std::size_t j0, std::size_t j1) {
      for (std::size_t j = j0; j < j1; ++j) {
        for (std::size_t s = side_begin[j]; s < side_begin[j + 1]; ++s) {
          double* E = &side_E[3 * kMaxParams * s];
          const FBlock& fb = fblocks[static_cast<std::size_t>(side_block[s])];
          const int n = fb.size;
          std::fill_n(E, 3 * n, 0.0);
          for (std::size_t k = pt_begin[j]; k < pt_begin[j + 1]; ++k) {
            const auto i = static_cast<std::size_t>(o_img[k]);
            if (fb.kind == BlockKind::Intrinsics) {
              if (intr_b[i] != side_block[s]) continue;
              const double *J = &Jk[2 * static_cast<std::size_t>(np) * k], *X = &Jx[6 * k];
              for (int a = 0; a < n; ++a)
                for (int c = 0; c < 3; ++c) E[3 * a + c] += J[a] * X[c] + J[n + a] * X[3 + c];
            } else if (depth_b[i] == side_block[s] && o_dw[k] != 0) {
              for (int a = 0; a < n; ++a)
                for (int c = 0; c < 3; ++c) E[3 * a + c] += dJc[2 * k + static_cast<std::size_t>(a)] * dJx[3 * k + static_cast<std::size_t>(c)];
            }
          }
        }
      }
    });
    side_current = true;
  }

  // T -= g J for one residual row: T is block row A's (NA rows, a column per column of
  // J), g its NA values.
  template <int NA>
  static void subtract_row(double* T, const double* g, const double* J, int n) {
    for (int c = 0; c < n; ++c, T += NA) {
      const double v = J[c];
      for (int a = 0; a < NA; ++a) T[a] -= g[a] * v;
    }
  }
  // And T += g J.
  template <int NA>
  static void add_row(double* T, const double* g, const double* J, int n) {
    for (int c = 0; c < n; ++c, T += NA) {
      const double v = J[c];
      for (int a = 0; a < NA; ++a) T[a] += g[a] * v;
    }
  }

  // The values of the matrix, from this step's point blocks and diagonal blocks
  // (build_blocks). One task forms a block with everything it owns, taking its
  // observations in order: the sums do not depend on the threads.
  void form_matrix() {
    if (!side_current && !side_block.empty()) sum_sides();
    pool.parallel_for(
        fblocks.size(),
        [&](std::size_t a0, std::size_t a1) {
          std::vector<double*> to(fblocks.size(), nullptr);
          for (std::size_t A = a0; A < a1; ++A) {
            switch (fblocks[A].size) {
              case 1: form_row<1>(A, to); break;
              case 2: form_row<2>(A, to); break;
              case 3: form_row<3>(A, to); break;
              case 4: form_row<4>(A, to); break;
              case 5: form_row<5>(A, to); break;
              case 6: form_row<6>(A, to); break;
              case 7: form_row<7>(A, to); break;
              default: form_row<8>(A, to); break;
            }
          }
        },
        1);
  }

  // `to`: per block, where this row's products with it go; null for every other block,
  // on entry and on return.
  template <int NA>
  void form_row(std::size_t A, std::vector<double*>& to) {
    const FBlock& fb = fblocks[A];
    double* diag = &S.vals[S.find(A, static_cast<std::int32_t>(A))];
    std::copy_n(&Sdiag[static_cast<std::size_t>(fb.pinv_offset)], NA * NA, diag);  // symmetric
    for (const Owned& o : owned[A]) {
      to[static_cast<std::size_t>(o.b)] = &S.vals[o.at];
      std::fill_n(&S.vals[o.at], NA * fblocks[static_cast<std::size_t>(o.b)].size, 0.0);
    }
    const auto target = [&](std::int32_t b) { return b < 0 ? nullptr : to[static_cast<std::size_t>(b)]; };
    const auto unp = static_cast<std::size_t>(np);

    std::size_t q0, q1;
    const std::vector<std::size_t>* list;
    obs_range(fb, q0, q1, list);
    if (fb.kind == BlockKind::Intrinsics && owned[A].empty()) q1 = q0;  // its products are the others'
    for (std::size_t q = q0; q < q1;) {
      // The block's observations of one point: E = sum of J^T J_x, NA x 3 by columns.
      const auto j = static_cast<std::size_t>(o_pt[(*list)[q]]);
      double E[3][NA] = {};
      for (; q < q1 && static_cast<std::size_t>(o_pt[(*list)[q]]) == j; ++q) {
        const std::size_t k = (*list)[q];
        const auto i = static_cast<std::size_t>(o_img[k]);
        if (fb.kind != BlockKind::Depth) {
          const double* J = fb.kind == BlockKind::Pose ? &Jp[12 * k] : &Jk[2 * unp * k];
          for (int c = 0; c < 3; ++c)
            for (int a = 0; a < NA; ++a) E[c][a] += J[a] * Jx[6 * k + c] + J[NA + a] * Jx[6 * k + 3 + c];
          // The observation's own term with its intrinsics.
          if (fb.kind == BlockKind::Pose) {
            if (double* T = target(intr_b[i])) {
              add_row<NA>(T, J, &Jk[2 * unp * k], np);
              add_row<NA>(T, J + NA, &Jk[2 * unp * k + unp], np);
            }
          }
        }
        if (const double* Jd = depth_row(fb.kind, k)) {
          for (int c = 0; c < 3; ++c)
            for (int a = 0; a < NA; ++a) E[c][a] += Jd[a] * dJx[3 * k + c];
          if (fb.kind == BlockKind::Pose)
            if (double* T = target(depth_b[i])) add_row<NA>(T, Jd, &dJc[2 * k], 2);
        }
      }
      if (point_off[j] < 0) continue;
      const double* Ci = &Cinv[9 * j];
      double G[3][NA];  // E C^-1
      for (int c = 0; c < 3; ++c)
        for (int a = 0; a < NA; ++a) G[c][a] = E[0][a] * Ci[c] + E[1][a] * Ci[3 + c] + E[2][a] * Ci[6 + c];
      // The poses that see the point after this one: S_AB -= (G J_x^T) J_B, row by row.
      if (fb.kind == BlockKind::Pose) {
        for (std::size_t k = (*list)[q - 1] + 1; k < pt_begin[j + 1]; ++k) {
          double* T = target(pose_b[static_cast<std::size_t>(o_img[k])]);
          if (T == nullptr) continue;
          const auto subtract = [&](const double* X, const double* J) {
            double g[NA];
            for (int a = 0; a < NA; ++a) g[a] = G[0][a] * X[0] + G[1][a] * X[1] + G[2][a] * X[2];
            subtract_row<NA>(T, g, J, 6);
          };
          subtract(&Jx[6 * k], &Jp[12 * k]);
          subtract(&Jx[6 * k + 3], &Jp[12 * k + 6]);
          if (has_depth && o_dw[k] != 0) subtract(&dJx[3 * k], &dJp[6 * k]);
        }
      }
      // The point's intrinsics and depth blocks: S_AB -= G E_B^T.
      for (std::size_t s = side_begin[j]; s < side_begin[j + 1]; ++s) {
        double* T = target(side_block[s]);
        if (T == nullptr) continue;
        const double* Eb = &side_E[3 * kMaxParams * s];
        for (int c = 0; c < fblocks[static_cast<std::size_t>(side_block[s])].size; ++c, T += NA, Eb += 3)
          for (int a = 0; a < NA; ++a) T[a] -= G[0][a] * Eb[0] + G[1][a] * Eb[1] + G[2][a] * Eb[2];
      }
    }

    for (const FactorSet& fs : fsets) {
      for (std::size_t qf = fs.begin[A]; qf < fs.begin[A + 1]; ++qf) {
        const auto [f, sa] = fs.list[qf];
        const double* J = fs.Jf(static_cast<std::size_t>(f));
        for (int sb = 0; sb < fs.nslots; ++sb) {
          const int off = fs.off(static_cast<std::size_t>(f), sb);
          if (off < 0 || sb == sa) continue;
          const std::int32_t b = block_at[static_cast<std::size_t>(off)];
          double* T = static_cast<std::size_t>(b) == A ? diag : target(b);
          if (T == nullptr) continue;
          for (int row = 0; row < fs.rows; ++row)
            add_row<NA>(T, J + row * fs.cols + fs.slot_base[sa], J + row * fs.cols + fs.slot_base[sb], fs.slot_size[sb]);
        }
      }
    }

    for (const Owned& o : owned[A]) {
      const int n = fblocks[static_cast<std::size_t>(o.b)].size;
      const double* T = &S.vals[o.at];
      double* M = &S.vals[o.mirror];
      for (int c = 0; c < n; ++c)
        for (int a = 0; a < NA; ++a) M[a * n + c] = T[c * NA + a];
      to[static_cast<std::size_t>(o.b)] = nullptr;
    }
  }

  // Conjugate gradients on S x = b, with the matrix from the iteration on where it pays.
  int solve_reduced(const std::vector<double>& b, double eta, int min_it, int max_it, bool& ok) {
    if (formed == Formed::Undecided) plan_matrix(max_it);
    bool have = false;
    const auto form = [&] {
      form_matrix();
      have = true;
    };
    if (formed == Formed::Structure && last_iterations > form_after) form();
    last_iterations = pcg(
        b, dx_f, eta, min_it, max_it, ok,
        [&](const double* x, double* y, int i) {
          if (formed == Formed::Structure && !have && i > form_after) form();
          if (have) S.times(pool, x, y);
          else apply_schur(x, y);
        },
        [&](const double* x, double* y) { apply_preconditioner(x, y); });
    return last_iterations;
  }

  StepResult compute_step(double radius, double eta, int min_it, int max_it) {
    StepResult out;
    if (!build_blocks(radius)) return out;

    // Right-hand side: b = -g_f + J_f^T J_e C^-1 g_e.
    pool.parallel_for(point_off.size(), [&](std::size_t j0, std::size_t j1) {
      for (std::size_t j = j0; j < j1; ++j) {
        const int e = point_off[j];
        double w[3] = {0, 0, 0};
        if (e >= 0) {
          const double* Ci = &Cinv[9 * j];
          for (int a = 0; a < 3; ++a)
            w[a] = Ci[3 * a] * g_e[e] + Ci[3 * a + 1] * g_e[e + 1] + Ci[3 * a + 2] * g_e[e + 2];
        }
        for (std::size_t k = pt_begin[j]; k < pt_begin[j + 1]; ++k) {
          const double* J = &Jx[6 * k];
          t[2 * k] = J[0] * w[0] + J[1] * w[1] + J[2] * w[2];
          t[2 * k + 1] = J[3] * w[0] + J[4] * w[1] + J[5] * w[2];
          if (has_depth && o_dw[k] != 0) {
            const double* Jd = &dJx[3 * k];
            td[k] = Jd[0] * w[0] + Jd[1] * w[1] + Jd[2] * w[2];
          }
        }
      }
    });
    std::vector<double> b(nf);
    jft_times_t(b.data(), false);
    for (std::size_t c = 0; c < nf; ++c) b[c] -= g_f[c];

    bool ok = true;
    out.linear_iterations = solve_reduced(b, eta, min_it, max_it, ok);
    if (!ok) return out;

    // Back substitution: dx_e = -C^-1 (g_e + J_e^T J_f dx_f).
    pool.parallel_for(point_off.size(), [&](std::size_t j0, std::size_t j1) {
      for (std::size_t j = j0; j < j1; ++j) {
        const int e = point_off[j];
        double u[3] = {0, 0, 0};
        for (std::size_t k = pt_begin[j]; k < pt_begin[j + 1]; ++k) {
          jf_times(dx_f.data(), k, &t[2 * k]);
          const bool depth_row_k = has_depth && o_dw[k] != 0;
          if (depth_row_k) td[k] = jf_depth(dx_f.data(), k);
          if (e < 0) continue;
          const double* J = &Jx[6 * k];
          for (int c = 0; c < 3; ++c) u[c] += J[c] * t[2 * k] + J[3 + c] * t[2 * k + 1];
          if (depth_row_k)
            for (int c = 0; c < 3; ++c) u[c] += dJx[3 * k + c] * td[k];
        }
        if (e < 0) continue;
        for (int c = 0; c < 3; ++c) u[c] += g_e[e + c];
        const double* Ci = &Cinv[9 * j];
        for (int a = 0; a < 3; ++a) dx_e[e + a] = -(Ci[3 * a] * u[0] + Ci[3 * a + 1] * u[1] + Ci[3 * a + 2] * u[2]);
      }
    });

    // Predicted decrease: -m . (r + m / 2), m = J dx (t already holds J_f dx_f).
    out.model_cost_change = -pool.sum(nobs, [&](std::size_t k) {
      double m0 = t[2 * k], m1 = t[2 * k + 1];
      const int e = point_off[o_pt[k]];
      if (e >= 0) {
        const double* J = &Jx[6 * k];
        m0 += J[0] * dx_e[e] + J[1] * dx_e[e + 1] + J[2] * dx_e[e + 2];
        m1 += J[3] * dx_e[e] + J[4] * dx_e[e + 1] + J[5] * dx_e[e + 2];
      }
      return m0 * (r[2 * k] + m0 / 2) + m1 * (r[2 * k + 1] + m1 / 2);
    });
    if (has_depth) {
      out.model_cost_change -= pool.sum(nobs, [&](std::size_t k) {
        if (o_dw[k] == 0) return 0.0;
        double m = td[k];
        const int e = point_off[o_pt[k]];
        if (e >= 0) {
          const double* J = &dJx[3 * k];
          m += J[0] * dx_e[e] + J[1] * dx_e[e + 1] + J[2] * dx_e[e + 2];
        }
        return m * (dr[k] + m / 2);
      });
    }
    if (!fsets.empty()) {
      factors_times(dx_f.data());
      for (const FactorSet& fs : fsets) {
        out.model_cost_change -= pool.sum(fs.count, [&](std::size_t f) {
          const double* m = fs.mf(f);
          const double* rf = fs.rf(f);
          double v = 0;
          for (int row = 0; row < fs.rows; ++row) v += m[row] * (rf[row] + m[row] / 2);
          return v;
        });
      }
    }

    out.step_norm = retract(dx_f.data(), dx_e.data());
    out.valid = std::isfinite(out.model_cost_change) && out.model_cost_change > 0 && std::isfinite(out.step_norm);
    return out;
  }
  // ---------------------------------------------------------------------------
  // Covariance.

  // In-place inverse of a dense symmetric positive definite matrix (n x n), by
  // Cholesky; rows run in parallel. False when it is not positive definite, or a
  // pivot falls below 1e-14 of its diagonal entry: the matrix is singular up to
  // rounding (Ceres's covariance uses the same reciprocal condition number).
  bool dense_spd_inverse(std::vector<double>& A, std::size_t n, std::size_t* failed = nullptr) {
    // A = L L^T, L in the lower triangle.
    for (std::size_t j = 0; j < n; ++j) {
      const double diag = A[j * n + j];
      double d = diag;
      for (std::size_t k = 0; k < j; ++k) d -= A[j * n + k] * A[j * n + k];
      if (!(d > 1e-14 * diag) || !std::isfinite(d)) {
        if (failed) *failed = j;
        return false;
      }
      const double ljj = std::sqrt(d);
      A[j * n + j] = ljj;
      pool.parallel_for(n - j - 1, [&](std::size_t a0, std::size_t a1) {
        for (std::size_t a = a0; a < a1; ++a) {
          const std::size_t i = j + 1 + a;
          double v = A[i * n + j];
          for (std::size_t k = 0; k < j; ++k) v -= A[i * n + k] * A[j * n + k];
          A[i * n + j] = v / ljj;
        }
      }, 64);
    }
    // Columns of L^-1, then A^-1 = L^-T L^-1 (lower triangle, mirrored).
    std::vector<double> Li(n * n, 0.0);
    pool.parallel_for(n, [&](std::size_t c0, std::size_t c1) {
      for (std::size_t c = c0; c < c1; ++c) {
        Li[c * n + c] = 1 / A[c * n + c];
        for (std::size_t i = c + 1; i < n; ++i) {
          double v = 0;
          for (std::size_t k = c; k < i; ++k) v -= A[i * n + k] * Li[k * n + c];
          Li[i * n + c] = v / A[i * n + i];
        }
      }
    }, 8);
    pool.parallel_for(n, [&](std::size_t i0, std::size_t i1) {
      for (std::size_t i = i0; i < i1; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
          double v = 0;
          for (std::size_t k = i; k < n; ++k) v += Li[k * n + i] * Li[k * n + j];
          A[i * n + j] = v;
        }
    }, 8);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < i; ++j) A[j * n + i] = A[i * n + j];
    return true;
  }

  // The camera-side columns and Jacobian rows of observation k's residual rows:
  // up to 3 rows (2 reprojection, 1 depth) over pose, intrinsics and depth blocks.
  struct ObsRows {
    int rows = 0;
    int off[3] = {-1, -1, -1}, size[3] = {0, 0, 0};
    double J[3][3 * kMaxParams] = {};  // [block][row * size + col]
    double X[3][3] = {};               // point Jacobian per row
  };
  ObsRows obs_rows(std::size_t k) const {
    ObsRows o;
    const bool depth = has_depth && o_dw[k] != 0;
    o.rows = depth ? 3 : 2;
    if (o_pose[k] >= 0) {
      o.off[0] = o_pose[k];
      o.size[0] = 6;
      for (int c = 0; c < 6; ++c) {
        o.J[0][c] = Jp[12 * k + c];
        o.J[0][6 + c] = Jp[12 * k + 6 + c];
        if (depth) o.J[0][12 + c] = dJp[6 * k + c];
      }
    }
    if (o_intr[k] >= 0) {
      o.off[1] = o_intr[k];
      o.size[1] = np;
      for (int c = 0; c < np; ++c) {
        o.J[1][c] = Jk[2 * static_cast<std::size_t>(np) * k + c];
        o.J[1][np + c] = Jk[2 * static_cast<std::size_t>(np) * k + np + c];
      }
    }
    if (depth && o_dep[k] >= 0) {
      o.off[2] = o_dep[k];
      o.size[2] = 2;
      o.J[2][4] = dJc[2 * k];
      o.J[2][5] = dJc[2 * k + 1];
    }
    for (int c = 0; c < 3; ++c) {
      o.X[0][c] = Jx[6 * k + c];
      o.X[1][c] = Jx[6 * k + 3 + c];
      if (depth) o.X[2][c] = dJx[3 * k + c];
    }
    return o;
  }

  void covariance(const std::vector<int>& want_points, std::size_t max_unknowns, std::vector<double>& pose_cov,
                  std::vector<double>& point_cov) {
    if (nf > max_unknowns)
      throw std::runtime_error("covariance: " + std::to_string(nf) + " camera-side unknowns, more than the limit of " +
                               std::to_string(max_unknowns));
    // Unscaled, robustified Jacobian at the current parameters.
    have_scaling = false;
    std::fill(f_scale.begin(), f_scale.end(), 1.0);
    std::fill(e_scale.begin(), e_scale.end(), 1.0);
    linearize(false);
    const std::size_t n = nf;
    std::vector<double> Sd(n * n, 0.0);
    // Point blocks C_j = J_e^T J_e (undamped) and their inverses.
    // A free point seen from fewer than two images absorbs its observations entirely:
    // it is left out, which is the limit of marginalising it.
    std::vector<char> point_ok(point_off.size(), 1), point_used(point_off.size(), 1);
    for (std::size_t j = 0; j < point_off.size(); ++j) {
      if (point_off[j] < 0) continue;
      int images = 0;
      for (std::size_t k = pt_begin[j]; k < pt_begin[j + 1]; ++k)
        if (k == pt_begin[j] || o_img[k] != o_img[k - 1]) ++images;
      if (images < 2) {
        point_used[j] = point_ok[j] = 0;
        continue;
      }
      double C[9] = {};
      for (std::size_t k = pt_begin[j]; k < pt_begin[j + 1]; ++k) {
        const ObsRows o = obs_rows(k);
        for (int row = 0; row < o.rows; ++row)
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) C[3 * a + b] += o.X[row][a] * o.X[row][b];
      }
      point_ok[j] = spd_inverse(C, 3);
      std::copy(C, C + 9, &Cinv[9 * j]);
    }
    // S = sum over residuals of J_f^T J_f - sum over points E_j C_j^-1 E_j^T.
    for (std::size_t j = 0; j < point_off.size(); ++j) {
      if (!point_used[j]) continue;
      const bool eliminate = point_off[j] >= 0 && point_ok[j];
      // E_j as a list of (column, 3 values).
      std::vector<std::pair<int, std::array<double, 3>>> E;
      for (std::size_t k = pt_begin[j]; k < pt_begin[j + 1]; ++k) {
        const ObsRows o = obs_rows(k);
        for (int b1 = 0; b1 < 3; ++b1) {
          if (o.off[b1] < 0) continue;
          for (int c1 = 0; c1 < o.size[b1]; ++c1) {
            const auto col = static_cast<std::size_t>(o.off[b1] + c1);
            for (int b2 = 0; b2 < 3; ++b2) {
              if (o.off[b2] < 0) continue;
              for (int c2 = 0; c2 < o.size[b2]; ++c2) {
                double v = 0;
                for (int row = 0; row < o.rows; ++row) v += o.J[b1][row * o.size[b1] + c1] * o.J[b2][row * o.size[b2] + c2];
                Sd[col * n + static_cast<std::size_t>(o.off[b2] + c2)] += v;
              }
            }
            if (eliminate) {
              std::array<double, 3> e{};
              for (int row = 0; row < o.rows; ++row)
                for (int a = 0; a < 3; ++a) e[static_cast<std::size_t>(a)] += o.J[b1][row * o.size[b1] + c1] * o.X[row][a];
              E.push_back({static_cast<int>(col), e});
            }
          }
        }
      }
      if (!eliminate) continue;
      const double* Ci = &Cinv[9 * j];
      for (const auto& [c1, e1] : E) {
        double w[3];
        for (int a = 0; a < 3; ++a) w[a] = Ci[3 * a] * e1[0] + Ci[3 * a + 1] * e1[1] + Ci[3 * a + 2] * e1[2];
        for (const auto& [c2, e2] : E)
          Sd[static_cast<std::size_t>(c1) * n + static_cast<std::size_t>(c2)] -= w[0] * e2[0] + w[1] * e2[1] + w[2] * e2[2];
      }
    }
    for (const FactorSet& fs : fsets) {
      for (std::size_t f = 0; f < fs.count; ++f) {
        const double* J = fs.Jf(f);
        for (int s1 = 0; s1 < fs.nslots; ++s1) {
          if (fs.off(f, s1) < 0) continue;
          for (int s2 = 0; s2 < fs.nslots; ++s2) {
            if (fs.off(f, s2) < 0) continue;
            for (int c1 = 0; c1 < fs.slot_size[s1]; ++c1)
              for (int c2 = 0; c2 < fs.slot_size[s2]; ++c2) {
                double v = 0;
                for (int row = 0; row < fs.rows; ++row)
                  v += J[row * fs.cols + fs.slot_base[s1] + c1] * J[row * fs.cols + fs.slot_base[s2] + c2];
                Sd[static_cast<std::size_t>(fs.off(f, s1) + c1) * n + static_cast<std::size_t>(fs.off(f, s2) + c2)] += v;
              }
          }
        }
      }
    }
    // Held coordinates: a unit diagonal, zeroed again afterwards.
    const std::vector<char> free = free_columns();
    for (std::size_t c = 0; c < n; ++c) {
      if (free[c]) continue;
      for (std::size_t a = 0; a < n; ++a) Sd[c * n + a] = Sd[a * n + c] = 0;
      Sd[c * n + c] = 1;
    }
    std::size_t failed = 0;
    if (n > 0 && !dense_spd_inverse(Sd, n, &failed)) {
      std::string what = "unknown " + std::to_string(failed);
      for (const FBlock& fb : fblocks) {
        if (static_cast<int>(failed) < fb.offset || static_cast<int>(failed) >= fb.offset + fb.size) continue;
        static constexpr const char* kKinds[] = {"pose of image",   "intrinsics block",          "prior set",
                                                 "prior set scale", "Manhattan frame",           "depth correction of image",
                                                 "mean of intrinsics group"};
        static_assert(sizeof(kKinds) / sizeof(kKinds[0]) == static_cast<std::size_t>(BlockKind::IntrinsicsGroup) + 1,
                      "a name per block kind");
        what = std::string(kKinds[static_cast<int>(fb.kind)]) + " " + std::to_string(fb.index) + ", coordinate " +
               std::to_string(static_cast<int>(failed) - fb.offset);
      }
      throw std::runtime_error("covariance: the system is singular at " + what +
                               "; some freedom is not held (gauge) or not observed");
    }
    for (std::size_t c = 0; c < n; ++c) {
      if (free[c]) continue;
      for (std::size_t a = 0; a < n; ++a) Sd[c * n + a] = Sd[a * n + c] = 0;
    }
    // Poses.
    const std::size_t n_img = pose_off.size();
    pose_cov.assign(36 * n_img, 0.0);
    for (std::size_t i = 0; i < n_img; ++i) {
      const int o = pose_off[i];
      if (o < 0) continue;
      double* P = &pose_cov[36 * i];
      for (int a = 0; a < 6; ++a)
        for (int b = 0; b < 6; ++b)
          P[6 * a + b] = Sd[static_cast<std::size_t>(o + a) * n + static_cast<std::size_t>(o + b)];
      // A pose whose heading the gauge holds (D83) has its rotation in the basis B of
      // heading_basis, dtheta = B delta; back to the pose tangent: P <- T P T^T with
      // T = diag(B, I). Its rotation block is then singular along the vertical.
      if (basis_image.empty() || basis_of[i] < 0) continue;
      const double* B = &basis[9 * static_cast<std::size_t>(basis_of[i])];
      double Q[36];
      for (int a = 0; a < 6; ++a)  // Q = T P
        for (int b = 0; b < 6; ++b)
          Q[6 * a + b] = a < 3 ? B[3 * a] * P[b] + B[3 * a + 1] * P[6 + b] + B[3 * a + 2] * P[12 + b] : P[6 * a + b];
      for (int a = 0; a < 6; ++a)  // P = Q T^T
        for (int b = 0; b < 6; ++b)
          P[6 * a + b] = b < 3 ? Q[6 * a] * B[3 * b] + Q[6 * a + 1] * B[3 * b + 1] + Q[6 * a + 2] * B[3 * b + 2] : Q[6 * a + b];
    }
    // Points: C^-1 + C^-1 E^T Sigma_f E C^-1.
    point_cov.assign(9 * want_points.size(), 0.0);
    for (std::size_t q = 0; q < want_points.size(); ++q) {
      const auto j = static_cast<std::size_t>(want_points[q]);
      if (j >= point_off.size() || point_off[j] < 0) continue;
      double* out = &point_cov[9 * q];
      if (!point_ok[j]) {
        for (int a = 0; a < 9; ++a) out[a] = std::nan("");
        continue;
      }
      std::vector<std::pair<int, std::array<double, 3>>> E;
      for (std::size_t k = pt_begin[j]; k < pt_begin[j + 1]; ++k) {
        const ObsRows o = obs_rows(k);
        for (int b1 = 0; b1 < 3; ++b1) {
          if (o.off[b1] < 0) continue;
          for (int c1 = 0; c1 < o.size[b1]; ++c1) {
            std::array<double, 3> e{};
            for (int row = 0; row < o.rows; ++row)
              for (int a = 0; a < 3; ++a) e[static_cast<std::size_t>(a)] += o.J[b1][row * o.size[b1] + c1] * o.X[row][a];
            E.push_back({o.off[b1] + c1, e});
          }
        }
      }
      // M = E^T Sigma_f E (3 x 3).
      double M[9] = {};
      for (const auto& [c1, e1] : E)
        for (const auto& [c2, e2] : E) {
          const double s = Sd[static_cast<std::size_t>(c1) * n + static_cast<std::size_t>(c2)];
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) M[3 * a + b] += e1[static_cast<std::size_t>(a)] * s * e2[static_cast<std::size_t>(b)];
        }
      const double* Ci = &Cinv[9 * j];
      double T[9];
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) T[3 * a + b] = Ci[3 * a] * M[b] + Ci[3 * a + 1] * M[3 + b] + Ci[3 * a + 2] * M[6 + b];
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          out[3 * a + b] = Ci[3 * a + b] + T[3 * a] * Ci[b] + T[3 * a + 1] * Ci[3 + b] + T[3 * a + 2] * Ci[6 + b];
    }
  }

};

CpuBackend::CpuBackend(const Problem& problem, const SolverOptions& options, const Gauge& gauge)
    : impl_(std::make_unique<Impl>(problem, options, gauge)) {}

CpuBackend::~CpuBackend() = default;

double CpuBackend::cost() { return impl_->cost_of(impl_->cur); }

void CpuBackend::cost_by_type(double* out) { impl_->cost_by_type(out); }

void CpuBackend::covariance(const std::vector<int>& points, std::size_t max_unknowns, std::vector<double>& pose_cov,
                            std::vector<double>& point_cov) {
  impl_->covariance(points, max_unknowns, pose_cov, point_cov);
}

void CpuBackend::linearize(bool compute_scaling) { impl_->linearize(compute_scaling); }

double CpuBackend::gradient_max_norm() const { return impl_->gmax; }

double CpuBackend::parameter_norm() const { return impl_->parameter_norm(); }

StepResult CpuBackend::compute_step(double radius, double eta, int min_linear_iterations, int max_linear_iterations) {
  return impl_->compute_step(radius, eta, min_linear_iterations, max_linear_iterations);
}

bool CpuBackend::candidate_cost(double* cost) {
  *cost = impl_->cost_of(impl_->cand);
  return std::isfinite(*cost);
}

void CpuBackend::accept_candidate() {
  impl_->cur.swap(impl_->cand);
}

void CpuBackend::write_back(Problem& problem) const { impl_->write_back(problem); }

}  // namespace jba::cpu
