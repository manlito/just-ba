#pragma once

// The device interface under the shared GPU host logic (D96): buffers, dispatches of
// the shared kernels, and the optional direct factorization of strategy B. Metal
// (backends/metal) and CUDA (backends/cuda) implement it; everything above it is in
// backends/gpu/src/backend.cpp.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "jba/gpu/layout.h"

namespace jba::gpu {

using jba_gpu::Args;
using jba_gpu::Op;
using jba_gpu::State;

// The kernels of backends/gpu/kernels/solver.inc, in this order; kKernelNames spells
// them as they are named there.
enum class Kernel : int {
  LinearizeSimplePinhole,
  LinearizePinhole,
  LinearizeSimpleRadial,
  LinearizeRadial,
  LinearizeOpenCV,
  LinearizeOpenCVFisheye,
  ScaleObservations,
  ScaleFactors,
  ChunkPartial,
  BlockFinish,
  BlockGather,
  PointColnorm,
  Damping,
  PointBlocks,
  SchurPoints,
  FactorsTimes,
  RhsPoints,
  BackSubstitute,
  FactorModel,
  Reduce,
  PcgVectorsInit,
  PcgInit,
  PcgPrecondition,
  PcgRho,
  PcgDirection,
  PcgAlpha,
  PcgUpdate,
  PcgReset,
  PcgTest,
  SchurTiles,
  TileFinish,
  ObsSchurE,
  ObsSchurG,
  GatherFinish,
  Count,
};

inline constexpr const char* kKernelNames[] = {
    "linearize_simple_pinhole", "linearize_pinhole", "linearize_simple_radial", "linearize_radial",
    "linearize_opencv", "linearize_opencv_fisheye", "scale_observations", "scale_factors", "chunk_partial",
    "block_finish", "block_gather", "point_colnorm", "damping", "point_blocks", "schur_points",
    "factors_times", "rhs_points", "back_substitute", "factor_model", "reduce", "pcg_vectors_init",
    "pcg_init", "pcg_precondition", "pcg_rho", "pcg_direction", "pcg_alpha", "pcg_update", "pcg_reset",
    "pcg_test", "schur_tiles", "tile_finish", "obs_schur_e", "obs_schur_g", "gather_finish"};
static_assert(sizeof(kKernelNames) / sizeof(kKernelNames[0]) == static_cast<std::size_t>(Kernel::Count));

// A device buffer and its host side: on Metal the same shared memory, on CUDA a host
// mirror (only for buffers allocated host-visible; `host` is null otherwise).
// `address` is the device address the kernels see.
struct Buffer {
  void* host = nullptr;
  std::uint64_t address = 0;
  std::size_t bytes = 0;
};

// Thrown where the device's memory, or a 32-bit index of strategy B, does not reach:
// LinearSolverType::Auto then takes the iterative solver (D102).
struct DoesNotFit : std::runtime_error {
  using std::runtime_error::runtime_error;
};

enum class FactorStatus {
  Solved,
  NotPositiveDefinite,  // the step falls back to conjugate gradients
  Failed,               // the solver failed for another reason: the step falls back; repeated, an error
  OutOfMemory,          // the factorization could not get its memory
};

// Factorization of the reduced camera system in double (strategy B), lower triangle
// in compressed columns. analyze() once per solve (throws DoesNotFit when the
// factorization cannot fit); factor_solve() per step.
class DirectSolver {
 public:
  virtual ~DirectSolver() = default;
  virtual void analyze(std::size_t n, const std::vector<std::int64_t>& column_starts,
                       const std::vector<int>& rows) = 0;
  // Factorizes the matrix with these values and solves in place.
  virtual FactorStatus factor_solve(const std::vector<double>& values, std::vector<double>& rhs) = 0;
  // Where the solver runs on the device (D175): set_sources() after analyze() gives each
  // value's place among the tiles' values, and factor_solve_tiles() then takes the
  // values and the right-hand side from device buffers, in single precision, and leaves
  // the solution in x, on the device and on its host side.
  virtual bool on_device() const { return false; }
  virtual void set_sources(const std::vector<std::uint32_t>& /*src*/) {}
  virtual FactorStatus factor_solve_tiles(const Buffer& /*tile_vals*/, const Buffer& /*b*/, const Buffer& /*x*/) {
    return FactorStatus::Failed;
  }
};

// Conjugate gradients on the formed reduced camera matrix on the device (D176), for the
// tiles it was made with.
class MatrixSolver {
 public:
  virtual ~MatrixSolver() = default;
  // S x = b by cpu::pcg's loop in double; the solution in x, on the device and on its
  // host side. False when the matrix is not positive definite (or a value not finite).
  virtual bool solve(const Buffer& tile_vals, const Buffer& b, const Buffer& x, double eta, int min_it, int max_it,
                     int* iterations) = 0;
};

// The points' side of a solve in double on the device (D175): the reprojection cost
// and the whitened residuals it leaves, the points' retraction, scale and norms. The
// host then keeps only the cameras' side, and no per-point or per-observation array
// crosses the bus during the iterations.
struct PointSideData {
  int model = 0;  // jba::CameraModel
  Args args{};
  std::size_t n_img = 0;
  std::size_t intr_size = 0;  // intrinsics values, every block's
  double loss_scale = 1;
  const double* xy = nullptr;      // 2 per observation, in pixels
  const double* w = nullptr;       // 1 per observation
  const double* points = nullptr;  // 3 per point
  double centre[3] = {0, 0, 0};    // what Args::points is relative to
};

class PointSide {
 public:
  virtual ~PointSide() = default;
  // The reprojection cost at the current or the candidate points, with these poses and
  // intrinsics; the residuals are kept for load().
  virtual double cost(bool candidate, const std::vector<double>& poses, const std::vector<double>& intr) = 0;
  // The current points and their residuals into Args::points and Args::hres.
  virtual void load() = 0;
  // Args::e_scale (and its double) from Args::diag_e: 1 / (1 + column norm).
  virtual void set_scale() = 0;
  // max |g_e / e_scale|.
  virtual double gradient_max() = 0;
  // Candidate points = current + e_scale dx_e; the squared length of the change.
  virtual double step() = 0;
  virtual void accept() = 0;
  // The squared norm of the current free points.
  virtual double norm2() = 0;
  virtual void read(std::vector<double>& points) = 0;
};

// What a device needs to list strategy B's tile entries of the observations itself
// (D175); see GpuBackend's tile_entries for what an entry is and their order.
struct TileListInput {
  Args args{};
  std::size_t nblocks = 0;
  std::vector<std::int32_t> block_at;  // camera-side offset -> block
  struct Block {
    std::int32_t role = -1;  // pose 0, intrinsics 1, depth 2; -1: no observations
    std::uint32_t q0 = 0, q1 = 0;  // its places in the role's list
  };
  std::vector<Block> blocks;
  // The factors' entries per block, after the observations' in their tiles.
  struct FactorEntry {
    std::uint32_t b;
    jba_gpu::TileEntry entry;
  };
  std::vector<std::vector<FactorEntry>> factors;
  // Called with the number of entries before they are allocated; throws DoesNotFit.
  std::function<void(std::size_t)> check;
};

struct TileCount {
  std::uint32_t a, b;
  std::size_t entries;
};

class Device {
 public:
  virtual ~Device() = default;
  virtual std::string name() const = 0;

  // `bytes` (at least 16), copied from `init` (which holds that many) or zeroed. A
  // host-visible buffer has a host side the host may read and write (with to_device /
  // to_host). Throws DoesNotFit when the memory is not there.
  virtual Buffer alloc(std::size_t bytes, const void* init, bool host_visible) = 0;
  // A buffer whose initial values the host writes, all of them, at *values before the
  // next call on this device: set-up then builds its lists in place instead of copying
  // them. False, with nothing allocated, where they must come with alloc().
  virtual bool alloc_in_place(std::size_t /*bytes*/, Buffer* /*b*/, void** /*values*/) { return false; }
  // Whether the linearize kernels scale the Jacobian's columns themselves (Op::mode 1),
  // so that a linearization after the first needs no scale_observations and is one
  // batch of dispatches (D173).
  virtual bool linearize_scales() const { return false; }
  // Whether iterative_schur may form the reduced camera matrix on the device and run
  // its conjugate gradients on the host (D174). bind() must then take a second call,
  // after further alloc()s, that keeps every buffer's contents.
  virtual bool forms_matrix() const { return false; }
  // How many conjugate gradients iterations planning that matrix costs, per pair of a
  // point's observations per observation; the solve must have taken that many first.
  virtual double plan_iterations() const { return 3; }
  // Those conjugate gradients on the device (D176): where forms_matrix_on_device(),
  // matrix_solver() makes them; else the host runs them, on the tiles it reads.
  virtual bool forms_matrix_on_device() const { return false; }
  virtual std::unique_ptr<MatrixSolver> matrix_solver(const std::vector<jba_gpu::FBlockDesc>& /*blocks*/,
                                                      const std::vector<jba_gpu::Tile>& /*tiles*/) {
    return nullptr;
  }
  // Device memory still free for this process's allocations, as far as it is known.
  virtual std::size_t free_memory() const { return std::numeric_limits<std::size_t>::max(); }
  // Host side to device after the host wrote it, and back before the host reads it.
  // No-ops where the memory is shared. to_device may return before the copy is done:
  // the host writes that host side again only after a finish() or a to_host().
  virtual void to_device(const Buffer& b) = 0;
  virtual void to_host(const Buffer& b) = 0;

  // The argument structure and the state every dispatch sees; after setup, and again
  // where forms_matrix() says so.
  virtual void bind(const Args& args, const Buffer& state) = 0;

  // A batch of dispatches, run in order; finish() waits for it and brings the state
  // to the host.
  virtual void begin() = 0;
  // n threads, each with its own index (gid), in groups of the device's choosing.
  virtual void dispatch_threads(Kernel k, std::size_t n, const Op& op) = 0;
  // `groups` groups of `threads` threads each.
  virtual void dispatch_groups(Kernel k, std::size_t groups, std::size_t threads, const Op& op) = 0;
  virtual void finish() = 0;
  // finish(), and these buffers to the host: one wait where the device can.
  virtual void finish_and_read(std::initializer_list<const Buffer*> buffers) {
    finish();
    for (const Buffer* b : buffers) to_host(*b);
  }

  // Runs f with whatever per-call scope the device needs (an autorelease pool on Metal).
  virtual void scoped(const std::function<void()>& f) { f(); }

  // Strategy B's factorization, or null where this device has none.
  virtual std::unique_ptr<DirectSolver> direct_solver() { return nullptr; }

  // The points' side in double on this device (D175), after bind(); null where the host
  // does it. has_point_side() says which, before the buffers are allocated.
  virtual bool has_point_side() const { return false; }
  virtual std::unique_ptr<PointSide> point_side(const PointSideData& /*data*/) { return nullptr; }

  // Strategy B's tile entries listed on the device (D175): their buffer, and the count
  // of each tile that has any, by a, then b. False where the host lists them.
  virtual bool list_tiles(const TileListInput& /*in*/, Buffer* /*entries*/, std::vector<TileCount>* /*tiles*/) {
    return false;
  }
};

}  // namespace jba::gpu
