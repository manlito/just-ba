# 07. Roadmap

Milestones are ordered so that correctness is established before speed, and the main
use case (pose priors from a phone) is reached as early as possible. No dates: each
milestone has an exit condition instead.

## Milestone 0: decisions and spikes

- Language is decided: C++ (document 06). Set up the build (C++23, D52; CMake) on Linux,
  macOS and Windows.
- Spike the symbolic tool on the reprojection residual: derive, emit for CPU and one
  GPU target, check against finite differences.
- Build Ceres 2.2.0 minimally and run it on one BAL problem from our harness.
- Fix the on-disk problem format used by the CLI and tests.

Exit: language chosen, one generated residual verified, Ceres runs in CI.

Results (2026-11-14, measured on the owner's M5 Pro):

- Build: C++23 (D52), CMake, Ninja or the platform default. First CI run
  (2026-11-14, manual trigger, D49) passed on Ubuntu 24.04 (GCC), macOS 15
  (Apple clang) and Windows Server 2025 (MSVC 14.51), with no compiler warnings.
- Symbolic tool: wrenfold (D45). Reprojection residual for SIMPLE_PINHOLE,
  PINHOLE, SIMPLE_RADIAL and RADIAL, emitted for the CPU and for Metal. Jacobians
  match central finite differences on 864 cases including edge cases (worst
  relative error 6e-10). 119 to 241 operations per observation with all
  Jacobians.
- Metal: the kernels give bit-identical results to the CPU code instantiated in
  float. Against double, Jacobians agree to about 3e-7 relative, residuals to
  about 1e-4 px. Moving the principal point to the origin only lowers that to
  about 0.8e-4 px: the floor is float rounding of pixel values of a few hundred.
  Milestone 4 should not expect conditioning alone to fix residual precision.
- Ceres 2.2.0 (minimal, Eigen only) solves BAL ladybug-49 (49 images, 31,843
  observations) to convergence in 31 iterations, 0.48 s. Its initial cost agrees
  with just-ba's CPU evaluation to 5e-15, which also checks the BAL conversion and
  the residual against an independent Ceres functor.
- Problem file format: document 11 (D48).

- Ceres in CI: the Linux job builds Ceres 2.2.0 (about 8 minutes, cached
  afterwards) and solves ladybug-49. Exit condition met.
- The Metal test also passed on the hosted macOS 15 Apple Silicon runner. One run is
  not yet proof of reliability (document 08), so it stays informational for now.
- One full CI run used about 24 minutes of the private-repository quota (macOS
  counts 10x, Windows 2x); with the Ceres cache warm, about 15.

## Milestone 1: CPU reference, plain bundle adjustment

- Problem data structures, block fixing, ordering.
- Reprojection residual; camera models SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL.
- Several intrinsics blocks of one model, one per image at most (D53), so BAL runs
  as-is; one block stays the fast path.
- Levenberg-Marquardt loop, implicit Schur with conjugate gradients, block-Jacobi
  preconditioner.
- Robust losses.
- Gauge fixing for problems without priors.
- CLI: load BAL, solve, write history as JSON.
- Builds and tests on Linux, macOS and Windows from the start.
- Progress and cancellation callback in the solver API.
- Level 1 and Level 2 tests against Ceres (document 05).

Exit: matches Ceres final cost on the BAL test set in double precision.

Results (2026-11-14, M5 Pro, 18 threads unless stated):

- Built: problem setup with fixed blocks and partially freed intrinsics, the
  Levenberg-Marquardt loop (D54), implicit Schur with conjugate gradients and the
  Schur-Jacobi preconditioner (D55), four robust losses (D56), automatic gauge (D57),
  progress and cancellation callback, `just-ba solve` with JSON history.
- Level 1 against Ceres: residuals and Jacobians agree with Ceres's automatic
  differentiation to 1.3e-14 for all four models; losses to 1e-15.
- Level 2, synthetic (14 cases: every model, fixed blocks, sigma, shared and
  per-image intrinsics, three losses with 5% outliers), both solvers run to tight
  tolerances: final costs agree to 1e-15 to 2e-12, camera centres to 1e-15 (2e-8
  with all shared intrinsics free), rotations exactly.
- Level 2, BAL test set (the smallest problem of each family, no gauge, D60):

  | Problem | Final cost, relative difference | Iterations, just-ba / Ceres | Time, just-ba / Ceres |
  |---|---|---|---|
  | ladybug-49 | 6.0e-9 | 35 / 35 | 0.76 s / 1.51 s |
  | trafalgar-21 | 1.0e-8 | 8 / 8 | 0.34 s / 0.70 s |
  | dubrovnik-16 | 7.4e-11 | 12 / 12 | 0.79 s / 1.35 s |
  | final-93 | 3.8e-10 | 6 / 6 | 1.77 s / 2.24 s |
  | venice-52 | 1.6e-4 at 300 iterations, 2.7e-7 at 2,000 | 232 / 190 at 300 | |

  Times with 3 threads each, three runs in parallel; indicative only. The cost
  differences are those with Ceres on one thread, which is how the parity tool now
  runs it (D63); they were measured again on 2026-11-14 and are repeatable. With
  several threads Ceres's end point varies from run to run, on ladybug-49 between
  1e-9 and 5e-7 (document 12).
- Histories match to 12 digits until the first inner solve long enough for rounding
  to change its stopping iteration (iteration 3 on trafalgar). Our own solver built
  without fused multiply-add diverges from itself at the same point, so this is
  rounding sensitivity, not a difference in the method.
- Results are bit-identical for 1 to 18 threads (D59).

Status: done. Exit met on four of the five problems at better than 1e-8, venice-52
with the longer run (D60). Tested on macOS (owner's Mac) and, in a quick CI run
(D61) on 2026-11-14, on Ubuntu 24.04 and Windows Server 2025, with no compiler
warnings. A quick CI run takes about 1.5 minutes and bills about 6 minutes.

## Milestone 2: the main use case on CPU

Before the features, from the review of milestones 0 and 1 (document 12). The
review and the first features were done in parallel and merged on 2026-11-14; the
status of each item after the merge:

- Done (D81): a stored baseline of times and iteration counts (`bench/`), so the
  regression rule of document 05 can be applied to every residual added from here.
- Done (D75): the CPU backend extended for several residual types. Iteration
  histories of the four fast BAL problems are bit-identical to the review's code.
- Done (D67, D80): one loss per residual type in the options, and the `loss.*` file
  sections.
- Done (D66): the automatic gauge made aware of priors.
- Done (D74, D79): the Python boundary copies arrays and normalises quaternions on
  the way in; public headers are separated from internal ones.
- Done (D62, document 12): the two small differences from Ceres in the trust-region
  loop, and the small input and output fixes.
- Done: Ceres harness cost functors for both prior types and the two new camera
  models (Level 1 and Level 2 results below).

Then:

- Relative and global pose prior residuals; transform for a global prior set.
- Starting poses built from the priors; reporting of unconnected groups.
- Relative priors taken as a caller-supplied list; helper to build the list from
  poses and pairs; reporting of down-weighted priors.
- Remaining camera models: OPENCV, OPENCV_FISHEYE.
- Triangulation from prior poses.
- Track building, stages 1 and 2 (document 04).
- Outlier filtering and re-solve loop.
- Synthetic generator with drift, jumps and outliers.
- Python bindings, first version.

Exit: a real ARKit or ARCore session goes from keypoints, matches and noisy poses to
a refined reconstruction through the Python API, and the synthetic tests recover
ground truth within tolerance.

This is the proof of concept. The repository goes public after it, with the licence
and contribution files in place and hosted CI switched on (document 08).

Results so far (2026-11-14, M5 Pro):

- Built: relative and global pose priors with identity, rigid and similarity set
  transforms (D64, D65, D67); the gauge chosen per group of connected images (D66);
  OPENCV and OPENCV_FISHEYE (D68); unprojection for every model; triangulation on
  rays (D72); track building with an epipolar check of matches, stage 1 and stage 2
  (D69); starting poses from priors with groups reported (D70); the per-residual
  report with down-weighted priors; `refine`, the main use case end to end (D71); the
  synthetic generator (D73).
- Level 1: prior residuals agree with finite differences to 6e-10 and with Ceres's
  automatic differentiation to 2e-15; OPENCV and OPENCV_FISHEYE with Ceres to 2e-14.
- Level 2: 17 new synthetic cases against Ceres (relative priors, outliers in them,
  Huber and Cauchy and no loss on priors, global priors of each relation, both kinds
  together, a pose graph without points, fixed blocks, the new models with and
  without free distortion). Final costs and parameters agree to about 1e-15 with
  identical iteration counts, except with all eight parameters of one shared OPENCV
  or fisheye block free: there the minimum is a flat valley, costs agree to 1e-11
  and parameters to a few 1e-6, about as much as Ceres's own end point moves
  between runs.
- Synthetic scenes through `refine`, median camera centre and rotation error after
  alignment to the truth, against the starting poses built from the priors:

  | Scene | Start | Refined |
  |---|---|---|
  | Room, tracker drift | 4.6 cm, 0.73 deg | 7.6 mm, 0.12 deg |
  | Room, accurate priors (must not get worse) | 5.3 mm, 0.068 deg | 1.2 mm, 0.022 deg |
  | Room, 10% wrong matches | 2.0 cm, 0.30 deg | 2.8 mm, 0.056 deg |
  | Room, 5% wrong relative priors left in | 1.8 cm, 0.35 deg | 3.8 mm, 0.063 deg; all 8 reported, none wrongly |
  | Room, tracking break, priors across it removed | | two groups, 5.6 and 5.8 mm |
  | Room, relative priors plus network priors in a similarity frame, 5% outliers | 2.6 cm, 0.73 deg | 5.5 mm, 0.11 deg; scale within 2.1%; all 4 outliers reported |
  | Room, network priors only | 4.8 cm, 0.87 deg | 2.2 mm, 0.029 deg |
  | Room, frames shuffled | 2.3 cm, 1.1 deg | 6.0 mm, 0.096 deg |
  | Two rooms joined by a doorway | 3.4 cm, 0.36 deg | 6.1 mm, 0.23 deg |
  | Building walked around outside, loop not closed | 16 cm, 1.0 deg | 3.3 mm, 0.010 deg |
  | Room, OPENCV / OPENCV_FISHEYE | 2.4 / 1.5 cm | 4.4 / 0.4 mm |

  With the default relative prior weights measured on ARCore (D77). The synthetic
  trackers drift more in heading than those captures, so the tighter rotation weight
  costs a little on the drifting scenes: room with drift 5.1 mm and 0.090 deg before
  D77.
  Keypoint noise is 0.5 px. With noise-free keypoints the images alone recover the
  truth exactly, so these figures are the scenes' own information limit, not a
  bias. The whole set runs in about 7 seconds.
- Python bindings, first version (D74): problems, solve with callbacks, the report,
  starting poses, track building and `refine`, plus conversion of ARKit and ARCore
  camera-to-world matrices. Tested from Python on a scene built in NumPy: through
  `refine`, a drifting tracker's 7.9 mm and 0.32 deg become 1.2 mm and 0.039 deg.
  The problem files match document 11's reference reader. Built and tested on the
  owner's Mac; added to the CI build on Linux and Windows, not yet run there.
- Real sessions (D78): three ARCore captures from a Pixel 9a, 37 to 58 keyframes,
  keypoints and matches from the owner's matching tool, the tracker's poses and
  relative priors, through `refine` from Python. Results without ground truth:

  | Capture | Refined images | Points | Reprojection, median / p90 | Priors down-weighted | Consecutive poses moved (median) |
  |---|---|---|---|---|---|
  | 20261114-154702 | 37 of 37 | 24,635 | 0.89 / 2.48 px | 0 of 144 | 0.22 deg, 5.9 mm |
  | 20261114-155058 | 51 of 51 | 27,470 | 1.02 / 2.82 px | 2 of 291 | 0.28 deg, 9.6 mm |
  | 20261114-163628, tracking lost three times | 52 of 58, 4 groups | 17,783 | 0.89 / 2.60 px | 21 of 152 | 0.53 deg, 16 mm |

  On the third capture ARCore is up to 13 degrees off within a segment where it was
  about to lose tracking; those priors are the ones down-weighted. Six of its images
  have too few observations to count as refined (D76). The captures also set the
  default relative prior weights (D77).
- Exit met and milestone finished on 2026-11-14, with every item from the review
  done. Baseline (`bench/baseline/apple-m5pro.json`): ladybug-49 31 iterations at
  13 ms each, venice-52 50 at 142 ms, final-93 15 at 112 ms; repeat runs on the
  same machine vary by up to 5% per iteration. CI passes on Linux and Windows, Ceres parity
  included (quick mode).

## Milestone 3: Manhattan prior and depth

- Manhattan prior from line detections: line input, axis assignment, heading
  initialization, the residual, the support test (document 02, section 5).
- Gravity prior.
- Depth residual and per-image depth correction (document 02).
- Per-residual-type cost reporting.
- Result covariances for poses and selected points.
- Export: COLMAP model format plus the library's own format, complete enough for a
  user to continue with their own bundle adjustment.

Exit: on synthetic interiors with heading drift, the Manhattan prior removes the
drift and is refused on non-Manhattan scenes; depth-assisted refinement beats
pose-and-reprojection-only refinement on synthetic data with known truth; all match
Ceres on the same formulation.

Results (2026-11-14, M5 Pro):

- Built: the gravity prior (D82) with a gauge that holds only the reference's
  position and heading when gravity is known (D83); line segments, their assignment
  and the support test (D85), the Manhattan residual (D84) with the frame as the
  rotation gauge of every group it ties (D86); depth at keypoints with per-image
  scale and offset, compared in the reading's units (D87); cost by residual type in
  every solve summary; covariances of poses and points (D88); export to COLMAP's
  text model and `result.*` sections in the own format (D89). Python bindings for
  all of it. The CPU backend takes the new camera-side residuals as factor sets and
  the depth rows next to the reprojection rows.
- Level 1: the gravity, line and depth residuals agree with finite differences to
  6e-11; gravity and depth also with Ceres's automatic differentiation of
  independent functors, to 2e-15. The line residual meets Ceres at Level 2 only
  (document 13).
- Level 2: 26 new synthetic cases against Ceres (gravity with outliers and the
  heading-held gauge; lines with one and three freedoms, outliers, gravity,
  priors, two groups tied only by the frame; depth along the axis and the ray,
  linear and inverse, free scale and offset, outliers, priors, fixed blocks). Final
  costs agree to about 1e-15, 1e-13 for pose graphs without points, whose
  histories differ from Ceres's from the first inner solve already in milestone 2.
- Covariances agree with Ceres's dense SVD covariance to 2e-11 or better, and with
  the spread of 300 noisy runs (observed over predicted variance: median 0.92,
  range 0.78 to 1.19).
- Line assignment on a synthetic room seen from the true poses: frame within 0.05
  degrees, no segment assigned to a wrong axis, 8% left out (nearly horizontal
  planes, which hold both horizontal axes). Support: 1.0 in a Manhattan room, 0.52
  in a mixed one (40% off-axis segments, a wing 30 degrees off), 0.12 for random
  directions, which is refused (threshold 0.35).
- Through `refine`, median camera centre and rotation error after alignment to the
  truth:

  | Scene | Without | With |
  |---|---|---|
  | Room, strong heading drift, Manhattan | 8.9 mm, 0.161 deg | 5.7 mm, 0.062 deg |
  | Two rooms joined by a doorway, strong heading drift, Manhattan | 12 cm, 1.73 deg | 3.6 cm, 0.22 deg |
  | Room, mixed segments, Manhattan | 8.9 mm, 0.161 deg | 5.7 mm, 0.073 deg |
  | Room, random segments, Manhattan | 8.9 mm, 0.161 deg | refused; identical result |
  | Room, drift, metric depth on half the keypoints | 7.6 mm, 0.115 deg | 4.3 mm, 0.092 deg |
  | The same with 5% gross depth errors | 7.6 mm, 0.115 deg | 4.3 mm, 0.084 deg |
  | The same with network depth (10% scale, 5 cm offset per image, both estimated) | 7.6 mm, 0.115 deg | 5.1 mm, 0.108 deg |

  At the pose-only stage, before anything is triangulated, the segments about halve
  the heading drift; the relative priors, weighted for ARCore (D77), still pull
  toward this tracker's larger drift. The images finish the job.
- Iteration histories of the milestone 2 cases (four BAL problems, seven prior
  cases) are bit-identical to milestone 2's. Benchmark: counts and costs unchanged;
  time per iteration, best of ten interleaved runs against a milestone 2 build on
  the same machine, from 12% faster to 2% slower. The machine ran about 10% slower
  than when the baseline was taken, so the baseline file was not replaced.

Status: done. Exit conditions met on synthetic data. Tested on the owner's Mac and, in
a quick CI run (D61) on 2026-11-15, on Ubuntu 24.04 and Windows Server 2025, Ceres
parity included. The first CI run found a covariance test whose problem was
singular but passed on the Mac by rounding; singular systems are now refused on
every platform (D88). Not yet tried: real captures with segments or depth (the
exported ARCore captures carry neither; their `refine` test still passes).
Reviewed in document 13: every figure above reproduces. Fixed after the review:
the covariance of a pose whose heading the gauge holds (D83) was reported in the
gauge's basis, not the pose tangent; the Ceres covariance test now has a gravity
case that compares that pose.

## Milestone 4: Apple backend (Metal)

- Developed on the owner's Apple Silicon machine, the main development machine, so
  the first GPU backend has a fast edit-run-compare loop.
- Backend interface frozen from the CPU experience.
- Metal kernels from the symbolic source, single precision; host-side double for
  decisions. Metal has no double precision, so this milestone is where the
  precision design is proven.
- Deterministic gather-based accumulation.
- Accelerate for the optional direct solve.
- macOS wheels.

Exit: same answers as the CPU reference within tolerance on an M1-class machine,
faster than Ceres with Accelerate on the same machine.

Results (2026-11-14, owner's M5 Pro; the only Apple machine available, so "M1-class"
means Apple Silicon here):

- Built: the Metal backend (D90 to D93). The GPU linearizes the reprojection
  residual from the generated Metal code, scales the Jacobian, forms column norms,
  gradient, point and camera blocks, and solves the step in single precision; the
  host keeps the state and every decision in double, shares its whole setup with
  the CPU backend (`cpu::System`), and linearizes the few camera-side factors and
  the depth rows in double. Both linear strategies: iterative_schur, with the
  conjugate gradients loop and Ceres's stopping test running in batches on the
  device, and sparse_schur, the reduced camera system formed on the GPU by tiles
  and factorized in double by Accelerate's sparse Cholesky (D92), the default on
  Metal. `SolverOptions::backend`, `--backend metal` in the CLI, `Backend.METAL` in
  Python; `refine` runs on it unchanged.
- The precision design held, with three additions the measurements forced (D91):
  residuals from the host's double evaluation, a pivot floor, and a cap on the
  trust-region radius. Conditioning alone does not fix residual precision, as
  milestone 0 predicted; taking the residual from the host does.
- Same answers: the problems of the 55 Ceres parity cases, solved on both backends
  to tight tolerances, with each Metal solver (110 tests): final costs agree with
  the CPU to 1.6e-9 or better (median 1e-11), median camera centres to 8e-5 of the
  scene scale or better (median over the cases 5e-7; the largest are the gravity
  cases, whose heading gauge is path-dependent, D86), rotations to 2e-5 rad. Every Metal
  solve is bit-identical when repeated (D93). The three ARCore captures through
  `refine` pass the same checks on every configuration, with the same reprojection
  medians (0.89, 1.02, 0.89 px).
- Faster than Ceres with Accelerate (D94: SPARSE_SCHUR, 18 threads, the same gauge,
  losses and problem), times best of three for the solve alone:

  | Problem | Ceres + Accelerate | Metal, sparse_schur | Speed-up | Metal, iterative_schur | CPU (double) | Final cost vs Ceres |
  |---|---|---|---|---|---|---|
  | ladybug-49 | 30 it, 0.363 s | 44 it, 0.141 s | 2.6x | 46 it, 0.413 s | 31 it, 0.411 s | 2.9e-5 |
  | trafalgar-21 | 9 it, 0.171 s | 11 it, 0.041 s | 4.2x | 11 it, 0.121 s | 10 it, 0.193 s | 5.2e-8 |
  | dubrovnik-16 | 12 it, 0.564 s | 12 it, 0.053 s | 10.6x | 14 it, 0.156 s | 14 it, 0.283 s | 1.2e-7 |
  | venice-52 | 50 it, 6.224 s | 50 it, 1.016 s | 6.1x | 50 it, 0.801 s | 50 it, 7.103 s | 9.6e-2 (another basin) |
  | final-93 | 8 it, 1.132 s | 10 it, 0.227 s | 5.0x | 20 it, 1.296 s | 15 it, 1.675 s | 5.2e-7 |
  | synthetic pinhole, 50 images | 4 it, 0.360 s | 4 it, 0.054 s | 6.7x | 6 it, 0.039 s | 6 it, 0.049 s | 2.0e-13 |
  | synthetic radial, free shared intrinsics, 30 | 14 it, 0.727 s | 14 it, 0.226 s | 3.2x | 23 it, 0.478 s | 36 it, 0.586 s | 5.3e-8 |
  | synthetic relative priors, 50 | 3 it, 0.320 s | 3 it, 0.046 s | 7.0x | 4 it, 0.031 s | 4 it, 0.029 s | 8.0e-10 |
  | synthetic global similarity, 50 | 3 it, 0.324 s | 3 it, 0.046 s | 7.0x | 4 it, 0.032 s | 4 it, 0.032 s | 1.2e-9 |
  | synthetic OPENCV, 30 | 2 it, 0.107 s | 2 it, 0.019 s | 5.6x | 4 it, 0.025 s | 4 it, 0.017 s | 3.7e-12 |
  | walk, 500 images, 480k observations | 5 it, 0.342 s | 5 it, 0.058 s | 5.9x | 8 it, 0.532 s | 7 it, 1.276 s | 1e-10 |
  | walk, 2,000 images, 1.9M observations | 7 it, 1.670 s | 7 it, 0.279 s | 6.0x | 9 it, 3.283 s | 9 it, 11.47 s | 1e-9 |

  The walks are the main size range (D5): each point seen by 8 neighbouring images,
  relative priors (`bench/run.py --large`, single runs). venice-52 with the gauge
  held is the problem whose end point depends on rounding (D60); at 50 iterations
  neither solver has converged and they sit in different basins. On the three
  captures, refine's solves take 0.41 to 0.89 s on Metal against 1.95 to 4.43 s on
  the CPU. At the small end the CPU backend is as fast or faster (the dense
  synthetic problems), as document 03 expected; choosing the backend by size is
  for later.
- Benchmark baselines for both Metal solvers (`bench/baseline/apple-m5pro-metal-*`),
  with Ceres's figures alongside. The CPU backend's counts and costs are unchanged
  from milestone 3 throughout.
- Not done: macOS wheels. Packaging for PyPI is milestone 6's subject (document 08)
  and none exists yet; the wheel for macOS is built there with the others. The
  Metal backend needs nothing beyond the system frameworks (Metal, Foundation,
  Accelerate), so the wheel needs nothing extra.
- Also not done: strategy B on the CPU, and depth rows on the GPU (they are
  linearized on the host; no capture with depth exists yet to measure against).

Status: done. Exit met on the owner's M5 Pro: same answers as the CPU reference
within single-precision tolerance, and faster than Ceres with Accelerate on every
problem measured, 2.6 to 10.6 times (iterations only; with the whole call timed,
D101, 3.0 to 12.6 times warm, `bench/baseline/apple-m5pro-metal-sparse.json`). No M1 was available, so "M1-class" is shown on
newer Apple Silicon only. macOS wheels moved to milestone 6 with the other wheels.
The Metal tests run by hand where a Metal device is present (label `gpu`). The
shared host side, the trust-region changes and the rest pass a quick CI run (D61)
on 2026-11-15 on Ubuntu 24.04 and Windows Server 2025, Ceres parity included; that
mode has no macOS job, and the full mode runs the Metal tests on the hosted macOS
runner as an informational step (document 08).
Reviewed in document 13: the figures above reproduce (2.5 to 10.8 times when
re-measured). Fixed after the review: sparse_schur stopped the process when no
camera-side block was free, and its conjugate-gradients fallback, which the real
captures need, had no test outside them; both now have Metal cases. "Same answers"
is shown on the parity problems; through `refine` on the captures the backends
agree to about 1e-3 of the scene scale, and no test compares them there (open,
document 00).

## Milestone 5: CUDA backend

- Developed on the owner's laptop (NVIDIA GPU, 8 GB), which has both Linux and
  Windows. Linux is the primary environment for CUDA work and for building the
  competitors; Windows is used to confirm the native Windows build and tests.
- A Google Cloud VM with an NVIDIA L4 (24 GB) can be started by the owner for
  development sessions: interactive work and manual benchmark runs, including the
  large size class. It is not used for CI.
- Mostly a port: the kernels, precision handling and backend interface already work
  on Metal.
- All kernels in single precision by default; double as an option.
- Speed benchmark against Ceres, Caspar and `bae`.
- Explicit reduced system with a direct solver as an option; full-system conjugate
  gradients as an experiment.

Exit: same answers as the CPU reference within single-precision tolerance, and faster
than every competitor at equal accuracy on the small and medium size classes
(50 to 2,000 images). If it is not faster there, this milestone is not finished.
The large class (up to 10,000 images) must be correct and competitive.

Results (2026-11-15, the owner's laptop: RTX 2070 Max-Q 8 GB, i7-9750H, CachyOS,
CUDA 13.4; the M5 Pro for Metal):

- Built: the CUDA backend as the second device under a shared GPU layer (D96 to
  D98). Metal and CUDA compile one kernel source and share one host side; the CUDA
  device is about 240 lines. Strategy A (conjugate gradients on the GPU) and strategy
  B (the reduced camera system formed on the GPU, factorized in double by cuDSS,
  falling back to conjugate gradients where it is not positive definite). `Auto` is
  B with cuDSS. Kernel work for B (each observation's E and G once, stored in list
  order; fixed-shape pose tiles) made the tile kernel 4 times faster on CUDA and
  Metal 4 to 50 percent faster per iteration, with Metal's results bit-identical.
- Same answers: every GPU case (55 parity problems and the cases of their own) on
  CUDA with both solvers agrees with the CPU within the Metal tests' limits and
  repeats bit for bit; all 310 tests pass on Linux (without the slow one), all 312 on
  the Mac (with it; measured in document 15).
- Times are of the whole call to `solve()`, set-up included (D101; document 05).
  "Warm" is a call with the device already started, as in a process that solves more
  than once; "cold" is the first call of a fresh process, device start-up included,
  as a command-line run pays it. Recorded in `bench/baseline/rtx2070maxq-cuda-sparse.json`
  and `bench/competitors/results/rtx2070maxq.json`.
- Against Ceres 2.2.0 (SuiteSparse, 12 threads, timed from building its problem) on
  the same problems: warm 3.4 to 13.8 times faster, at equal cost 2.8 to 14.0 (BAL
  2.8 to 10.0; the walks of 500, 2,000 and 10,000 images 12.6, 13.5 and 14.0); cold
  1.2 to 12.7 times. Against Ceres master on the same GPU (cuDSS): warm 3.0 to 11.0,
  at equal cost 2.5 to 10.9, cold 1.4 to 9.9.
- Against COLMAP's Caspar (reprojection-only problems: BAL reduced to SIMPLE_RADIAL,
  walks without priors; Caspar timed from creating its adjuster to its termination,
  its history from its own iteration clock and on its own score scale, D106): end to
  end 1.3 to 5.5 times faster cold and 1.5 to 14.5 warm, with a lower final cost on
  every problem; at Caspar's final cost 3.1 to 7.2 times cold and 7.8 to 25 warm.
- Against bae (BAL, its 20 steps, timed from its first step): end to end 6.2 to 18.8
  times faster cold and 7.1 to 52 warm; at the worse of the two final costs 2.7 to
  15 cold and 2.9 to 73 warm. On venice-52 bae ends lower (245,653 against 271,831).
- Exception, venice-52 (52 images): its end point depends on the path (D60, D99).
  With the defaults CUDA's sparse_schur ends at 271,831 in 50 iterations, Ceres at
  261,813 (recorded), bae at 245,653, Metal's sparse_schur at 236,658. On CUDA 17 of
  the 50 steps are invalid: one camera's block of the reduced system, formed in
  single precision, loses definiteness (document 14, finding 5; D103 recovers the
  steps where only the preconditioner's diagonal is lost). CUDA's conjugate
  gradients end at 252,162 at the defaults.
- Large class: the 10,000-image walk (9.6 million observations) in 2.9 s warm and
  3.1 s cold, against 39.4 s for Ceres on the CPU and 30.5 s for Ceres master on the
  GPU, the same cost; with tracks of 16 (19.2 million observations) strategy B does
  not fit the 8 GB card (4,591 MiB needed, 4,935 free) and `Auto` takes the iterative
  solver (D102): 12 iterations in 308 s, at most 2.9 GB of GPU memory, where the
  review saw `Auto` stop with an allocation error.
- Metal (M5 Pro, against Ceres 2.2.0 with Accelerate): sparse_schur warm 3.0 to 12.6
  times faster, at equal cost 2.2 to 29 (`bench/baseline/apple-m5pro-metal-sparse.json`).
- How the competitors were built and run: `bench/competitors/README.md`.
- Not done: the Windows build and tests on the laptop's Windows; double-precision
  kernels and full-system conjugate gradients (both deferred, D100).

Status: exit met on Linux: faster than every competitor at equal accuracy on every
problem of the small and medium classes, warm and cold. venice-52 is excepted as
above in where it ends (bae and Metal end lower), not in speed. The Windows
confirmation is outstanding.

Update, 2026-12-24 (D175, D176): the figures above are those of the milestone. The CUDA
backend has since become about 1.9 times faster with either solver, measured before and
after on an RTX 4090 (warm, geometric mean over the twelve problems of `--large`; the
10,000-image walk 2.42 to 1.10 s with sparse_schur). The device is no longer only the 240
lines above: the points, strategy B's lists and the conjugate gradients on the formed
matrix are on it too. The 10,000-image walk now needs 5.0 GB of GPU memory instead of 4.0.
Not measured again: the laptop, and the comparisons with Ceres, Caspar and bae.

Reviewed in document 14, whose findings changed the figures above: the first
version of them timed the iterations only (`time_seconds` then started after the
backend's set-up) and did not record the Caspar and bae runs. Fixed since (D101 to
D104): times of the whole call, the runs recorded, the out-of-bounds read in the
shared layer, strategy B's set-up (counted, then filled in parallel: tracks of 100
take 2.3 s on CUDA where the review measured 11.7 s), `Auto` against the device's
memory, cuDSS failures falling back, and CI compiling the shared layer and the CUDA
backend.

The fixes were reviewed in document 15: they hold, Metal's results are unchanged bit
for bit but for venice-52 with the iterative solver (D103), and the recorded figures
above follow from the recorded files. Found and fixed since (D105 to D107): the CI
job for CUDA installed CUDA 13.0, which cannot compile C++23 (D52); the equal-cost
figures against Caspar compared its single-precision score with a cost in double
(now on its own scale: the earlier exception for venice-52 is gone); fallback steps
were not counted. Kept: on CUDA `Auto` is the slower choice on four of the five small
dense synthetic problems, by 20 to 45 ms (D105).

## Milestone 6: release to PyPI

Details in document 08.

- Wheels for Linux x86_64 (CPU and CUDA), macOS arm64 and Windows x86_64 (CPU and
  CUDA), published to PyPI by a release workflow started by hand (D108, D111).
- Benchmark results stored per commit; gates on accuracy and time per iteration.
- Generated documentation site: user guide, Python API reference, residual and camera
  model reference, benchmark tables.
- A one-command GPU test and benchmark run, done by hand before each release. No
  scheduled or paid CI jobs.

Exit: `pip install` works on the three platforms, the documentation site is live, and
CI blocks regressions.

Built (2026-11-15, D114 to D119):

- Packaging: `pyproject.toml` (scikit-build-core), version 0.1.0, three packages
  (`just-ba`, `just-ba-cu12`, `just-ba-cu13`) providing `just_ba`, type stubs, and
  NVIDIA's libraries loaded from NVIDIA's pip packages. Checked on the Mac: the
  macOS wheel (0.4 MB) installs in a fresh environment, passes the Python tests and
  has Metal.
- `release.yml` (by hand): every wheel and the sdist, tested, published with
  `publish=true`; CUDA 12.9.1 and 13.4.3 with cuDSS 1.0.0.35 from NVIDIA's archives.
- CI's benchmark gate on the hosted Linux runner (loose tolerances), runs stored
  per commit with `run.py --store`; the Metal step removed.
- `bench/gpu_check.py`, the GPU check by hand. First run on the Mac: everything but
  the iterative_schur timing passes, which a busy machine explains (D118).
- The documentation site in `docs-site/` and `docs.yml` (by hand): clean with
  warnings as errors, 10 docstring examples pass.

Run on GitHub (2026-11-15): CI passes with the benchmark gate (baseline from the
runner, times compared on its CPU model only, D117); the release workflow builds and
tests all seven wheels and the sdist (0.4 to 2.0 MB, D114); the docs workflow builds
the site and its examples pass.

The CUDA wheels on the laptop's Linux (2026-11-15, RTX 2070 Max-Q, driver 620.70,
Python 3.14, wheels from the release run): `bench/gpu_check.py --wheel` passes for
`just-ba-cu12` and `just-ba-cu13` (fresh environment, 12 Python tests with the CUDA
one, CUDA available). A `refine` on CUDA with `just-ba-cu13` converged with
sparse_schur, and the process mapped cuDSS, cuBLAS, cuBLASLt and NVRTC from NVIDIA's
pip packages only, not from the laptop's own CUDA 13 in /opt/cuda (D115). The laptop
has no CUDA 12, so `just-ba-cu12` can only have loaded them from the packages.

Published (2026-11-16, release run 43794812518 at ed4028e, one package at a time,
D129): `just-ba`, `just-ba-cu12` and `just-ba-cu13` 0.1.0 are on PyPI, with every
wheel and `just-ba`'s sdist. Installed from PyPI in fresh environments: `just-ba` on
the Mac (Python 3.12; the Python tests pass, Metal available) and on the laptop's
Linux (the tests pass); `just-ba-cu12` (CUDA 12.9) and `just-ba-cu13` (CUDA 13.4) on
the laptop's Linux (the tests pass, CUDA available).

The documentation site is live (2026-11-16) at https://just-ba.pages.dev, with the
site's own theme in light and dark and a References page (D130), and no references to
the project's notes (D131).

Closed on 2026-11-16, with one check deferred by the owner: the CUDA packages on the
laptop's Windows (`pip install just-ba-cu13` and `-cu12`, CUDA available). If a
Windows CUDA wheel turns out broken, its file is deleted on PyPI and the fix ships as
0.1.1, which also carries the LICENSE file and the cleaned docstrings.

## Milestone 7: incremental pipeline and COLMAP parity

- Minimal incremental reconstruction (document 04, part C), in the demo app
  (`demo/`, `JBA_BUILD_DEMO`, off by default). Relative pose, PnP and match
  verification come from poselib-gpu, which only the demo links; the library, the
  wheels and the CLI do not (D134).
- Level 3 comparison with COLMAP 4.2.1, run by hand with the demo's native binary.
- A live demo on the documentation site: the same mapper as a WebAssembly module on
  WebGPU, reconstructing a small scene from its matches in the visitor's browser.

Exit: within the agreed margins of COLMAP on the chosen scenes (D147), and the live
demo published.

Started 2026-11-16: the demo app builds natively and as WebAssembly (D135 to D137).
Its mapper reconstructs the three generated scenes within their thresholds at seeds 0
to 8, on the CPU and with Metal for both libraries, and in the browser on WebGPU and
the CPU; the documentation site shows it when built with `JBA_DEMO_WEB`. It reads
COLMAP's database and model (D138), checked by a round trip without COLMAP, and was
compared with COLMAP 4.2.1 on two of COLMAP's own scenes (below, D139), then brought
to within 1.1 and 2.3 percent of COLMAP's point counts by how it handles tracks and
its loss (D140, D141), then compared on six ETH3D scenes with ground truth (D142):
equally accurate, given COLMAP's calibration (D143), and since D144 from the
database's own intrinsics too: the mapper refines them and searches for guessed focal
lengths. The margins are agreed (D147, 2026-11-17) and all eight scenes meet them,
with intrinsics fixed and refined. Left: publishing the demo, which the docs
workflow now builds from poselib-gpu's sources and deploys on every push to main (D148).

### First comparison with COLMAP (2026-11-16)

On the owner's laptop (i7-9750H, RTX 2070 Max-Q, CachyOS), COLMAP 4.2.1 from
conda-forge's CPU build in a temporary environment, removed afterwards. COLMAP:
`demo/tools/colmap_compare.sh` (one SIMPLE_RADIAL camera per scene, SIFT on 4 threads
at most 3,200 px, exhaustive matching, its mapper). Ours: the same verified matches
from COLMAP's database and COLMAP's refined intrinsics, COLMAP's mapper thresholds,
poses on CUDA. Poses after aligning the two reconstructions (D136's measures; centre
error over the extent of COLMAP's camera centres). Figures from the run with the
adjustment on the CPU; on CUDA they agree to the third digit.

| | South Building | Gerrard Hall |
|---|---|---|
| Images | 128 | 100 (5616 x 3744) |
| Verified pairs (15 matches or more), matches | 2,600, 1.88 million | 1,331, 1.19 million |
| Registered, ours / COLMAP | 128 / 128 | 100 / 100 |
| Rotation error, median / max | 0.0094° / 0.037° | 0.046° / 0.133° |
| Camera centre error, median / max | 0.0048 % / 0.016 % | 0.018 % / 0.050 % |
| Points, ours / COLMAP | 153,040 / 100,374 (+52 %) | 87,882 / 67,126 (+31 %) |
| Observations, ours / COLMAP | 664,905 / 623,421 (+7 %) | 370,866 / 396,194 (-6 %) |
| Mean track length, ours / COLMAP | 4.34 / 6.21 | 4.22 / 5.90 |
| Mean reprojection error, ours / COLMAP | 0.509 / 0.606 px | 0.924 / 1.131 px |
| COLMAP: features and matching / mapper (CPU) | 1,140 s / 205 s | 627 s / 194 s |
| Ours, adjustment on the CPU / on CUDA | 246 s / 58 s | 97 s / 26 s |

Both register every image and agree on the poses to a few hundredths of a degree and
a few hundredths of a percent of the scene. The points do not agree within a few
percent: about the same observations go into a third to a half more points, with
tracks about 30 % shorter. Most likely because our mapper neither completes nor
merges tracks (on this roadmap's "Later" list) and COLMAP's triangulator does both;
not yet checked. The lower reprojection error follows from the shorter tracks. The
times are not a speed comparison: COLMAP ran on the CPU, and our mapper adjusts every
registered image and point after each step.

### Tracks as COLMAP handles them (2026-11-16, D140)

A diagnostic of which keypoints each side groups into which point (`jba_demo run`
prints it) showed the gap was not missing track merging: our points were almost never
split versions of COLMAP's (0.1 to 0.2 %). It had three causes, fixed in the mapper:

- Tracks seen in only two images: COLMAP does not triangulate them by default; ours
  were 60,000 of South Building's 153,000 points. Now ignored with COLMAP's thresholds.
- Match groups with two keypoints in one image (4,470 and 3,656, holding 67,600 and
  48,000 keypoints) were dropped whole. Now kept: triangulation takes at most one
  keypoint per image, and leftovers spanning three images or more become a point of
  their own after an adjustment.
- Keypoints joined a point only within the 4 px threshold before the adjustment;
  COLMAP accepts within 2° and filters at 4 px after. Now the same with COLMAP's
  thresholds.

Pair-gate and re-verification changes were tried and made no difference. Measured on
capture files from a second COLMAP run (COLMAP does not repeat exactly: 100,410
points against 100,374), adjustment on Metal:

| | South Building, ours / COLMAP | Gerrard Hall, ours / COLMAP |
|---|---|---|
| Registered | 128 / 128 | 100 / 100 |
| Rotation error, median / max | 0.0093° / 0.030° | 0.029° / 0.150° |
| Camera centre error, median / max | 0.0049 % / 0.011 % | 0.0095 % / 0.043 % |
| Points | 97,975 / 100,410 (-2.4 %) | 61,247 / 67,099 (-8.7 %) |
| Observations | 609,603 / 623,589 (-2.2 %) | 374,940 / 396,206 (-5.4 %) |
| Mean track length | 6.22 / 6.21 (+0.2 %) | 6.12 / 5.90 (+3.7 %) |
| Mean reprojection error | 0.585 / 0.607 px | 1.069 / 1.133 px |
| Our run on the Mac (Metal) | 7.5 s | 4.5 s |

On Gerrard Hall 3.5 % of our points still hold observations that COLMAP divides
between points, and 4,782 of COLMAP's points have no observation in ours; splitting
from two images instead of three gained 757 points and split more of COLMAP's, so it
was not kept. The generated scenes pass as before (seeds 0 to 8, the noise sweep).

### Gerrard Hall investigated (2026-11-16, D141)

Investigated by Fable 5.2 and checked here (its numbers reproduce). Two causes left:

- D140's 2° rule let a keypoint the 4 px filter had dropped rejoin its point at every
  round, to be dropped again after the adjustment. It never became a leftover, so the
  second point it belonged to was never made. A dropped keypoint now rejoins only
  within the filter's 4 px, as COLMAP's track completion does; others keep 2°.
- The adjustments' Cauchy loss at 2 px fitted each point to the majority of its
  keypoints and left valid ones, further from the image centre, to the filter: refitted
  by plain least squares under our poses, 96 % of COLMAP's points that we only partly
  had fit within 4 px. The loss scale is now the filter's threshold (4 px).

| | South Building, ours / COLMAP | Gerrard Hall, ours / COLMAP |
|---|---|---|
| Registered | 128 / 128 | 100 / 100 |
| Rotation error, median / max | 0.0053° / 0.026° | 0.022° / 0.108° |
| Camera centre error, median / max | 0.0022 % / 0.0087 % | 0.0098 % / 0.033 % |
| Points | 99,276 / 100,410 (-1.1 %) | 65,569 / 67,099 (-2.3 %) |
| Observations | 614,302 / 623,589 (-1.5 %) | 389,700 / 396,206 (-1.6 %) |
| Mean track length | 6.19 / 6.21 (-0.3 %) | 5.94 / 5.90 (+0.7 %) |
| Mean reprojection error | 0.601 / 0.607 px | 1.133 / 1.133 px |
| COLMAP points split over several of ours | 1,689 (1.7 %) | 2,842 (4.4 %) |

Keeping the 2 px loss with a last adjustment without one reaches -0.7 % of Gerrard
Hall's points, but by splitting more of COLMAP's points (3,502) with worse poses and
track length, so it was not kept. Still not reproduced: about 2,700 of COLMAP's points,
mostly two-view, 1,437 of them in tracks that span two images in ours, which suggests a
correspondence COLMAP keeps and we drop. Why COLMAP keeps whole the points we split
could not be determined without running COLMAP's own mapper step by step.

### Eight scenes, six with ground truth (2026-11-17, D142)

Six scenes of the ETH3D high-resolution multi-view benchmark (training set,
undistorted DSLR images of about 6200 x 4130, ground-truth poses from its laser-scan
registration) were added: courtyard, delivery_area, kicker, meadow, office, pipes. COLMAP
4.2.1 as before (CPU build, temporary environment, removed), one camera per scene except
courtyard (four calibrations: a camera per image). Two failures they showed were fixed:
meadow registered 10 of 15 images (our pair gate wanted 30 inliers where COLMAP's
verification keeps 15) and office 7 of 26 (our first model got stuck where COLMAP's
did, and COLMAP then grew a second model of all 26; the mapper now does the same).
COLMAP was run on office a second time (2026-11-17) to get its 26-image model, which
`colmap_compare.sh` had passed over for the 7-image first one. Our side on Metal, all
eight scenes with the same build:

| Scene | Images | Registered, ours / COLMAP | Rotation median / max | Centre median / max | Points | Observations | Track length | Reprojection, ours / COLMAP | COLMAP points split | Our run |
|---|---|---|---|---|---|---|---|---|---|---|
| south-building | 128 | 128 / 128 | 0.0057° / 0.026° | 0.0023 % / 0.009 % | 100,366 (-0.0 %) | 614,721 (-1.4 %) | 6.12 (-1.4 %) | 0.599 / 0.607 px | 2,073 (2.1 %) | 7.5 s |
| gerrard-hall | 100 | 100 / 100 | 0.0197° / 0.097° | 0.0087 % / 0.029 % | 65,714 (-2.1 %) | 389,979 (-1.6 %) | 5.93 (+0.5 %) | 1.133 / 1.133 px | 2,869 (4.3 %) | 4.1 s |
| pipes | 14 | 14 / 14 | 0.0208° / 0.067° | 0.0344 % / 0.073 % | 3,240 (-2.1 %) | 12,182 (-1.3 %) | 3.76 (+0.9 %) | 0.603 / 0.602 px | 11 (0.3 %) | 0.2 s |
| meadow | 15 | 14 / 14 | 0.0382° / 0.413° | 0.0405 % / 0.116 % | 736 (-0.4 %) | 2,561 (+2.4 %) | 3.48 (+2.9 %) | 0.883 / 0.789 px | 0 (0.0 %) | 0.1 s |
| office | 26 | 26 / 26 | 0.0231° / 0.074° | 0.0613 % / 0.256 % | 7,580 (-0.6 %) | 27,793 (-0.4 %) | 3.67 (+0.2 %) | 0.723 / 0.720 px | 16 (0.2 %) | 0.4 s |
| kicker | 31 | 30 / 30 | 0.0083° / 0.061° | 0.0122 % / 0.045 % | 12,618 (-2.0 %) | 55,710 (-1.9 %) | 4.42 (+0.1 %) | 0.867 / 0.856 px | 285 (2.2 %) | 0.5 s |
| courtyard | 38 | 38 / 38 | 0.0082° / 0.084° | 0.0099 % / 0.095 % | 24,922 (-3.1 %) | 121,711 (-1.9 %) | 4.88 (+1.3 %) | 0.697 / 0.695 px | 230 (0.9 %) | 0.9 s |
| delivery_area | 44 | 44 / 44 | 0.0121° / 0.039° | 0.0067 % / 0.059 % | 30,738 (-0.5 %) | 128,719 (-1.0 %) | 4.19 (-0.5 %) | 0.647 / 0.650 px | 261 (0.8 %) | 1.0 s |

| Scene | Truth images | Ours: registered, rotation median / max, centre median | COLMAP: registered, rotation median / max, centre median |
|---|---|---|---|
| pipes | 14 | 14, 0.164° / 0.283°, 5.0 mm (0.161 %) | 14, 0.127° / 0.271°, 4.9 mm (0.156 %) |
| meadow | 15 | 14, 0.128° / 1.106°, 31.7 mm (0.136 %) | 14, 0.105° / 0.702°, 32.1 mm (0.138 %) |
| office | 26 | 26, 0.135° / 0.662°, 10.0 mm (0.469 %) | 26, 0.133° / 0.711°, 10.6 mm (0.496 %) |
| kicker | 31 | 30, 0.066° / 0.163°, 18.2 mm (0.223 %) | 30, 0.064° / 0.184°, 17.9 mm (0.220 %) |
| courtyard | 38 | 38, 0.076° / 0.182°, 33.7 mm (0.225 %) | 38, 0.072° / 0.182°, 33.6 mm (0.224 %) |
| delivery_area | 44 | 44, 0.092° / 0.198°, 28.6 mm (0.238 %) | 44, 0.091° / 0.202°, 28.4 mm (0.235 %) |

Points, observations and track length are ours, with our difference from COLMAP's.
Against the ground truth (metres) the two systems are equally accurate on all six
ETH3D scenes: median rotation 0.066 to 0.164° against 0.064 to 0.133°, median centre
5 to 34 mm against 5 to 34 mm.

These hold with COLMAP's calibration. Our mapper keeps intrinsics fixed and uses the
reference's, refined by COLMAP's own reconstruction (D138). Given the database's
initial intrinsics instead (`--intrinsics capture`), it fails on every ETH3D scene (6
to 37 of 14 to 44 images, median rotation 10 to 75°): their images carry no focal
length, so the initial guess is COLMAP's default, 2.2 times the true one, which COLMAP
corrects as it reconstructs. On South Building and Gerrard Hall, whose initial focal
lengths come from the images' metadata and are 3 and 5 % off, it registers every
image but the median rotation error against COLMAP grows to 0.33 and 1.0°. Parity
without COLMAP's calibration needs the mapper to refine focal length and distortion,
as COLMAP's does (D143).

### From the database's intrinsics (2026-11-17, D144)

The mapper now refines focal length and distortion in every adjustment, as COLMAP's,
and a focal length the database marks as a guess is first searched for with
poselib-gpu (D144). The same eight capture files, given the database's intrinsics
(`--intrinsics capture`), our side on Metal:

| Scene | Images | Registered, ours / COLMAP | Rotation median / max | Centre median / max | Points | Observations | Track length | Reprojection, ours / COLMAP | Focal, ours / COLMAP | COLMAP points split | Our run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| south-building | 128 | 128 / 128 | 0.0089° / 0.031° | 0.0041 % / 0.014 % | 100,228 (-0.2 %) | 613,938 (-1.5 %) | 6.13 (-1.4 %) | 0.599 / 0.607 px | 2,559 px (+0.0 %), from 2,485 | 2,087 (2.1 %) | 9.3 s |
| gerrard-hall | 100 | 100 / 100 | 0.0306° / 0.113° | 0.0099 % / 0.034 % | 65,866 (-1.8 %) | 388,039 (-2.1 %) | 5.89 (-0.2 %) | 1.126 / 1.133 px | 3,832 px (+0.0 %), from 3,637 | 3,040 (4.5 %) | 5.4 s |
| pipes | 14 | 14 / 14 | 0.0254° / 0.067° | 0.0339 % / 0.069 % | 3,240 (-2.1 %) | 12,180 (-1.3 %) | 3.76 (+0.8 %) | 0.601 / 0.602 px | 3,424 px (-0.0 %), from 7,464 | 11 (0.3 %) | 0.5 s |
| meadow | 15 | 14 / 14 | 0.0362° / 0.194° | 0.0310 % / 0.083 % | 733 (-0.8 %) | 2,548 (+1.9 %) | 3.48 (+2.8 %) | 0.859 / 0.789 px | 3,407 px (+0.0 %), from 7,441 | 1 (0.1 %) | 0.3 s |
| office | 26 | 26 / 26 | 0.0229° / 0.071° | 0.0614 % / 0.253 % | 7,572 (-0.7 %) | 27,763 (-0.5 %) | 3.67 (+0.2 %) | 0.720 / 0.720 px | 3,431 px (-0.0 %), from 7,465 | 15 (0.2 %) | 0.8 s |
| kicker | 31 | 30 / 30 | 0.0100° / 0.073° | 0.0117 % / 0.060 % | 12,623 (-1.9 %) | 55,709 (-1.9 %) | 4.41 (+0.1 %) | 0.867 / 0.856 px | 3,409 px (-0.0 %), from 7,453 | 286 (2.2 %) | 1.0 s |
| courtyard | 38 | 38 / 38 | 0.0107° / 0.089° | 0.0171 % / 0.103 % | 24,930 (-3.1 %) | 121,704 (-1.9 %) | 4.88 (+1.3 %) | 0.696 / 0.695 px | 3,410 px (-0.0 %), from 7,446 | 226 (0.9 %) | 1.6 s |
| delivery_area | 44 | 44 / 44 | 0.0125° / 0.037° | 0.0074 % / 0.054 % | 30,757 (-0.5 %) | 128,754 (-1.0 %) | 4.19 (-0.5 %) | 0.646 / 0.650 px | 3,405 px (+0.0 %), from 7,450 | 258 (0.8 %) | 1.7 s |

| Scene | Truth images | Ours: registered, rotation median / max, centre median | COLMAP: registered, rotation median / max, centre median |
|---|---|---|---|
| pipes | 14 | 14, 0.166° / 0.297°, 5.0 mm (0.159 %) | 14, 0.127° / 0.271°, 4.9 mm (0.156 %) |
| meadow | 15 | 14, 0.124° / 0.890°, 30.2 mm (0.130 %) | 14, 0.105° / 0.702°, 32.1 mm (0.138 %) |
| office | 26 | 26, 0.140° / 0.660°, 10.2 mm (0.476 %) | 26, 0.133° / 0.711°, 10.6 mm (0.496 %) |
| kicker | 31 | 30, 0.068° / 0.154°, 18.1 mm (0.222 %) | 30, 0.064° / 0.184°, 17.9 mm (0.220 %) |
| courtyard | 38 | 38, 0.078° / 0.180°, 34.8 mm (0.232 %) | 38, 0.072° / 0.182°, 33.6 mm (0.224 %) |
| delivery_area | 44 | 44, 0.090° / 0.196°, 28.4 mm (0.236 %) | 44, 0.091° / 0.202°, 28.4 mm (0.235 %) |

The focal column is our refined focal length (median over blocks), its difference
from COLMAP's, and where it started: the images' metadata on South Building and
Gerrard Hall, COLMAP's guess on the six ETH3D scenes, which the search took to within a
few percent before the adjustments. Every scene registers the images COLMAP's does,
with points within 3.1 % and focal lengths within 0.1 % of COLMAP's; against the truth,
median rotation 0.068 to 0.166° against COLMAP's 0.064 to 0.133°, median centre 5 to
35 mm against 5 to 34 mm. Started from COLMAP's calibration instead (the default), the
figures are the same to within a few thousandths of a degree, and the table of D142
above stands for fixed intrinsics (`--refine none`).

The price was time: with intrinsics free the adjustments took 2.3 times as long, on
Metal (South Building 7.6 to 17.5 s, Gerrard Hall 4.2 to 9.5 s) as on the CPU (52 to
118 s for South Building). Looked into on South Building's last problem (128 images,
100,371 points, 614,669 observations), solved again by `just-ba solve` with the
intrinsics fixed and free; the iterations and conjugate-gradient steps are the same,
each one costs more:

| Backend, linear solver | Fixed | Free | Per step |
|---|---|---|---|
| Metal, `sparse_schur` (the default) | 0.119 s | 0.324 s | 2.7 times |
| Metal, `iterative_schur` | 0.59 ms | 3.53 ms | 6.0 times |
| CPU, `iterative_schur`, 18 threads | 2.14 ms | 3.77 ms | 1.8 times |
| CPU, `iterative_schur`, 1 thread | 11.8 ms | 14.1 ms | 1.2 times |

Ten iterations for `sparse_schur`; per conjugate-gradient step for the others. Freeing
only the focal length costs the same as freeing all four parameters: the block is
`num_params` wide whatever the mask, its fixed columns computed and masked. Two causes,
both from one block shared by every observation:

- **The explicit reduced system's tile entries.** `sparse_schur` builds each tile from
  every pair of observations of each point. A shared intrinsics block takes part in
  every observation, so the pose-intrinsics tiles get one entry per pair (5.57 million)
  and the intrinsics-intrinsics tile as many again, all in one tile, against 3.09
  million pose-pose entries: 4.6 times the entries, and on the shapes (4 x 6, 4 x 4)
  that take the run-time path instead of the registers of the 6 x 6 one. Since all the
  observations of a point share the block, the sums factor: the elimination term of
  pose a with the intrinsics is G_a times the sum of the point's E_b, and that of the
  intrinsics with themselves the sum of its G times the sum of its E. Summed per point
  and block first, the entries would be one per observation and one per point, about
  1.4 times the fixed case's in all.
- **The gather of J^T t per block.** Both iterative solvers gather each camera-side
  block's products over its observations in one unit of work: a thread on the CPU
  (`jft_times_t`, `column_norms_and_gradient`), a threadgroup on the GPU
  (`block_gather`). A pose block has about 4,800 observations; the intrinsics block
  has all 614,669, so one thread or group works through them while the rest wait. On
  one CPU thread the cost is 1.2 times, the arithmetic; with 18 it is 1.8 times, the
  extra 1.6 ms barely shorter than the 2.4 ms on one. Splitting a large block into
  chunks of fixed size whose sums are added in a fixed order would keep the results
  deterministic and independent of the thread count.

Both are fixed (D145): the gathers run in units of at most 16,384 observations, a
split block's sums added in order, and `sparse_schur` takes the intrinsics terms once
per point and block, with compile-time 6 x 4 and 4 x 4 tile shapes. The same problem,
before and after:

| Backend, linear solver | Fixed | Free, before | Free, after |
|---|---|---|---|
| Metal, `sparse_schur` (10 iterations) | 0.118 s | 0.321 s (2.7 times) | 0.165 s (1.4 times) |
| Metal, `iterative_schur` (per step) | 0.59 ms | 3.53 ms (6.0 times) | 0.99 ms (1.7 times) |
| CPU, 18 threads (per step) | 2.04 ms | 3.77 ms (1.8 times) | 2.54 ms (1.25 times) |

The demo from the database's intrinsics, fixed against free:

| Scene | Fixed | Free, before | Free, after |
|---|---|---|---|
| South Building, Metal | 7.8 s | 17.4 s | 9.4 s (1.21 times) |
| South Building, CPU | 52.5 s | 118 s | 75.0 s (1.43 times) |
| Gerrard Hall, Metal | 4.2 s | 9.3 s | 5.5 s (1.29 times) |
| Gerrard Hall, CPU | 17.6 s | 40.1 s | 26.1 s (1.48 times) |

The reconstructions are the same: every column of the table above but the run times
agrees with the run before the change. What is left is the arithmetic of the free
columns, and of the fixed ones, which are computed and masked.

This sits late on purpose. It is a validation tool, and the solver it validates must
exist first. It can be pulled earlier if parity evidence is needed sooner.

## Later

- GPS position prior (deferred; the only planned global information).
- Ground control points (stretch).
- Joining unconnected groups of frames through image matches.
- Desktop app for Windows and Mac (document 09). Depends on milestones 4 to 7. For
  bare photo sets it also needs a bundled feature matching component and a more
  robust incremental pipeline than parity testing alone requires.
- Photometric depth-based pose refinement as an optional module (document 02,
  section 4b). Low priority. Built only if the keypoint depth term proves
  insufficient on real captures, and only as an add-on to the core.
- Headline benchmark numbers on a datacenter GPU, since laptop timings are noisy
  under thermal throttling. Run by hand on the development VM (NVIDIA L4).
- Several Manhattan headings sharing one vertical, for buildings with angled wings.
- Plane and 3D line constraints.
- Stronger preconditioners.
- Track merging by geometry (points close in space with no match between them). The
  demo's mapper splits and completes tracks (D140); nothing merges them.
- WebAssembly and WebGPU backend.

## Decisions needed from the owner

| # | Decision | Recommendation | Document |
|---|---|---|---|
| 1 | Language | Decided: C++ | 06 |
| 2 | Pose prior forms | Decided: relative and global priors both supported, supplied and pre-cleaned by the caller; robust loss in the library | 02 |
| 3 | Depth formulation | Decided: per-point depth residual with per-image scale and offset first; photometric refinement optional and later | 02 |
| 4 | Order of GPU backends | Decided: CPU, then Metal, then CUDA | 03 |
| 5 | Is the incremental pipeline needed before the GPU backends | No | this document |
| 6 | Can the existing system export real sessions for a private test set | Decided: yes, through the owner's matching tool; the files stay outside the repository (D78) | 05 |
| 7 | Open source licence | Decided: Apache-2.0 | 08 |
| 8 | GPU test hardware | Decided: the owner's Mac for Metal; laptop (Linux and Windows) for CUDA development; a Google Cloud L4 VM for development sessions. All GPU testing is by hand; CI stays free, with no nightly jobs | 08 |

## Main risks

| Risk | Effect | Response |
|---|---|---|
| Single precision is not accurate enough on large or badly scaled scenes | GPU results miss tolerance | Local parameterization, compensated sums, host-side double decisions; double on CUDA as fallback |
| Conjugate gradients converge slowly with very noisy priors | Slow or stalled solves | Direct solve option; better preconditioner |
| Three kernel targets drift apart | Backend-specific bugs | One symbolic source; cross-backend equality tests (`ctest -L gpu`), run by hand (D110) |
| "Fastest" is not reached against Caspar | Core promise missed, and found late because CUDA now comes after Metal | Profile against it at the start of milestone 5; adopt full-system conjugate gradients if it wins |
| Scope growth through new residual types | Core path slows down | The regression rule in document 05: no new residual without proof the existing benchmarks held |
