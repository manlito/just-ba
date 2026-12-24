// The points' side of a solve in double on the device (D175): reprojection cost and
// residuals, and the points' retraction, scale and norms (gpu::PointSide).
//
// Sums are deterministic: units of kUnit items, each one group whose threads add items
// i, i + kGroup, ... in order and then a fixed tree; the host adds the units in order.

#include <cuda_runtime.h>

#include <algorithm>

#include "jba/camera_model.h"
#include "prelude.cuh"
#include "jba/gpu/layout.h"
#include "support.h"

namespace jba::cuda {
namespace {

using jba_gpu::Args;

constexpr unsigned kUnit = 8192;
constexpr unsigned kGroup = 256;

struct Add {
  static __device__ double of(double a, double b) { return a + b; }
};
// std::max(a, b): a value that is not a number is passed over.
struct Max {
  static __device__ double of(double a, double b) { return a < b ? b : a; }
};

// One group per unit: combines f(item) over the unit's items.
template <typename Combine, typename F>
__device__ inline void unit_reduce(unsigned n, double* out, F f) {
  __shared__ double buf[kGroup];
  const unsigned i = threadIdx.x, u = blockIdx.x;
  const unsigned begin = u * kUnit, end = n - begin < kUnit ? n : begin + kUnit;
  double acc = 0;
  for (unsigned k = begin + i; k < end; k += kGroup) acc = Combine::of(acc, f(k));
  buf[i] = acc;
  __syncthreads();
  for (unsigned w = kGroup / 2; w > 0; w /= 2) {
    if (i < w) buf[i] = Combine::of(buf[i], buf[i + w]);
    __syncthreads();
  }
  if (i == 0) out[u] = buf[0];
}

template <int Model>
__device__ inline void residual(const double* pose, const double* X, const double* K, const double* o, double* r) {
  namespace g = jba::cuda_generated;
  double* none = nullptr;
  if constexpr (Model == static_cast<int>(CameraModel::SimplePinhole))
    g::reprojection_simple_pinhole<double>(pose, pose + 4, X, K, o, r, none, none, none);
  else if constexpr (Model == static_cast<int>(CameraModel::Pinhole))
    g::reprojection_pinhole<double>(pose, pose + 4, X, K, o, r, none, none, none);
  else if constexpr (Model == static_cast<int>(CameraModel::SimpleRadial))
    g::reprojection_simple_radial<double>(pose, pose + 4, X, K, o, r, none, none, none);
  else if constexpr (Model == static_cast<int>(CameraModel::Radial))
    g::reprojection_radial<double>(pose, pose + 4, X, K, o, r, none, none, none);
  else if constexpr (Model == static_cast<int>(CameraModel::OpenCV))
    g::reprojection_opencv<double>(pose, pose + 4, X, K, o, r, none, none, none);
  else
    g::reprojection_opencv_fisheye<double>(pose, pose + 4, X, K, o, r, none, none, none);
}

// rho(s) of the robust loss (jba/loss.h).
__device__ inline double loss_value(int type, double a, double s) {
  const double a2 = a * a;
  if (type == jba_gpu::kHuber) return s > a2 ? 2 * a * sqrt(s) - a2 : s;
  if (type == jba_gpu::kCauchy) return a2 * log1p(s / a2);
  if (type == jba_gpu::kGemanMcClure) return a2 * s / (a2 + s);
  return s;
}

struct View {
  const double *xy, *w, *poses, *intr;
  double* e_scale;
  double loss_scale;
  double centre[3];
};

template <int Model>
__global__ void cost_units(const Args a, const View v, const double* points, float* res, double* out) {
  unit_reduce<Add>(a.nobs, out, [&](unsigned k) {
    const int i = a.o_img[k];
    double r[2];
    residual<Model>(v.poses + 7 * i, points + 3 * a.o_pt[k], v.intr + a.np * a.image_block[i], v.xy + 2 * k, r);
    const double w = v.w[k];
    res[2 * k] = static_cast<float>(r[0] * w);
    res[2 * k + 1] = static_cast<float>(r[1] * w);
    return loss_value(a.loss_type, v.loss_scale, (r[0] * r[0] + r[1] * r[1]) * w * w);
  });
}
using CostKernel = void (*)(const Args, const View, const double*, float*, double*);
// In the order of jba::CameraModel.
constexpr CostKernel kCostKernels[] = {cost_units<0>, cost_units<1>, cost_units<2>,
                                       cost_units<3>, cost_units<4>, cost_units<5>};
static_assert(static_cast<int>(CameraModel::SimplePinhole) == 0 && static_cast<int>(CameraModel::Pinhole) == 1 &&
              static_cast<int>(CameraModel::SimpleRadial) == 2 && static_cast<int>(CameraModel::Radial) == 3 &&
              static_cast<int>(CameraModel::OpenCV) == 4 && static_cast<int>(CameraModel::OpenCVFisheye) == 5);

__global__ void step_units(const Args a, const View v, const double* cur, double* cand, double* out) {
  unit_reduce<Add>(a.npts, out, [&](unsigned j) {
    const int e = a.point_off[j];
    double sq = 0;
    for (int c = 0; c < 3; ++c) {
      const double x = cur[3 * j + c];
      const double y = e < 0 ? x : x + v.e_scale[e + c] * static_cast<double>(a.dx_e[e + c]);
      cand[3 * j + c] = y;
      sq += (y - x) * (y - x);
    }
    return sq;
  });
}

__global__ void norm_units(const Args a, const double* cur, double* out) {
  unit_reduce<Add>(a.npts, out, [&](unsigned j) {
    if (a.point_off[j] < 0) return 0.0;
    const double x = cur[3 * j], y = cur[3 * j + 1], z = cur[3 * j + 2];
    return x * x + y * y + z * z;
  });
}

__global__ void gradient_units(const Args a, const View v, double* out) {
  unit_reduce<Max>(a.ne, out,
                   [&](unsigned c) { return fabs(static_cast<double>(a.g_e[c]) / v.e_scale[c]); });
}

__global__ void scale_kernel(const Args a, const View v) {
  const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= a.ne) return;
  const double s = 1 / (1 + sqrt(static_cast<double>(a.diag_e[c])));
  v.e_scale[c] = s;
  const_cast<float*>(a.e_scale)[c] = static_cast<float>(s);
}

__global__ void load_points(const Args a, const View v, const double* cur) {
  const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= a.npts) return;
  for (int c = 0; c < 3; ++c) const_cast<float*>(a.points)[3 * j + c] = static_cast<float>(cur[3 * j + c] - v.centre[c]);
}

__global__ void load_observations(const Args a, const View v) {
  const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= a.nobs) return;
  const_cast<float*>(a.o_xy)[2 * k] = static_cast<float>(v.xy[2 * k]);
  const_cast<float*>(a.o_xy)[2 * k + 1] = static_cast<float>(v.xy[2 * k + 1]);
  const_cast<float*>(a.o_w)[k] = static_cast<float>(v.w[k]);
}

class CudaPointSide final : public gpu::PointSide {
 public:
  CudaPointSide(const gpu::PointSideData& d, cudaStream_t stream)
      : d_(d), stream_(stream), units_(units(std::max({d.args.nobs, d.args.npts, d.args.ne}))) {
    const std::size_t nobs = d.args.nobs, npts = d.args.npts;
    Layout l;
    const std::size_t xy = l.add<double>(2 * nobs), w = l.add<double>(nobs), poses = l.add<double>(7 * d.n_img),
                      intr = l.add<double>(d.intr_size), scale = l.add<double>(d.args.ne),
                      p0 = l.add<double>(3 * npts), p1 = l.add<double>(3 * npts), r0 = l.add<float>(2 * nobs),
                      r1 = l.add<float>(2 * nobs), out = l.add<double>(units_);
    memory_ = std::make_unique<DeviceMemory>(l.bytes());
    const auto at = [&](std::size_t o) { return memory_->at<double>(o); };
    poses_ = at(poses);
    intr_ = at(intr);
    points_[0] = at(p0);
    points_[1] = at(p1);
    res_[0] = memory_->at<float>(r0);
    res_[1] = memory_->at<float>(r1);
    out_ = at(out);
    v_ = View{at(xy), at(w), poses_, intr_, at(scale), d.loss_scale, {d.centre[0], d.centre[1], d.centre[2]}};
    // Pinned: the poses and intrinsics on their way up, the units on their way down.
    Layout h;
    const std::size_t hp = h.add<double>(7 * d.n_img), hi = h.add<double>(d.intr_size), hu = h.add<double>(units_);
    host_ = std::make_unique<PinnedMemory>(h.bytes());
    h_poses_ = host_->at<double>(hp);
    h_intr_ = host_->at<double>(hi);
    h_out_ = host_->at<double>(hu);
    upload(at(xy), d.xy, 2 * nobs);
    upload(at(w), d.w, nobs);
    upload(points_[0], d.points, 3 * npts);
    per_item(load_observations, nobs, d_.args, v_);
    check(cudaGetLastError(), "kernel launch");
  }

  ~CudaPointSide() override { cudaStreamSynchronize(stream_); }

  double cost(bool candidate, const std::vector<double>& poses, const std::vector<double>& intr) override {
    // The copies up of the last call are done: every call ends in sum_of's wait.
    std::copy(poses.begin(), poses.end(), h_poses_);
    std::copy(intr.begin(), intr.end(), h_intr_);
    upload(poses_, h_poses_, poses.size());
    upload(intr_, h_intr_, intr.size());
    const int at = candidate ? 1 - cur_ : cur_;
    const std::size_t n = units(d_.args.nobs);
    if (n > 0)
      kCostKernels[d_.model]<<<static_cast<unsigned>(n), kGroup, 0, stream_>>>(d_.args, v_, points_[at], res_[at], out_);
    return 0.5 * sum_of(n);
  }

  void load() override {
    per_item(load_points, d_.args.npts, d_.args, v_, points_[cur_]);
    if (d_.args.nobs > 0)
      check(cudaMemcpyAsync(const_cast<float*>(d_.args.hres), res_[cur_], 2 * sizeof(float) * d_.args.nobs,
                            cudaMemcpyDeviceToDevice, stream_),
            "residuals");
  }

  void set_scale() override { per_item(scale_kernel, d_.args.ne, d_.args, v_); }

  double gradient_max() override {
    const std::size_t n = units(d_.args.ne);
    if (n > 0) gradient_units<<<static_cast<unsigned>(n), kGroup, 0, stream_>>>(d_.args, v_, out_);
    fetch(n);
    double m = 0;
    for (std::size_t u = 0; u < n; ++u) m = std::max(m, h_out_[u]);
    return m;
  }

  double step() override {
    const std::size_t n = units(d_.args.npts);
    if (n > 0)
      step_units<<<static_cast<unsigned>(n), kGroup, 0, stream_>>>(d_.args, v_, points_[cur_], points_[1 - cur_], out_);
    return sum_of(n);
  }

  void accept() override { cur_ = 1 - cur_; }

  double norm2() override {
    const std::size_t n = units(d_.args.npts);
    if (n > 0) norm_units<<<static_cast<unsigned>(n), kGroup, 0, stream_>>>(d_.args, points_[cur_], out_);
    return sum_of(n);
  }

  void read(std::vector<double>& points) override {
    points.resize(3 * static_cast<std::size_t>(d_.args.npts));
    if (points.empty()) return;
    check(cudaMemcpyAsync(points.data(), points_[cur_], points.size() * sizeof(double), cudaMemcpyDeviceToHost, stream_),
          "points");
    check(cudaStreamSynchronize(stream_), "points");
  }

 private:
  static std::size_t units(std::size_t n) { return (n + kUnit - 1) / kUnit; }

  template <typename K, typename... A>
  void per_item(K kernel, std::size_t n, const A&... a) {
    if (n > 0) kernel<<<static_cast<unsigned>((n + kGroup - 1) / kGroup), kGroup, 0, stream_>>>(a...);
  }

  void upload(double* to, const double* from, std::size_t n) {
    if (n > 0) check(cudaMemcpyAsync(to, from, n * sizeof(double), cudaMemcpyHostToDevice, stream_), "upload");
  }

  void fetch(std::size_t n) {
    check(cudaGetLastError(), "kernel launch");
    if (n > 0) check(cudaMemcpyAsync(h_out_, out_, n * sizeof(double), cudaMemcpyDeviceToHost, stream_), "download");
    check(cudaStreamSynchronize(stream_), "point side");
  }

  double sum_of(std::size_t n) {
    fetch(n);
    double s = 0;
    for (std::size_t u = 0; u < n; ++u) s += h_out_[u];
    return s;
  }

  gpu::PointSideData d_;
  cudaStream_t stream_;
  std::size_t units_;
  std::unique_ptr<DeviceMemory> memory_;
  std::unique_ptr<PinnedMemory> host_;
  View v_{};
  double *poses_ = nullptr, *intr_ = nullptr, *out_ = nullptr;
  double *h_poses_ = nullptr, *h_intr_ = nullptr, *h_out_ = nullptr;
  double* points_[2] = {nullptr, nullptr};
  float* res_[2] = {nullptr, nullptr};
  int cur_ = 0;  // which of points_ and res_ is the current one
};

}  // namespace

std::unique_ptr<gpu::PointSide> make_point_side(const gpu::PointSideData& data, cudaStream_t stream) {
  return std::make_unique<CudaPointSide>(data, stream);
}

}  // namespace jba::cuda
