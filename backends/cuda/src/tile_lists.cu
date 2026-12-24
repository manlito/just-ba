// Strategy B's tile entries listed on the device (D175): what GpuBackend's
// tile_entries emits, in the same order within each tile, so the sums are the same bit
// for bit.
//
// An observation's role (its pose, intrinsics or depth block A) is an item, by its
// place in the role's list; it emits an entry for every role of its point's
// observations whose block is B >= A. Items count, a prefix sum places them, they emit
// in order, and a stable sort by tile brings each tile's entries together without
// changing their order. A batch of blocks at a time, so that the sort's memory stays
// small beside the entries'.

#include <cuda_runtime.h>

#include <cub/cub.cuh>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>

#include "prelude.cuh"
#include "jba/gpu/layout.h"
#include "support.h"

namespace jba::cuda {
namespace {

using jba_gpu::Args;
using jba_gpu::TileEntry;
using u32 = std::uint32_t;
using u64 = unsigned long long;

constexpr unsigned kGroup = 256;
constexpr std::size_t kBatch = std::size_t{1} << 24;  // entries sorted at once, unless one block has more

struct Lists {
  Args a;
  const int* block_at;           // camera-side offset -> block
  const u32 *pos_img, *pos_ib;   // an observation's place in img_list and ib_list
  const unsigned char* first;    // it is the first of its point's in its intrinsics block

  __device__ int block(int role, unsigned k) const {
    if (role == 0) return a.o_pose[k] >= 0 ? block_at[a.o_pose[k]] : -1;
    if (role == 1) return a.o_intr[k] >= 0 ? block_at[a.o_intr[k]] : -1;
    return a.has_depth && a.o_dw[k] != 0 && a.o_dep[k] >= 0 ? block_at[a.o_dep[k]] : -1;
  }
  __device__ u32 place(int role, unsigned k) const { return role == 1 ? pos_ib[k] : pos_img[k]; }
};

// The entries of item (role ra, observation ka) of block A: emit(B, entry). The host's
// tile_entries explains the cases.
template <typename Emit>
__device__ inline void item_entries(const Lists& l, int ra, unsigned ka, int A, Emit emit) {
  const Args& a = l.a;
  const int j = a.o_pt[ka];
  const bool elim = a.point_off[j] >= 0;
  const bool ka_first = l.first[ka] != 0;
  const u32 pa = l.place(ra, ka);
  const bool a_sum = ra != 1 || ka_first;
  for (unsigned kb = a.pt_begin[j]; kb < a.pt_begin[j + 1]; ++kb) {
    for (int rb = 0; rb < 3; ++rb) {
      const int B = l.block(rb, kb);
      if (B < A) continue;  // also -1
      const u32 pb = l.place(rb, kb);
      const u32 roles = static_cast<u32>(ra | (rb << 2));
      if (rb == 1) {
        if (!l.first[kb]) continue;
        if (ra == 1) {
          if (!ka_first) continue;
          const bool own = ka == kb;
          if (own || elim) emit(B, TileEntry{pa, pb, roles | (own ? 128u : 0u) | (elim ? 64u : 0u)});
        } else {
          const bool own = l.block(1, ka) == B;
          if (own || elim) emit(B, TileEntry{pa, pb, roles | (own ? 32u : 0u) | (elim ? 64u : 0u)});
        }
        continue;
      }
      if (!elim && ka != kb) continue;
      const bool sum = elim && a_sum;
      if (ka != kb && !sum) continue;
      emit(B, TileEntry{pa, pb, roles | (ka == kb ? 32u : 0u) | (sum ? 64u : 0u)});
    }
  }
}

__device__ inline unsigned item_index() { return blockIdx.x * blockDim.x + threadIdx.x; }

__global__ void place_kernel(const Args a, u32* pos_img, u32* pos_ib) {
  const unsigned q = item_index();
  if (q >= a.nobs) return;
  pos_img[a.img_list[q]] = q;
  pos_ib[a.ib_list[q]] = q;
}

__global__ void first_kernel(const Lists l, unsigned char* first) {
  const unsigned k = item_index();
  if (k >= l.a.nobs) return;
  const int c = l.block(1, k);
  bool f = c >= 0;
  for (unsigned q = l.a.pt_begin[l.a.o_pt[k]]; q < k && f; ++q) f = l.block(1, q) != c;
  first[k] = f;
}

__device__ inline unsigned item_observation(const Args& a, int role, unsigned p) {
  return role == 1 ? a.ib_list[p] : a.img_list[p];
}

// count[p] for role's items; one more, 0, so that the prefix sum ends in the total.
__global__ void count_kernel(const Lists l, int role, u64* count) {
  const unsigned p = item_index();
  if (p > l.a.nobs) return;
  u64 n = 0;
  if (p < l.a.nobs) {
    const unsigned k = item_observation(l.a, role, p);
    const int A = l.block(role, k);
    if (A >= 0) item_entries(l, role, k, A, [&](int, const TileEntry&) { ++n; });
  }
  count[p] = n;
}

struct BlockItems {
  int role;
  u32 q0, q1;
};

__global__ void block_totals(const BlockItems* blocks, unsigned n, const u64* prefix, unsigned stride, u64* begin,
                             u64* total) {
  const unsigned b = item_index();
  if (b >= n) return;
  const BlockItems B = blocks[b];
  begin[b] = total[b] = 0;
  if (B.role < 0) return;
  const u64* p = prefix + static_cast<u64>(stride) * B.role;
  begin[b] = p[B.q0];
  total[b] = p[B.q1] - p[B.q0];
}

// The batch of blocks [A0, A1): shift[A - A0] + prefix is an item's place in it.
__global__ void emit_kernel(const Lists l, int role, const u64* prefix, int A0, int A1, u32 nblocks,
                            const long long* shift, u32* keys, TileEntry* entries) {
  const unsigned p = item_index();
  if (p >= l.a.nobs) return;
  const unsigned k = item_observation(l.a, role, p);
  const int A = l.block(role, k);
  if (A < A0 || A >= A1) return;
  long long at = shift[A - A0] + static_cast<long long>(prefix[p]);
  const u32 row = static_cast<u32>(A - A0) * nblocks;
  item_entries(l, role, k, A, [&](int B, const TileEntry& e) {
    keys[at] = row + static_cast<u32>(B);
    entries[at++] = e;
  });
}

struct Placed {
  u32 at, key;
  TileEntry entry;
};

__global__ void place_factors(const Placed* in, unsigned n, u32* keys, TileEntry* entries) {
  const unsigned f = item_index();
  if (f >= n) return;
  keys[in[f].at] = in[f].key;
  entries[in[f].at] = in[f].entry;
}

__global__ void number(u32* v, unsigned n) {
  const unsigned i = item_index();
  if (i < n) v[i] = i;
}

__global__ void take(const TileEntry* in, const u32* order, unsigned n, TileEntry* out) {
  const unsigned i = item_index();
  if (i < n) out[i] = in[order[i]];
}

template <typename K, typename... A>
void per_item(cudaStream_t stream, K kernel, std::size_t n, const A&... a) {
  if (n == 0) return;
  kernel<<<static_cast<unsigned>((n + kGroup - 1) / kGroup), kGroup, 0, stream>>>(a...);
  check(cudaGetLastError(), "kernel launch");
}

}  // namespace

void list_tiles(const gpu::TileListInput& in, cudaStream_t stream,
                const std::function<gpu::Buffer(std::size_t)>& alloc, gpu::Buffer* entries,
                std::vector<gpu::TileCount>* tiles) {
  const std::size_t nobs = in.args.nobs, nb = in.nblocks;
  const unsigned stride = static_cast<unsigned>(nobs) + 1;
  static_assert(sizeof(BlockItems) == sizeof(gpu::TileListInput::Block));

  std::size_t scan_bytes = 0;
  check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, static_cast<u64*>(nullptr), static_cast<u64*>(nullptr),
                                      static_cast<int>(stride), stream),
        "scan");
  Layout l;
  const std::size_t o_at = l.add<int>(in.block_at.size()), o_blocks = l.add<BlockItems>(nb),
                    o_pi = l.add<u32>(nobs), o_pb = l.add<u32>(nobs), o_first = l.add<unsigned char>(nobs),
                    o_count = l.add<u64>(stride), o_prefix = l.add<u64>(3 * static_cast<std::size_t>(stride)),
                    o_begin = l.add<u64>(nb), o_total = l.add<u64>(nb), o_shift = l.add<long long>(nb),
                    o_scan = l.add<char>(scan_bytes);
  const DeviceMemory memory(l.bytes());
  const auto up = [&](void* to, const void* from, std::size_t bytes) {
    if (bytes > 0) check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream), "upload");
  };
  const auto down = [&](void* to, const void* from, std::size_t bytes) {
    if (bytes > 0) check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, stream), "download");
    check(cudaStreamSynchronize(stream), "tile lists");
  };
  int* block_at = memory.at<int>(o_at);
  auto* blocks = memory.at<BlockItems>(o_blocks);
  u32 *pos_img = memory.at<u32>(o_pi), *pos_ib = memory.at<u32>(o_pb);
  auto* first = memory.at<unsigned char>(o_first);
  u64* count = memory.at<u64>(o_count);
  u64* prefix = memory.at<u64>(o_prefix);
  u64 *d_begin = memory.at<u64>(o_begin), *d_total = memory.at<u64>(o_total);
  auto* shift = memory.at<long long>(o_shift);
  void* scan_temp = memory.at<char>(o_scan);

  up(block_at, in.block_at.data(), in.block_at.size() * sizeof(int));
  up(blocks, in.blocks.data(), nb * sizeof(BlockItems));
  per_item(stream, place_kernel, nobs, in.args, pos_img, pos_ib);
  const Lists lists{in.args, block_at, pos_img, pos_ib, first};
  per_item(stream, first_kernel, nobs, lists, first);
  const bool roles[3] = {true, in.args.has_intr != 0, in.args.has_depth != 0};
  for (int r = 0; r < 3; ++r) {
    if (!roles[r]) continue;
    per_item(stream, count_kernel, stride, lists, r, count);
    check(cub::DeviceScan::ExclusiveSum(scan_temp, scan_bytes, count, prefix + r * static_cast<std::size_t>(stride),
                                        static_cast<int>(stride), stream),
          "scan");
  }
  per_item(stream, block_totals, nb, blocks, static_cast<unsigned>(nb), prefix, stride, d_begin, d_total);
  std::vector<u64> begin(nb), total(nb);
  down(begin.data(), d_begin, nb * sizeof(u64));
  down(total.data(), d_total, nb * sizeof(u64));

  std::size_t all = 0;
  std::vector<std::size_t> size(nb);
  for (std::size_t b = 0; b < nb; ++b) all += size[b] = static_cast<std::size_t>(total[b]) + in.factors[b].size();
  in.check(all);
  *entries = alloc(std::max<std::size_t>(all, 1) * sizeof(TileEntry));
  auto* out = device_ptr<TileEntry>(*entries);
  tiles->clear();

  const std::size_t max_blocks =
      std::max<std::size_t>(std::numeric_limits<u32>::max() / std::max<std::size_t>(nb, 1), 1);
  for (std::size_t A0 = 0, done = 0; A0 < nb;) {
    std::size_t A1 = A0, n = 0;
    while (A1 < nb && A1 - A0 < max_blocks && (A1 == A0 || n + size[A1] <= kBatch)) n += size[A1++];
    if (n == 0) {
      A0 = A1;
      continue;
    }
    if (n > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw gpu::DoesNotFit("cuda: one block's tile entries pass 32-bit indices");
    const int ni = static_cast<int>(n);
    const int bits = static_cast<int>(std::bit_width(static_cast<u64>((A1 - A0) * nb)));
    cub::DoubleBuffer<u32> none(nullptr, nullptr);
    std::size_t sort_bytes = 0, runs_bytes = 0;
    check(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, none, none, ni, 0, bits, stream), "sort");
    check(cub::DeviceRunLengthEncode::Encode(nullptr, runs_bytes, static_cast<u32*>(nullptr), static_cast<u32*>(nullptr),
                                             static_cast<int*>(nullptr), static_cast<int*>(nullptr), ni, stream),
          "runs");
    std::vector<Placed> placed;
    std::vector<long long> host_shift(A1 - A0);
    std::size_t base = 0;
    for (std::size_t A = A0; A < A1; ++A) {
      host_shift[A - A0] = static_cast<long long>(base) - static_cast<long long>(begin[A]);
      std::size_t p = base + static_cast<std::size_t>(total[A]);
      for (const auto& f : in.factors[A])
        placed.push_back({static_cast<u32>(p++), static_cast<u32>((A - A0) * nb) + f.b, f.entry});
      base += size[A];
    }
    Layout t;
    const std::size_t o_k0 = t.add<u32>(n), o_k1 = t.add<u32>(n), o_v0 = t.add<u32>(n), o_v1 = t.add<u32>(n),
                      o_raw = t.add<TileEntry>(n), o_placed = t.add<Placed>(placed.size()), o_runs = t.add<int>(1),
                      o_temp = t.add<char>(std::max(sort_bytes, runs_bytes));
    const DeviceMemory batch(t.bytes());
    auto* raw = batch.at<TileEntry>(o_raw);
    auto* d_placed = batch.at<Placed>(o_placed);
    int* d_runs = batch.at<int>(o_runs);
    void* temp = batch.at<char>(o_temp);
    cub::DoubleBuffer<u32> keys(batch.at<u32>(o_k0), batch.at<u32>(o_k1));
    cub::DoubleBuffer<u32> order(batch.at<u32>(o_v0), batch.at<u32>(o_v1));

    up(shift, host_shift.data(), host_shift.size() * sizeof(long long));
    up(d_placed, placed.data(), placed.size() * sizeof(Placed));
    for (int r = 0; r < 3; ++r)
      if (roles[r])
        per_item(stream, emit_kernel, nobs, lists, r, prefix + r * static_cast<std::size_t>(stride), static_cast<int>(A0),
                 static_cast<int>(A1), static_cast<u32>(nb), shift, keys.Current(), raw);
    per_item(stream, place_factors, placed.size(), d_placed, static_cast<unsigned>(placed.size()), keys.Current(), raw);
    per_item(stream, number, n, order.Current(), static_cast<unsigned>(n));
    check(cub::DeviceRadixSort::SortPairs(temp, sort_bytes, keys, order, ni, 0, bits, stream), "sort");
    per_item(stream, take, n, raw, order.Current(), static_cast<unsigned>(n), out + done);
    // The tiles with entries, and how many: the runs of equal keys.
    u32* run_keys = keys.Alternate();
    int* run_counts = reinterpret_cast<int*>(order.Alternate());
    check(cub::DeviceRunLengthEncode::Encode(temp, runs_bytes, keys.Current(), run_keys, run_counts, d_runs, ni, stream),
          "runs");
    int runs = 0;
    down(&runs, d_runs, sizeof(runs));
    std::vector<u32> k(static_cast<std::size_t>(runs));
    std::vector<int> c(static_cast<std::size_t>(runs));
    down(k.data(), run_keys, k.size() * sizeof(u32));
    down(c.data(), run_counts, c.size() * sizeof(int));
    for (std::size_t r = 0; r < k.size(); ++r)
      tiles->push_back({static_cast<u32>(A0 + k[r] / nb), static_cast<u32>(k[r] % nb), static_cast<std::size_t>(c[r])});
    done += n;
    A0 = A1;
  }
}

}  // namespace jba::cuda
