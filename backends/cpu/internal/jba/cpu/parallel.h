#pragma once

// A small persistent thread pool with deterministic results:
// - parallel_for splits [0, n) into ranges; callers write disjoint outputs.
// - sum() adds fixed-size blocks, then adds the block sums in order, so the result
//   is the same for any thread count.
//
// The conjugate gradients loop hands out thousands of loops of tens of microseconds,
// so ranges are claimed without a lock, and a thread out of work watches for the next
// loop for a short while (kSpin) before it sleeps (D172).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace jba::cpu {

inline void cpu_relax() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#elif defined(_MSC_VER) && defined(_M_ARM64)
  __yield();
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("isb");
#endif
}

class ThreadPool {
 public:
  explicit ThreadPool(int threads) {
    if (threads <= 0) threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { work(); });
    size_ = threads;
  }
  ~ThreadPool() {
    stop_ = true;
    publish(0);
    for (auto& w : workers_) w.join();
  }
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const { return size_; }

  // Calls fn(begin, end) over chunks of [0, n). Blocks until all chunks are done.
  void parallel_for(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn,
                    std::size_t min_chunk = 256) {
    if (n == 0) return;
    const std::size_t max_chunks = static_cast<std::size_t>(size_) * 4;
    std::size_t chunks = std::min(max_chunks, (n + min_chunk - 1) / min_chunk);
    if (chunks <= 1 || size_ == 1) {
      fn(0, n);
      return;
    }
    const std::size_t step = (n + chunks - 1) / chunks;
    chunks = (n + step - 1) / step;
    // No thread reads these now: every chunk of the last loop is done, and only a
    // thread holding a chunk reads them.
    fn_ = &fn;
    n_ = n;
    step_ = step;
    chunks_ = static_cast<std::uint32_t>(chunks);
    done_.store(0, std::memory_order_relaxed);
    publish(chunks_);
    run_chunks();
    const auto all_done = [&] { return done_.load() == chunks_; };
    if (spin_until(all_done)) return;
    std::unique_lock<std::mutex> lock(mutex_);
    caller_sleeps_ = true;
    finished_.wait(lock, all_done);
    caller_sleeps_ = false;
  }

  // Deterministic sum of f(i) for i in [0, n).
  template <typename F>
  double sum(std::size_t n, F f) {
    constexpr std::size_t kBlock = 1024;
    const std::size_t blocks = (n + kBlock - 1) / kBlock;
    std::vector<double> partial(blocks, 0.0);
    parallel_for(
        blocks,
        [&](std::size_t b0, std::size_t b1) {
          for (std::size_t b = b0; b < b1; ++b) {
            const std::size_t end = std::min(n, (b + 1) * kBlock);
            double s = 0;
            for (std::size_t i = b * kBlock; i < end; ++i) s += f(i);
            partial[b] = s;
          }
        },
        1);
    double total = 0;
    for (double s : partial) total += s;
    return total;
  }

 private:
  static constexpr std::chrono::microseconds kSpin{50};

  // Watches for `ready` for at most kSpin.
  template <typename Ready>
  static bool spin_until(const Ready& ready) {
    if (ready()) return true;
    const auto end = std::chrono::steady_clock::now() + kSpin;
    do {
      for (int i = 0; i < 16; ++i) {
        cpu_relax();
        if (ready()) return true;
      }
    } while (std::chrono::steady_clock::now() < end);
    return false;
  }

  static std::uint32_t loop_of(std::uint64_t ticket) { return static_cast<std::uint32_t>(ticket >> 32); }

  // Starts loop number loop_of(ticket_) + 1 with `chunks` chunks to claim.
  void publish(std::uint32_t chunks) {
    const std::uint64_t next = std::uint64_t{loop_of(ticket_.load(std::memory_order_relaxed)) + 1u} << 32;
    ticket_.store(next | chunks);
    // Either a worker going to sleep has counted itself in sleepers_ before this load,
    // or it sees the new ticket before it sleeps (both sequentially consistent).
    if (sleepers_.load() == 0) return;
    { std::lock_guard<std::mutex> lock(mutex_); }
    wake_.notify_all();
  }

  // Claims chunks until none is left. The number of the loop and its unclaimed chunks
  // are one word, so a claim is always of the current loop, and holding one keeps the
  // loop from ending.
  void run_chunks() {
    std::uint64_t t = ticket_.load();
    for (;;) {
      if (static_cast<std::uint32_t>(t) == 0) return;
      if (!ticket_.compare_exchange_weak(t, t - 1)) continue;
      const std::size_t begin = std::size_t{chunks_ - static_cast<std::uint32_t>(t)} * step_;
      const std::uint32_t chunks = chunks_;
      (*fn_)(begin, std::min(n_, begin + step_));
      if (done_.fetch_add(1) + 1 == chunks && caller_sleeps_.load()) {
        { std::lock_guard<std::mutex> lock(mutex_); }
        finished_.notify_all();
      }
      t = ticket_.load();
    }
  }

  void work() {
    std::uint32_t seen = 0;
    const auto changed = [&] { return loop_of(ticket_.load()) != seen; };
    for (;;) {
      if (!spin_until(changed)) {
        std::unique_lock<std::mutex> lock(mutex_);
        ++sleepers_;
        wake_.wait(lock, changed);
        --sleepers_;
      }
      seen = loop_of(ticket_.load());
      if (stop_.load()) return;
      run_chunks();
    }
  }

  std::vector<std::thread> workers_;
  int size_ = 1;
  // The current loop, written by the caller before it publishes the ticket.
  const std::function<void(std::size_t, std::size_t)>* fn_ = nullptr;
  std::size_t n_ = 0, step_ = 0;
  std::uint32_t chunks_ = 0;
  // Loop number in the high half, unclaimed chunks in the low half.
  alignas(64) std::atomic<std::uint64_t> ticket_{0};
  alignas(64) std::atomic<std::uint32_t> done_{0};
  std::atomic<bool> caller_sleeps_{false}, stop_{false};
  std::atomic<int> sleepers_{0};
  std::mutex mutex_;
  std::condition_variable wake_, finished_;
};

}  // namespace jba::cpu
