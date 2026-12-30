// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <vector>

#ifndef SELECTED_KV_HOST_SIM
  #define __aicore__
  #define __gm__
  #define __global__
  #define __schedmode__(...)
  #define __mix__(...)
  #define __vector__
#endif
#define SIM_EXPORT extern "C" inline __attribute__((used, visibility("default")))
#define SELECTED_KV_CHECK(c, m) ((c) ? (void)0 : AscendC::Trap(m))
#define SELECTED_KV_SIM_LAUNCH(run, b, s, f, ...) ((void)(s), AscendC::run((b), [&] { f(__VA_ARGS__); }))
#define SELECTED_KV_LAUNCH(...) SELECTED_KV_SIM_LAUNCH(RunHostKernel, __VA_ARGS__)
#define SELECTED_KV_UNION_LAUNCH(...) SELECTED_KV_SIM_LAUNCH(RunUnionKernel, __VA_ARGS__)
using GM_ADDR = uint8_t*;
namespace AscendC {
using namespace std;
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using sz = size_t;
using event_t = int;
constexpr int PIPE_V = 0, PIPE_ALL = 1;
enum class CMPMODE { GE, LT };
enum class RoundMode { CAST_NONE };
enum class HardEvent { V_MTE2, MTE2_V, V_S, S_MTE3, MTE3_S, MTE2_S, V_MTE3, S_V, S_MTE2 };
enum class QuePosition { VECCALC, VECIN, VECOUT };
using TPosition = QuePosition;

struct SimState {
  sz peak_queue = 0, trap_count = 0;
  u32 core_count = 48, union_blocks = 0, copy_blocks = 0, union_launches = 0, copy_launches = 0, sync_count = 0;
};
inline thread_local SimState sim;
inline thread_local u32 bIdx = 0, bCnt = 32;
inline thread_local vector<pair<uintptr_t, sz>> regions;

[[noreturn]] inline void Trap(const char* m = nullptr) { throw(++sim.trap_count, runtime_error(m ? m : "Trap")); }
inline u32 GetBlockIdx() { return bIdx; }
inline u32 GetBlockNum() { return bCnt; }
inline u32 SimCoreCount() { return sim.core_count; }
template <class F>
void RunHostKernel(u32 n, F&& f) {
  for (++sim.copy_launches, sim.copy_blocks = n, bCnt = n, bIdx = 0; bIdx < n; ++bIdx) f();
}

// Each launch owns one reusable barrier; failed or exiting blocks wake peers.
struct UnionBarrier {
  mutex mu;
  condition_variable cv;
  u32 arrived = 0, phase = 0;
  sz traps = 0;
  bool finished = false;
  exception_ptr failure;
  void Wait() {
    unique_lock<mutex> lock(mu);
    if (failure) rethrow_exception(failure);
    if (finished) throw logic_error("SyncAll after block exit");
    if (++arrived == bCnt) return arrived = 0, ++phase, cv.notify_all();
    if (!cv.wait_for(lock, chrono::seconds(10), [&, cur = phase] { return phase != cur || failure; }))
      throw runtime_error("SyncAll timed out");
    if (failure) rethrow_exception(failure);
  }
  void Finish(exception_ptr err = nullptr) {
    lock_guard<mutex> lock(mu);
    traps += sim.trap_count, finished = true;
    if (!failure && (err || arrived))
      failure = err ? err : make_exception_ptr(logic_error("Block exited during SyncAll")), cv.notify_all();
  }
};
inline thread_local UnionBarrier* unionBarrier = nullptr;
template <bool isAivOnly>
inline void SyncAll() {
  static_assert(isAivOnly, "Selected KV union must synchronize all AIV blocks");
  if (!unionBarrier) throw logic_error("SyncAll outside union launch");
  unionBarrier->Wait();
}
template <class F>
void RunUnionKernel(u32 n, F&& f) {
  if (!n || n > SimCoreCount()) throw logic_error("Invalid union block count");
  ++sim.union_launches, sim.union_blocks = n;
  UnionBarrier state;
  vector<thread> blocks;
  const auto& callerRegions = regions;
  try {
    for (u32 i = 0; i < n; ++i)
      blocks.emplace_back([&, i] {
        try {
          regions = callerRegions, bIdx = i, bCnt = n, unionBarrier = &state, f(), state.Finish();
        } catch (...) {
          state.Finish(current_exception());
        }
      });
  } catch (...) {
    state.Finish(current_exception());
  }
  for (auto& block : blocks) block.join();
  sim.trap_count += state.traps, sim.sync_count += state.phase;
  if (state.failure) rethrow_exception(state.failure);
}
struct ScopedCallRegions {
  sz m = regions.size();
  ~ScopedCallRegions() { regions.resize(m); }
  void Add(void* d, sz b) { d ? (void)regions.emplace_back(reinterpret_cast<uintptr_t>(d), b) : (void)0; }
};
inline void CheckGM(const void* d, sz b) {
  const auto addr = reinterpret_cast<uintptr_t>(d);
  for (auto it = regions.rbegin(); it != regions.rend(); ++it)
    if (const auto [base, bytes] = *it; addr >= base && b <= bytes && addr - base <= bytes - b) return;
  throw out_of_range("GM");
}
template <class T, bool G = false>
struct Tensor {
  u8* d_ = nullptr;
  sz n_ = 0, ubOff_ = 0;
  shared_ptr<vector<u64>> o_;
  void SetGlobalBuffer(T* d) { d_ = reinterpret_cast<u8*>(d); }
  bool IsUbAligned() const { return G || ubOff_ % 32 == 0; }
  u8* Acc(sz b) const {
    if constexpr (G) return CheckGM(d_, b), d_;
    return b > n_ ? throw out_of_range("UB") : d_;
  }
  T GetValue(sz i) const {
    T v;
    return memcpy(&v, (*this)[i].Acc(sizeof(T)), sizeof(T)), v;
  }
  void SetValue(sz i, T v) const { memcpy((*this)[i].Acc(sizeof(T)), &v, sizeof(T)); }
  Tensor operator[](sz i) const {
    const sz bytes = (!G && i > n_ / sizeof(T)) ? throw out_of_range("UB") : i * sizeof(T);
    return {d_ + bytes, G ? 0 : n_ - bytes, G ? 0 : ubOff_ + bytes, o_};
  }
  template <class U>
  Tensor<U, G> ReinterpretCast() const {
    return {d_, n_, ubOff_, o_};
  }
};
template <class... Ts>
inline void CheckUbAlign(const Ts&... t) {
  if (!(t.IsUbAligned() && ...)) throw logic_error("UB32");
}
#define LocalTensor Tensor
template <class T>
using GlobalTensor = Tensor<T, true>;
template <QuePosition>
struct TBuf {
  shared_ptr<vector<u64>> d;
  sz n = 0;
  u8* P() const { return reinterpret_cast<u8*>(d->data()); }
  void Init(sz b) { d = make_shared<vector<u64>>(((n = b) + 7) / 8, UINT64_MAX); }
  template <class T>
  Tensor<T> Get() const {
    return {P(), n, 0, d};
  }
};
template <QuePosition, QuePosition, u32 D>
struct TQueBind {
  enum State { Free, Allocated, Queued, InUse };
  struct Slot : TBuf<QuePosition::VECCALC> {
    State state = Free;
  } slots[D];
  queue<Slot*> fifo;
  Slot& Transition(State from, State to, u8* ptr = nullptr) {
    for (auto& s : slots)
      if (s.state == from && (from == Free || ptr == s.P())) return s.state = to, s;
    throw logic_error("Invalid copy queue transition");
  }
  void Init(sz c, sz b) {
    for (auto& s : slots) s.Init(c == D ? b : throw logic_error("Invalid queue depth"));
  }
  template <class T>
  Tensor<T> AllocTensor() {
    return Transition(Free, Allocated).template Get<T>();
  }
  void EnQue(Tensor<u8> t) {
    fifo.push(&Transition(Allocated, Queued, t.Acc(0))), sim.peak_queue = max(sim.peak_queue, fifo.size());
  }
  template <class T>
  Tensor<T> DeQue() {
    auto& s = Transition(Queued, InUse, fifo.empty() ? throw logic_error("Empty copy queue") : fifo.front()->P());
    return fifo.pop(), s.template Get<T>();
  }
  void FreeTensor(Tensor<u8> t) { Transition(InUse, Free, t.Acc(0)); }
  ~TQueBind() noexcept(false) {
    for (auto& s : slots)
      if (s.state != Free && !uncaught_exceptions()) throw logic_error("Undrained copy queue");
  }
};
struct TPipe {
  sz ub_ = 0;
  void AddUb(sz b) {
    if (b > 196608 || (ub_ += ((b + 31) / 32) * 32) > 196608) throw out_of_range("UB");
  }
  void InitBuffer(TBuf<QuePosition::VECCALC>& b, sz n) { AddUb(n), b.Init(n); }
  template <class Q>
  void InitBuffer(Q& q, sz c, sz n) {
    for (sz i = 0; i < c; ++i) AddUb(n);
    q.Init(c, n);
  }
  int FetchEventID(HardEvent) const { return 0; }
};
inline const TPipe pipe{};
inline const TPipe* GetTPipePtr() { return &pipe; }
template <HardEvent>
void SetFlag(int) {}
template <HardEvent>
void WaitFlag(int) {}
template <int>
void PipeBarrier() {}
struct DataCopyParams {
  uint16_t blocks;
  u32 bytes, sourceStride, destinationStride, reserved = 0;
};
template <class T>
struct DataCopyPadExtParams {
  bool enabled;
  u32 left, right;
  float value;
};
struct GatherMaskParams {
  u32 repeatTimes, src0BlockStride, src0RepeatStride, src1RepeatStride;
};
template <class T, bool D, bool S>
void DataCopyPad(Tensor<T, D> d, Tensor<T, S> s, DataCopyParams p, DataCopyPadExtParams<T> x = {}) {
  if (x.enabled || p.blocks != 1 || p.sourceStride || p.destinationStride || p.bytes % sizeof(T))
    throw runtime_error("Pad");
  CheckUbAlign(d, s), memcpy(d.Acc(p.bytes), s.Acc(p.bytes), p.bytes);
}
template <class T, bool D, bool S>
void DataCopy(Tensor<T, D> d, Tensor<T, S> s, sz n) {
  if (n > UINT32_MAX / sizeof(T) || n * sizeof(T) % 32) throw logic_error("DC32");
  DataCopyPad(d, s, {1, static_cast<u32>(n * sizeof(T)), 0, 0});
}
#define VEC(S, A, E, ...)                                          \
  template <__VA_ARGS__>                                           \
  inline void S {                                                  \
    for (sz i = (CheckUbAlign A, 0); i < n; ++i) d.SetValue(i, E); \
  }
VEC(Duplicate(Tensor<T> d, T v, sz n), (d), v, class T)
VEC(ArithProgression(Tensor<T> d, T a, T s, sz n), (d), a + T(i) * s, class T)
VEC(And(Tensor<T> d, Tensor<T> a, Tensor<T> b, sz n), (d, a, b), a.GetValue(i) & b.GetValue(i), class T)
VEC(Or(Tensor<T> d, Tensor<T> a, Tensor<T> b, sz n), (d, a, b), a.GetValue(i) | b.GetValue(i), class T)
VEC(Cast(Tensor<D> d, Tensor<S> s, RoundMode, sz n), (d, s), static_cast<D>(s.GetValue(i)), class D, class S)
#undef VEC
inline void CompareScalar(Tensor<u8> d, Tensor<float> s, float v, CMPMODE m, sz n) {
  for (sz i = (CheckUbAlign(d, s), Duplicate(d, u8{0}, n % 64 ? throw logic_error("CS64") : n / 8), 0); i < n; ++i)
    if (m == CMPMODE::GE ? s.GetValue(i) >= v : s.GetValue(i) < v)
      d.SetValue(i / 8, d.GetValue(i / 8) | (1U << (i % 8)));
}
inline void GatherMask(Tensor<u32> d, Tensor<u32> s, Tensor<u32> b, bool, u32 n, GatherMaskParams, u64& sel) {
  for (sz i = (CheckUbAlign(d, s, b), sel = 0); i < n; ++i)
    if (b.GetValue(i / 32) & (1U << (i % 32))) d.SetValue(sel++, s.GetValue(i));
}
}  // namespace AscendC
SIM_EXPORT AscendC::SimState* selected_kv_sim_state() { return &AscendC::sim; }

#ifdef SELECTED_KV_HOST_SIM
namespace {
inline bool IsExpectedDevice(const at::Tensor& t) { return t.device().is_cpu(); }
inline void OnSimBasesExported(const uint64_t* b, int64_t n, uint64_t s) {
  for (int64_t i = 0; i < n; ++i)
    if (std::pair r{uintptr_t(b[i]), size_t(s)};
        b[i] && !std::count(AscendC::regions.begin(), AscendC::regions.end(), r))
      AscendC::regions.push_back(r);
}
template <typename Fn>
void Dispatch(const char*, const at::Tensor&, std::vector<at::Tensor> keep, Fn launch) {
  AscendC::ScopedCallRegions regions;
  for (const auto& t : keep) regions.Add(t.data_ptr(), StorageAvailBytes(t, "Sim buffer storage out of bounds"));
  launch(reinterpret_cast<void*>(1), keep);
}
}  // namespace

SIM_EXPORT void selected_kv_sim_set_mapper(HybmMapperFn fn) {
  auto& st = HybmState();
  std::unique_lock<std::mutex> lk(st.mu);
  if (void* old = st.handle; (st.handle = nullptr, st.mapper = fn, lk.unlock(), old)) dlclose(old);
}
SIM_EXPORT void selected_kv_sim_reset() {
  selected_kv_sim_set_mapper(nullptr), AscendC::regions.clear(), AscendC::sim = {};
}
#endif
