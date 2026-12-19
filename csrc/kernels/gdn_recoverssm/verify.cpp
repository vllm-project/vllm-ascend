// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Six-position GDN verification. A3, 2 vector subblocks per cube.
// One task owns one K head, its Gram matrix and the four corresponding V heads.
// Variable lengths 0..6; nonpositive page IDs never write replay. All strides are in elements. State is read-only.
#include "kernel_operator.h"
using namespace AscendC;
namespace vllm_ascend {
namespace gdn_verify {
using BF = bfloat16_t;
using F = LocalTensor<float>;
using G = GlobalTensor<float>;
constexpr int TILE = 2048, STATES = 16384;
constexpr int SLOT = 2048 + 256 + 4 * 2048;
constexpr float SCALE = 0.08838834764831845f;
#define AI __aicore__ inline
AI void syncPipe() { PipeBarrier<PIPE_ALL>(); }
AI void vectorFence() { PipeBarrier<PIPE_V>(); }

struct Project {
  TBuf<TPosition::A1> a1;
  TBuf<TPosition::B1> b1;
  TBuf<TPosition::A2> a2;
  TBuf<TPosition::B2> b2;
  TBuf<TPosition::CO1> c1;
  AI void Init(TPipe& pipe) {
    pipe.InitBuffer(a1, TILE * 4);
    pipe.InitBuffer(b1, 4 * STATES * 4);
    pipe.InitBuffer(a2, TILE * 4);
    pipe.InitBuffer(b2, STATES * 4);
    pipe.InitBuffer(c1, TILE * 4);
  }
  template <int N>
  AI void dot(F left, F right, F acc, G target) {
    MmadParams mm;
    mm.m = 16;
    mm.n = N;
    mm.k = 128;
    mm.cmatrixInitVal = true;
    Mmad(acc, left, right, mm);
    syncPipe();
    FixpipeParamsV220 fp;
    fp.nSize = N;
    fp.mSize = 16;
    fp.srcStride = 16;
    fp.dstStride = N;
    fp.ndNum = 1;
    Fixpipe<float, float, CFG_ROW_MAJOR>(target, acc, fp);
  }
  AI void Run(G state, G scratch, GlobalTensor<int32_t> pages, int tasks, int64_t ss, int blocks, int si, int npages) {
    F x = a1.Get<float>(), weights = b1.Get<float>(), left = a2.Get<float>(), right = b2.Get<float>(),
      acc = c1.Get<float>();
    Nd2NzParams nx{1, 16, 128, 0, 128, 16, 1, 0};
    Nd2NzParams ns{1, 128, 128, 0, 128, 128, 1, 0};
    LoadData2DParams lx{0, 16, 1, 0, 0, false, 0}, ls{0, 128, 1, 0, 0, false, 0};
    int core = GetBlockIdx(), parity = 0;
    for (int g = core; g < tasks; g += blocks) {
      int page = pages.GetValue((g / 8) * si);
      if (page <= 0 || page >= npages) page = 0;
      G slot = scratch[g * SLOT];
      int64_t offset = int64_t(page) * ss + (g % 8) * 4 * STATES;
      for (int j = 0; j < 4; j++) DataCopy(weights[j * STATES], state[offset + j * STATES], ns);
      if (parity == 0)
        CrossCoreWaitFlag(2);
      else
        CrossCoreWaitFlag(4);
      DataCopy(x, slot, nx);
      syncPipe();
      LoadData(left, x, lx);
      LoadData(right, x, lx);
      syncPipe();
      dot<16>(left, right, acc, slot[TILE]);
      for (int j = 0; j < 4; j++) {
        LoadData(right, weights[j * STATES], ls);
        syncPipe();
        dot<128>(left, right, acc, slot[TILE + 256 + j * TILE]);
      }
      if (parity == 0)
        CrossCoreSetFlag<2, PIPE_FIX>(3);
      else
        CrossCoreSetFlag<2, PIPE_FIX>(5);
      parity = 1 - parity;
      syncPipe();
    }
  }
};
struct VectorPart {
  GlobalTensor<int32_t> starts;
  GlobalTensor<BF> bias16, log16;
  int si, sa, sb, so, nt, npages, flags;
  AI int count(int row, int bos) {
    int n = starts.GetValue(row + 1) - bos;
    return (bos >= 0 && n > 0 && n <= 6 && bos + n <= nt) ? n : 0;
  }
  TBuf<TPosition::VECCALC> work;
  AI void Init(TPipe& pipe) { pipe.InitBuffer(work, 73728); }
  AI void pack(GlobalTensor<BF> query, GlobalTensor<BF> key, G slot, int group, int sub, int parity) {
    F w = work.Get<float>();
    LocalTensor<BF> bf = w[4096].ReinterpretCast<BF>();
    F x = w[2048], sq = w[0], sums = w[4608];
    int bos = starts.GetValue(group / 8), n = count(group / 8, bos);
    int base = bos * 6144 + (group % 8) * 128;
    if (n != 6) {
      Duplicate(w[4096], 0.f, 384);
      syncPipe();
    }
    if (n) {
      DataCopyParams copy{uint16_t(n), 8, (6144 - 128) / 16, 0};
      if (sub == 0)
        DataCopy(bf, key[base], copy);
      else
        DataCopy(bf, query[base], copy);
    }
    Duplicate(x[768], 0.f, 256);
    syncPipe();
    Cast(x, bf, RoundMode::CAST_NONE, 768);
    vectorFence();
    Mul(sq, x, x, 768);
    vectorFence();
    WholeReduceSum(sums, sq, 64, 12, 1, 1, 8);
    syncPipe();
#pragma unroll 6
    for (int t = 0; t < 6; t++) {
      float z = sums.GetValue(2 * t) + sums.GetValue(2 * t + 1) + 1e-6f;
      float norm = (sub == 0 ? 1.f : SCALE) / sqrt(z);
      Muls(x[t * 128], x[t * 128], norm, 128);
    }
    syncPipe();
    DataCopy(slot[sub * 1024], x, 1024);
    if (parity == 0)
      CrossCoreSetFlag<2, PIPE_MTE3>(2);
    else
      CrossCoreSetFlag<2, PIPE_MTE3>(4);
  }
  AI void initGate(G logs, G bias) {
    F w = work.Get<float>(), l = w[5632], h = w[5696];
    if (flags & 1)
      DataCopy(w[6000].ReinterpretCast<BF>(), log16, 32);
    else
      DataCopy(l, logs, 32);
    if (flags & 2)
      DataCopy(w[6048].ReinterpretCast<BF>(), bias16, 32);
    else
      DataCopy(h, bias, 32);
    Duplicate(w[4864], 1.f, 192);
    syncPipe();
    if (flags & 1) Cast(l, w[6000].ReinterpretCast<BF>(), RoundMode::CAST_NONE, 32);
    if (flags & 2) Cast(h, w[6048].ReinterpretCast<BF>(), RoundMode::CAST_NONE, 32);
    vectorFence();
    Exp(l, l, 32);
    vectorFence();
    Muls(l, l, -1.f, 32);
    vectorFence();
  }
  // For x > 20 use x instead of evaluating exp(x) on an unbounded input.
  AI void gate(GlobalTensor<BF> a, GlobalTensor<BF> b, int bos, int n) {
    F w = work.Get<float>(), d = w[5120], e = w[5376], l = w[5632], h = w[5696];
    LocalTensor<BF> ax = w[5760].ReinterpretCast<BF>();
    if (n < 6) {
      Duplicate(w[5760], 0.f, 192);
      syncPipe();
    }
    DataCopy(ax, a[bos * sa], DataCopyParams{uint16_t(n), 2, uint16_t((sa - 32) / 16), 0});
    DataCopy(ax[192], b[bos * sb], DataCopyParams{uint16_t(n), 2, uint16_t((sb - 32) / 16), 0});

    syncPipe();
    Cast(d, ax, RoundMode::CAST_NONE, 192);
    Cast(e, ax[192], RoundMode::CAST_NONE, 192);
    vectorFence();

    Add(d, d, h, 32, 6, {1, 1, 1, 4, 4, 0});
    Muls(e, e, -1.f, 192);
    vectorFence();
    F clipped = w[4672];
    Mins(clipped, d, 20.f, 192);
    Exp(e, e, 192);
    vectorFence();
    Exp(clipped, clipped, 192);
    vectorFence();
    Adds(clipped, clipped, 1.f, 192);
    Adds(e, e, 1.f, 192);
    vectorFence();
    Ln(clipped, clipped, 192);
    Div(e, w[4864], e, 192);
    vectorFence();
    Max(d, d, clipped, 192);
    vectorFence();

    Mul(d, d, l, 32, 6, {1, 1, 1, 4, 4, 0});
    vectorFence();
    Exp(d, d, 192);
  }
  // One vector subblock updates two adjacent value heads. Their decay
  // and correction vectors differ, but all Gram coefficients are shared.
  // A 257-float replay record has 264 floats in UB before unpadded DMA.
  AI void solve(GlobalTensor<BF> value, GlobalTensor<BF> out, G replay, G slot, int group, int sub, int page,
                int64_t sr, int bos, int n) {
    // UB float offsets: K 0, Gram 1024, gates 5120/5376, P 6144,
    // V input 10240 (bf16), V 11264, output 12800 (bf16), records 14336.
    F w = work.Get<float>(), keys = w[0], gram = w[1024], p = w[6144];
    F d = w[5120], e = w[5376], v = w[11264], rec = w[14336];
    LocalTensor<BF> vb = w[10240].ReinterpretCast<BF>(), ob = w[12800].ReinterpretCast<BF>();

    const int head = (group % 8) * 4 + sub * 2;
    int src = bos * 6144 + head * 128;
    int dst = bos * so + head * 128;
    if (!n) return;
    if (page <= 0 || page >= npages) {
      Duplicate(w[12800], 0.f, 768);
      syncPipe();
      DataCopy(out[dst], ob, DataCopyParams{uint16_t(n), 16, 0, uint16_t((so - 256) / 16)});
      syncPipe();
      return;
    }
    DataCopy(keys, slot, 768);
    DataCopy(gram, slot[TILE], 256);
    DataCopy(p, slot[TILE + 256 + sub * 2 * TILE], 2 * TILE);
    if (n < 6) {
      Duplicate(w[10240], 0.f, 768);
      syncPipe();
    }
    DataCopy(vb, value[src], DataCopyParams{uint16_t(n), 16, (6144 - 256) / 16, 0});
    syncPipe();
    Cast(v, vb, RoundMode::CAST_NONE, 1536);
#pragma unroll 6
    for (int t = 0; t < 6; t++) {
      for (int h = 0; h < 2; h++) {
        F c = rec[(6 * h + t) * 264];
        DataCopy(c[128], keys[t * 128], 128);
        c.SetValue(256, d.GetValue(t * 32 + head + h));
      }
    }
    vectorFence();
#pragma unroll 6
    for (int t = 0; t < 6; t++) {
      F u = p[t * 128], y = p[1024 + t * 128], diff = rec[t * 264];
      F u1 = p[TILE + t * 128], y1 = p[TILE + 1024 + t * 128], diff1 = rec[(6 + t) * 264];
#pragma unroll
      for (int i = 0; i < t; i++) {
        float a = d.GetValue(i * 32 + head), a1 = d.GetValue(i * 32 + head + 1);
        float gk = gram.GetValue(16 * t + i), gq = gram.GetValue(16 * (t + 8) + i);
        Muls(u, u, a, 128);
        Muls(y, y, a, 128);
        Muls(u1, u1, a1, 128);
        Muls(y1, y1, a1, 128);
        vectorFence();
        Axpy(u, rec[i * 264], gk, 128);
        Axpy(y, rec[i * 264], gq, 128);
        Axpy(u1, rec[(6 + i) * 264], gk, 128);
        Axpy(y1, rec[(6 + i) * 264], gq, 128);
        vectorFence();
      }
      float decay = d.GetValue(t * 32 + head), decay1 = d.GetValue(t * 32 + head + 1);
      Muls(u, u, decay, 128);
      Muls(y, y, decay, 128);
      Muls(u1, u1, decay1, 128);
      Muls(y1, y1, decay1, 128);
      vectorFence();
      Sub(diff, v[t * 256], u, 128);
      Sub(diff1, v[t * 256 + 128], u1, 128);
      vectorFence();
      Muls(diff, diff, e.GetValue(t * 32 + head), 128);
      Muls(diff1, diff1, e.GetValue(t * 32 + head + 1), 128);
      vectorFence();
      float sq = gram.GetValue(16 * (8 + t) + t);
      Axpy(y, diff, sq, 128);
      Axpy(y1, diff1, sq, 128);
      vectorFence();
      Cast(ob[t * 256], y, RoundMode::CAST_RINT, 128);
      Cast(ob[t * 256 + 128], y1, RoundMode::CAST_RINT, 128);
    }
    syncPipe();
    DataCopy(out[dst], ob, DataCopyParams{uint16_t(n), 16, 0, uint16_t((so - 256) / 16)});
    auto target = replay[int64_t(page) * sr + head * 1542];
    if (n == 6)
      DataCopyPad(target, rec, DataCopyExtParams{12, 257 * 4, 0, 0, 0});
    else {
      DataCopyPad(target, rec, DataCopyExtParams{uint16_t(n), 257 * 4, 0, 0, 0});
      DataCopyPad(target[1542], rec[6 * 264], DataCopyExtParams{uint16_t(n), 257 * 4, 0, 0, 0});
    }
    syncPipe();
  }
  AI void Run(GlobalTensor<BF> query, GlobalTensor<BF> key, GlobalTensor<BF> value, GlobalTensor<BF> a,
              GlobalTensor<BF> b, G logs, G bias, GlobalTensor<BF> out, G replay, G scratch,
              GlobalTensor<int32_t> pages, int tasks, int64_t sr, int blocks) {
    // Pack g+1 before waiting for g. Flag pairs 2/3 and 4/5 are reused
    // only after their previous projection has been consumed.
    int sub = GetSubBlockIdx(), core = GetBlockIdx() / 2;
    initGate(logs, bias);
    if (core < tasks) pack(query, key, scratch[core * SLOT], core, sub, 0);
    int parity = 0;
    for (int g = core; g < tasks; g += blocks) {
      int next = g + blocks;
      if (next < tasks) pack(query, key, scratch[next * SLOT], next, sub, 1 - parity);
      int bos = starts.GetValue(g / 8), n = count(g / 8, bos);
      int page = pages.GetValue((g / 8) * si);
      if (n && page > 0 && page < npages) gate(a, b, bos, n);
      if (parity == 0)
        CrossCoreWaitFlag(3);
      else
        CrossCoreWaitFlag(5);
      solve(value, out, replay, scratch[g * SLOT], g, sub, page, sr, bos, n);
      parity = 1 - parity;
    }
  }
};

}  // namespace gdn_verify
}  // namespace vllm_ascend

using namespace vllm_ascend::gdn_verify;
extern "C" __global__ __aicore__ void gdn6_ac(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR a, GM_ADDR b, GM_ADDR logs,
                                              GM_ADDR bias, GM_ADDR state, GM_ADDR pages, GM_ADDR out, GM_ADDR replay,
                                              GM_ADDR scratch, int rows, int64_t ss, int64_t sr, int blocks,
                                              GM_ADDR starts, int si, int sa, int sb, int so, int nt, int npages,
                                              int flags) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  TPipe pipe;
  G s, r, ws, lg, dt;
  GlobalTensor<BF> query, key, value, aa, bb, o;
  GlobalTensor<int32_t> ids;
  s.SetGlobalBuffer((__gm__ float*)state);
  r.SetGlobalBuffer((__gm__ float*)replay);
  ws.SetGlobalBuffer((__gm__ float*)scratch);
  ids.SetGlobalBuffer((__gm__ int32_t*)pages);
  query.SetGlobalBuffer((__gm__ BF*)q);
  key.SetGlobalBuffer((__gm__ BF*)k);
  value.SetGlobalBuffer((__gm__ BF*)v);
  aa.SetGlobalBuffer((__gm__ BF*)a);
  bb.SetGlobalBuffer((__gm__ BF*)b);
  o.SetGlobalBuffer((__gm__ BF*)out);
  lg.SetGlobalBuffer((__gm__ float*)logs);
  dt.SetGlobalBuffer((__gm__ float*)bias);
  if ASCEND_IS_AIC {
    Project cube;
    cube.Init(pipe);
    cube.Run(s, ws, ids, rows * 8, ss, blocks, si, npages);
  }
  if ASCEND_IS_AIV {
    VectorPart vec;
    vec.Init(pipe);
    vec.starts.SetGlobalBuffer((__gm__ int32_t*)starts);
    vec.bias16.SetGlobalBuffer((__gm__ BF*)bias);
    vec.log16.SetGlobalBuffer((__gm__ BF*)logs);
    vec.si = si;
    vec.sa = sa;
    vec.sb = sb;
    vec.so = so;
    vec.nt = nt;
    vec.npages = npages;
    vec.flags = flags;
    vec.Run(query, key, value, aa, bb, lg, dt, o, r, ws, ids, rows * 8, sr, blocks);
  }
}
namespace vllm_ascend {
namespace gdn_verify {
void gdn_recoverssm_verify_launch(void* stream, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* a, uint8_t* b,
                                  uint8_t* logs, uint8_t* bias, uint8_t* state, uint8_t* pages, uint8_t* out,
                                  uint8_t* replay, uint8_t* scratch, int rows, int64_t ss, int64_t sr, int blocks,
                                  uint8_t* starts, int si, int sa, int sb, int so, int nt, int npages, int flags) {
  gdn6_ac<<<blocks, nullptr, stream>>>(q, k, v, a, b, logs, bias, state, pages, out, replay, scratch, rows, ss, sr,
                                       blocks, starts, si, sa, sb, so, nt, npages, flags);
}

}  // namespace gdn_verify
}  // namespace vllm_ascend
