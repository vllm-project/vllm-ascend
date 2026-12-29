// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// A3 mixed Cube/Vector verification for windows of two to eight positions.
// Each job projects up to four value heads sharing one key head. The two
// vector subblocks each own at most two of those heads.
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

struct Job {
  int row, key, head, count;
};

struct VerifyLayout {
  int hk, hv, ratio, chunks, window, blocks, sq, sv;
  AI Job job(int g) const {
    int key = (g / chunks) % hk;
    int first = (g % chunks) * 4;
    int left = ratio - first;
    return {g / (hk * chunks), key, key * ratio + first, left < 4 ? left : 4};
  }
  // Both vectors read packed K. Waiting for projection g+2 guarantees
  // both have solved g before either starts packing g+4 into its slot.
  AI int slot(int g) const { return (g % (4 * blocks)) * SLOT; }
  // The Cube consumes staged BF16 checkpoints before signalling completion.
  AI int staged(int g) const { return 4 * blocks * SLOT + (g % (2 * blocks)) * 4 * STATES; }
};

struct Project {
  VerifyLayout layout;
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
  AI void Run(G state, G scratch, GlobalTensor<int32_t> pages, int tasks, int64_t ss, int blocks, int si, int npages,
              int flags) {
    F x = a1.Get<float>(), weights = b1.Get<float>(), left = a2.Get<float>(), right = b2.Get<float>(),
      acc = c1.Get<float>();
    Nd2NzParams nx{1, 16, 128, 0, 128, 16, 1, 0};
    Nd2NzParams ns{1, 128, 128, 0, 128, 128, 1, 0};
    LoadData2DParams lx{0, 16, 1, 0, 0, false, 0}, ls{0, 128, 1, 0, 0, false, 0};
    int core = GetBlockIdx(), parity = 0;
    for (int g = core; g < tasks; g += blocks) {
      Job job = layout.job(g);
      int page = pages.GetValue(job.row * si);
      if (page <= 0 || page >= npages) page = 0;
      G slot = scratch[layout.slot(g)];
      int64_t offset = int64_t(page) * ss + job.head * STATES;
      if (!(flags & 4)) {
        for (int j = 0; j < job.count; ++j) DataCopy(weights[j * STATES], state[offset + j * STATES], ns);
      }
      if (parity == 0)
        CrossCoreWaitFlag(2);
      else
        CrossCoreWaitFlag(4);
      if (flags & 4) {
        for (int j = 0; j < job.count; ++j) DataCopy(weights[j * STATES], scratch[layout.staged(g) + j * STATES], ns);
      }
      DataCopy(x, slot, nx);
      syncPipe();
      LoadData(left, x, lx);
      LoadData(right, x, lx);
      syncPipe();
      dot<16>(left, right, acc, slot[TILE]);
      for (int j = 0; j < job.count; j++) {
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
  VerifyLayout layout;
  GlobalTensor<BF> state16;
  int64_t ss;
  GlobalTensor<int32_t> starts;
  GlobalTensor<BF> bias16, log16;
  int si, sa, sb, so, nt, npages, flags;
  AI int count(int row, int bos) {
    int n = starts.GetValue(row + 1) - bos;
    return (bos >= 0 && n > 0 && n <= layout.window && bos <= nt - n) ? n : 0;
  }
  TBuf<TPosition::VECCALC> work;
  AI void Init(TPipe& pipe) { pipe.InitBuffer(work, 80 * 1024); }
  AI void pack(GlobalTensor<BF> query, GlobalTensor<BF> key, G scratch, GlobalTensor<int32_t> pages, int group, int sub,
               int parity) {
    Job job = layout.job(group);
    G slot = scratch[layout.slot(group)];
    F w = work.Get<float>();
    LocalTensor<BF> bf = w[4096].ReinterpretCast<BF>();
    F x = w[2048], sq = w[0], sums = w[4608];
    int bos = starts.GetValue(job.row), n = count(job.row, bos);
    int base = (n ? bos : 0) * layout.sq + job.key * 128;
    if (n != 8) {
      Duplicate(w[4096], 0.f, 512);
      syncPipe();
    }
    if (n) {
      DataCopyParams copy{uint16_t(n), 8, uint16_t((layout.sq - 128) / 16), 0};
      if (sub == 0)
        DataCopy(bf, key[base], copy);
      else
        DataCopy(bf, query[base], copy);
    }
    syncPipe();
    Cast(x, bf, RoundMode::CAST_NONE, 1024);
    vectorFence();
    Mul(sq, x, x, 1024);
    vectorFence();
    WholeReduceSum(sums, sq, 64, 16, 1, 1, 8);
    syncPipe();
#pragma unroll 8
    for (int t = 0; t < 8; t++) {
      float z = sums.GetValue(2 * t) + sums.GetValue(2 * t + 1) + 1e-6f;
      float norm = (sub == 0 ? 1.f : SCALE) / sqrt(z);
      Muls(x[t * 128], x[t * 128], norm, 128);
    }
    syncPipe();
    DataCopy(slot[sub * 1024], x, 1024);
    if (flags & 4) {
      int page = pages.GetValue(job.row * si);
      if (page <= 0 || page >= npages) page = 0;
      auto packed = w[6144].ReinterpretCast<BF>();
      F expanded = w[10240];
      for (int j = sub; j < job.count; j += 2) {
        for (int k = 0; k < STATES; k += 8192) {
          DataCopy(packed, state16[int64_t(page) * ss + (job.head + j) * STATES + k], 8192);
          syncPipe();
          Cast(expanded, packed, RoundMode::CAST_NONE, 8192);
          syncPipe();
          DataCopy(scratch[layout.staged(group) + j * STATES + k], expanded, 8192);
          syncPipe();
        }
      }
    }
    if (parity == 0)
      CrossCoreSetFlag<2, PIPE_MTE3>(2);
    else
      CrossCoreSetFlag<2, PIPE_MTE3>(4);
  }
  // Pad each short gate row to one 32-byte BF16 block, including odd tails.
  AI void gate(GlobalTensor<BF> a, GlobalTensor<BF> b, G logs, G bias, int bos, int n, int head, int width) {
    F w = work.Get<float>(), l = w[5632], h = w[5696], d = w[5120], e = w[5376];
    auto ax = w[5760].ReinterpretCast<BF>();
    auto lb = w[6000].ReinterpretCast<BF>(), hb = w[6048].ReinterpretCast<BF>();
    DataCopyPadExtParams<BF> pad{true, 0, uint8_t(16 - width), 0};
    DataCopyPadExtParams<float> fpad{true, 0, uint8_t(8 - width), 0};
    DataCopyExtParams half{1, uint32_t(2 * width), 0, 0, 0}, full{1, uint32_t(4 * width), 0, 0, 0};
    if (flags & 1)
      DataCopyPad(lb, log16[head], half, pad);
    else
      DataCopyPad(l, logs[head], full, fpad);
    if (flags & 2)
      DataCopyPad(hb, bias16[head], half, pad);
    else
      DataCopyPad(h, bias[head], full, fpad);
    DataCopyPad(ax, a[bos * sa + head],
                DataCopyExtParams{uint16_t(n), uint32_t(width * 2), uint32_t((sa - width) * 2), 0, 0}, pad);
    DataCopyPad(ax[128], b[bos * sb + head],
                DataCopyExtParams{uint16_t(n), uint32_t(width * 2), uint32_t((sb - width) * 2), 0, 0}, pad);
    Duplicate(w[4864], 1.f, 128);
    syncPipe();
    if (flags & 1) Cast(l, lb, RoundMode::CAST_NONE, 16);
    if (flags & 2) Cast(h, hb, RoundMode::CAST_NONE, 16);
    Cast(d, ax, RoundMode::CAST_NONE, 128);
    Cast(e, ax[128], RoundMode::CAST_NONE, 128);
    vectorFence();
    Exp(l, l, 16);
    Add(d, d, h, 16, 8, {1, 1, 1, 2, 2, 0});
    Muls(e, e, -1.f, 128);
    vectorFence();
    Muls(l, l, -1.f, 16);
    F clipped = w[4672];
    Mins(clipped, d, 20.f, 128);
    Exp(e, e, 128);
    vectorFence();
    Exp(clipped, clipped, 128);
    vectorFence();
    Adds(clipped, clipped, 1.f, 128);
    Adds(e, e, 1.f, 128);
    vectorFence();
    Ln(clipped, clipped, 128);
    Div(e, w[4864], e, 128);
    vectorFence();
    Max(d, d, clipped, 128);
    vectorFence();

    Mul(d, d, l, 16, 8, {1, 1, 1, 2, 2, 0});
    vectorFence();
    Exp(d, d, 128);
  }
  // One vector subblock updates two adjacent value heads. Their decay
  // and correction vectors differ, but all Gram coefficients are shared.
  // A 257-float replay record has 264 floats in UB before unpadded DMA.
  template <int Steps>
  AI void solve(GlobalTensor<BF> value, GlobalTensor<BF> out, G replay, G slot, int head, int width, int sub, int page,
                int64_t sr, int bos, int n) {
    // UB float offsets: K 0, Gram 1024, gates 5120/5376, P 6144,
    // V input 10240 (bf16), V 11264, output 13312 (bf16), records 14336.
    F w = work.Get<float>(), keys = w[0], gram = w[1024], p = w[6144];
    F d = w[5120], e = w[5376], v = w[11264], rec = w[14336];
    LocalTensor<BF> vb = w[10240].ReinterpretCast<BF>(), ob = w[13312].ReinterpretCast<BF>();

    if (!n || !width) return;
    int src = bos * layout.sv + head * 128;
    int dst = bos * so + head * 128;
    DataCopyParams store{uint16_t(n), uint16_t(width * 8), uint16_t((2 - width) * 8),
                         uint16_t((so - width * 128) / 16)};
    if (page <= 0 || page >= npages) {
      Duplicate(w[13312], 0.f, 1024);
      syncPipe();
      DataCopy(out[dst], ob, store);
      syncPipe();
      return;
    }
    DataCopy(keys, slot, 1024);
    DataCopy(gram, slot[TILE], 256);
    DataCopy(p, slot[TILE + 256 + sub * 2 * TILE], width * TILE);
    if (n < 8 || width == 1) {
      if (width == 1) Duplicate(p[TILE], 0.f, TILE);
      Duplicate(w[10240], 0.f, 1024);
      syncPipe();
    }
    DataCopy(vb, value[src],
             DataCopyParams{uint16_t(n), uint16_t(width * 8), uint16_t((layout.sv - width * 128) / 16),
                            uint16_t((2 - width) * 8)});
    syncPipe();
    Cast(v, vb, RoundMode::CAST_NONE, 2048);
#pragma unroll
    for (int t = 0; t < Steps; t++) {
      for (int h = 0; h < 2; h++) {
        F c = rec[(Steps * h + t) * 264];
        DataCopy(c[128], keys[t * 128], 128);
        c.SetValue(256, d.GetValue(t * 16 + h));
      }
    }
    vectorFence();
#pragma unroll
    for (int t = 0; t < Steps; t++) {
      F u = p[t * 128], y = p[1024 + t * 128], diff = rec[t * 264];
      F u1 = p[TILE + t * 128], y1 = p[TILE + 1024 + t * 128], diff1 = rec[(Steps + t) * 264];
#pragma unroll
      for (int i = 0; i < t; i++) {
        float a = d.GetValue(i * 16), a1 = d.GetValue(i * 16 + 1);
        float gk = gram.GetValue(16 * t + i), gq = gram.GetValue(16 * (t + 8) + i);
        Muls(u, u, a, 128);
        Muls(y, y, a, 128);
        Muls(u1, u1, a1, 128);
        Muls(y1, y1, a1, 128);
        vectorFence();
        Axpy(u, rec[i * 264], gk, 128);
        Axpy(y, rec[i * 264], gq, 128);
        Axpy(u1, rec[(Steps + i) * 264], gk, 128);
        Axpy(y1, rec[(Steps + i) * 264], gq, 128);
        vectorFence();
      }
      float decay = d.GetValue(t * 16), decay1 = d.GetValue(t * 16 + 1);
      Muls(u, u, decay, 128);
      Muls(y, y, decay, 128);
      Muls(u1, u1, decay1, 128);
      Muls(y1, y1, decay1, 128);
      vectorFence();
      Sub(diff, v[t * 256], u, 128);
      Sub(diff1, v[t * 256 + 128], u1, 128);
      vectorFence();
      Muls(diff, diff, e.GetValue(t * 16), 128);
      Muls(diff1, diff1, e.GetValue(t * 16 + 1), 128);
      vectorFence();
      float sq = gram.GetValue(16 * (8 + t) + t);
      Axpy(y, diff, sq, 128);
      Axpy(y1, diff1, sq, 128);
      vectorFence();
      Cast(ob[t * 256], y, RoundMode::CAST_RINT, 128);
      Cast(ob[t * 256 + 128], y1, RoundMode::CAST_RINT, 128);
    }
    syncPipe();
    DataCopy(out[dst], ob, store);
    int pitch = Steps * 257;
    auto target = replay[int64_t(page) * sr + head * pitch];
    if (n == Steps) {
      DataCopyPad(target, rec, DataCopyExtParams{uint16_t(width * Steps), 257 * 4, 0, 0, 0});
    } else {
      DataCopyPad(target, rec, DataCopyExtParams{uint16_t(n), 257 * 4, 0, 0, 0});
      if (width == 2) DataCopyPad(target[pitch], rec[Steps * 264], DataCopyExtParams{uint16_t(n), 257 * 4, 0, 0, 0});
    }
    syncPipe();
  }
  AI void Run(GlobalTensor<BF> query, GlobalTensor<BF> key, GlobalTensor<BF> value, GlobalTensor<BF> a,
              GlobalTensor<BF> b, G logs, G bias, GlobalTensor<BF> out, G replay, G scratch,
              GlobalTensor<int32_t> pages, int tasks, int64_t sr, int blocks) {
    // Pack g+1 before waiting for g. Flag pairs 2/3 and 4/5 are reused
    // only after their previous projection has been consumed.
    int sub = GetSubBlockIdx(), core = GetBlockIdx() / 2;
    if (core < tasks) pack(query, key, scratch, pages, core, sub, 0);
    int parity = 0;
    for (int g = core; g < tasks; g += blocks) {
      int next = g + blocks;
      if (next < tasks) pack(query, key, scratch, pages, next, sub, 1 - parity);
      Job job = layout.job(g);
      int head = job.head + sub * 2;
      int width = job.count - sub * 2;
      width = width < 0 ? 0 : (width > 2 ? 2 : width);
      int bos = starts.GetValue(job.row), n = count(job.row, bos);
      int page = pages.GetValue(job.row * si);
      if (n && width && page > 0 && page < npages) gate(a, b, logs, bias, bos, n, head, width);
      if (parity == 0)
        CrossCoreWaitFlag(3);
      else
        CrossCoreWaitFlag(5);
      G slot = scratch[layout.slot(g)];
      switch (layout.window) {
        case 2:
          solve<2>(value, out, replay, slot, head, width, sub, page, sr, bos, n);
          break;
        case 3:
          solve<3>(value, out, replay, slot, head, width, sub, page, sr, bos, n);
          break;
        case 4:
          solve<4>(value, out, replay, slot, head, width, sub, page, sr, bos, n);
          break;
        case 5:
          solve<5>(value, out, replay, slot, head, width, sub, page, sr, bos, n);
          break;
        case 6:
          solve<6>(value, out, replay, slot, head, width, sub, page, sr, bos, n);
          break;
        case 7:
          solve<7>(value, out, replay, slot, head, width, sub, page, sr, bos, n);
          break;
        case 8:
          solve<8>(value, out, replay, slot, head, width, sub, page, sr, bos, n);
          break;
      }
      parity = 1 - parity;
    }
  }
};

}  // namespace gdn_verify
}  // namespace vllm_ascend

using namespace vllm_ascend::gdn_verify;
extern "C" __global__ __aicore__ void gdn_verify_ac(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR a, GM_ADDR b, GM_ADDR logs,
                                                    GM_ADDR bias, GM_ADDR state, GM_ADDR pages, GM_ADDR out,
                                                    GM_ADDR replay, GM_ADDR scratch, int rows, int64_t ss, int64_t sr,
                                                    int blocks, GM_ADDR starts, int si, int sa, int sb, int so, int nt,
                                                    int npages, int flags, int hk, int hv, int window, int sq, int sv) {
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
  int ratio = hv / hk;
  VerifyLayout layout{hk, hv, ratio, (ratio + 3) / 4, window, blocks, sq, sv};
  int tasks = rows * hk * layout.chunks;
  if ASCEND_IS_AIC {
    Project cube;
    cube.layout = layout;
    cube.Init(pipe);
    cube.Run(s, ws, ids, tasks, ss, blocks, si, npages, flags);
  }
  if ASCEND_IS_AIV {
    VectorPart vec;
    vec.layout = layout;
    vec.ss = ss;
    vec.state16.SetGlobalBuffer((__gm__ BF*)state);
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
    vec.Run(query, key, value, aa, bb, lg, dt, o, r, ws, ids, tasks, sr, blocks);
  }
}
namespace vllm_ascend {
namespace gdn_verify {
void gdn_recoverssm_verify_launch(void* stream, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* a, uint8_t* b,
                                  uint8_t* logs, uint8_t* bias, uint8_t* state, uint8_t* pages, uint8_t* out,
                                  uint8_t* replay, uint8_t* scratch, int rows, int64_t ss, int64_t sr, int blocks,
                                  uint8_t* starts, int si, int sa, int sb, int so, int nt, int npages, int flags,
                                  int hk, int hv, int window, int sq, int sv) {
  gdn_verify_ac<<<blocks, nullptr, stream>>>(q, k, v, a, b, logs, bias, state, pages, out, replay, scratch, rows, ss,
                                             sr, blocks, starts, si, sa, sb, so, nt, npages, flags, hk, hv, window, sq,
                                             sv);
}

}  // namespace gdn_verify
}  // namespace vllm_ascend
