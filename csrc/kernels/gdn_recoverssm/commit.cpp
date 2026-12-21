// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// A3 RecoverSSM: one AIV launch covers a whole group of layers.
// The entry point consumes device metadata. Each task owns both page writes
// for one [layer,row,head,V tile]. Source and destination may alias within a row.
#include "kernel_operator.h"
using namespace AscendC;
namespace vllm_ascend {
namespace gdn_commit {
using F = LocalTensor<float>;
using G = GlobalTensor<float>;
using I = GlobalTensor<int32_t>;
using P = GlobalTensor<int64_t>;
#define AI __aicore__ inline
constexpr int V = 64, W = 128, N = V * W, R = 8, RR = 264;
constexpr int TILES = 128 / V;
constexpr int REC = R * RR;
constexpr int BC = V * 8;
AI void vf() { PipeBarrier<PIPE_V>(); }
AI void fence() { PipeBarrier<PIPE_ALL>(); }

struct Update {
  int heads, window, bf16;
  using B = GlobalTensor<bfloat16_t>;
  struct Page {
    G fp;
    B bf;
  };
  TBuf<TPosition::VECCALC> bytes;
  AI void init(TPipe& pipe) { pipe.InitBuffer(bytes, (4 * N + 2 * REC + R * BC + R * 128 + N / 2) * 4); }
  AI void apply(F state, F rec, F scale, F bc, F acc, F temp, Page out, int len, bool last) {
    // Reverse suffix products match the original FP32 replay order.
    // The source tile must survive until both checkpoints are formed.
    float d = 1.f;
    Duplicate(acc, 0.f, N);
#pragma unroll 8
    for (int step = R - 1; step >= 0; --step) {
      if (step < len) {
        Muls(scale[step * 128], rec[step * RR + 128], d, 128);
        d *= rec.GetValue(step * RR + 256);
      }
    }
    vf();
    // Each row broadcasts one correction over the two 64-key halves.
    BinaryRepeatParams md{1, 0, 1, 16, 1, 0};
#pragma unroll 8
    for (int step = R - 1; step >= 0; --step) {
      if (step < len) {
        MulAddDst(acc, bc[step * BC], scale[step * 128], 64, V, md);
        MulAddDst(acc[64], bc[step * BC], scale[step * 128 + 64], 64, V, md);
        vf();
      }
    }
    if (last) {
      Muls(state, state, d, N);
      vf();
      Add(acc, acc, state, N);
    } else {
      for (int j = 0; j < N; j += 2048) {
        Muls(temp, state[j], d, 2048);
        vf();
        Add(acc[j], acc[j], temp, 2048);
        vf();
      }
    }
    fence();
    if (bf16) {
      auto rounded = temp.ReinterpretCast<bfloat16_t>();
      Cast(rounded, acc, RoundMode::CAST_RINT, N);
      fence();
      DataCopy(out.bf, rounded, N);
      fence();  // The next boundary calculation can reuse temp.
    } else {
      DataCopy(out.fp, acc, N);
      if (!last) fence();
    }
  }
  struct Task {
    Page state, edge;
    int len, n;
    bool extra;
  };
  AI Task fetch(int i, P states, P sstrides, P records, P rstrides, I src, I counts, I dst, I boundary, I prefixes,
                int layers, int si, int pages, F buf, F rec) {
    Task task;
    task.len = 0;
    task.n = 0;
    task.extra = false;
    int tile = i % TILES, head = i / TILES % heads, layer = i / (TILES * heads) % layers;
    int row = i / (TILES * heads * layers);
    int len = counts.GetValue(row), page = src.GetValue(row * si), dest = dst.GetValue(row);
    if (len <= 0 || len > window || page <= 0 || dest <= 0 || page >= pages || dest >= pages) return task;
    int bound = boundary.GetValue(row), n = prefixes.GetValue(row);
    int64_t ss = sstrides.GetValue(layer), rs = rstrides.GetValue(layer);
    G r;
    r.SetGlobalBuffer((__gm__ float*)records.GetValue(layer));
    int h = head * 16384 + tile * N;
    // Only the accepted prefix is initialized. Pad its records to 264 floats in UB.
    DataCopyPad(rec, r[page * rs + head * window * 257], DataCopyExtParams{uint16_t(len), 257 * 4, 0, 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
    task.extra = bound > 0 && bound < pages && !(bound == dest && n == len);
    if (bf16) {
      B s;
      s.SetGlobalBuffer((__gm__ bfloat16_t*)states.GetValue(layer));
      DataCopy(buf.ReinterpretCast<bfloat16_t>(), s[page * ss + h], N);
      task.state.bf = s[dest * ss + h];
      if (task.extra) task.edge.bf = s[bound * ss + h];
    } else {
      G s;
      s.SetGlobalBuffer((__gm__ float*)states.GetValue(layer));
      DataCopy(buf, s[page * ss + h], N);
      task.state.fp = s[dest * ss + h];
      if (task.extra) task.edge.fp = s[bound * ss + h];
    }
    task.n = n < len ? n : len;
    task.len = len;
    return task;
  }
  AI void run(P states, P sstrides, P records, P rstrides, I src, I counts, I dst, I boundary, I prefixes, int batch,
              int layers, int si, int pages) {
    F w = bytes.Get<float>(), temp = w[4 * N + 2 * REC + R * BC + R * 128];
    F bc = w[4 * N + 2 * REC], scale = w[4 * N + 2 * REC + R * BC];
    int end = batch * layers * heads * TILES, step = GetBlockNum(), i = GetBlockIdx(), idx = 0;
    if (i >= end) return;
    Task task = fetch(i, states, sstrides, records, rstrides, src, counts, dst, boundary, prefixes, layers, si, pages,
                      w, w[4 * N]);
    // Ping-pong: prefetch the next tile before compute. The full fence
    // before a store also drains the previous store and the prefetch.
    for (; i < end; i += step) {
      if (i == int(GetBlockIdx())) fence();
      Task next;
      if (i + step < end)
        next = fetch(i + step, states, sstrides, records, rstrides, src, counts, dst, boundary, prefixes, layers, si,
                     pages, w[(1 - idx) * N], w[4 * N + (1 - idx) * REC]);
      if (task.len > 0) {
        F state = w[idx * N], acc = w[(2 + idx) * N], rec = w[4 * N + idx * REC];
#pragma unroll 8
        for (int t = 0; t < R; t++)
          if (t < task.len) Brcb(bc[t * BC], rec[t * RR + (i % TILES) * V], V / 8, {1, 8});
        vf();
        if (bf16) {
          // Expand into the other tile and recycle the source as FP32 accumulator.
          Cast(acc, state.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, N);
          vf();
          F input = state;
          state = acc;
          acc = input;
        }
        if (task.extra) apply(state, rec, scale, bc, acc, temp, task.edge, task.n, false);
        apply(state, rec, scale, bc, acc, temp, task.state, task.len, true);
      } else
        fence();
      if (i + step < end) task = next;
      idx = 1 - idx;
    }
    fence();
  }
};

}  // namespace gdn_commit
}  // namespace vllm_ascend

using namespace vllm_ascend::gdn_commit;
extern "C" __global__ __aicore__ void ac_commit(GM_ADDR states, GM_ADDR ss, GM_ADDR records, GM_ADDR rs, GM_ADDR src,
                                                GM_ADDR counts, GM_ADDR dst, GM_ADDR boundary, GM_ADDR prefixes,
                                                int batch, int layers, int si, int pages, int heads, int window,
                                                int bf16) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  P s, x, r, y;
  I from, len, to, edge, pre;
  s.SetGlobalBuffer((__gm__ int64_t*)states);
  x.SetGlobalBuffer((__gm__ int64_t*)ss);
  r.SetGlobalBuffer((__gm__ int64_t*)records);
  y.SetGlobalBuffer((__gm__ int64_t*)rs);
  from.SetGlobalBuffer((__gm__ int32_t*)src);
  len.SetGlobalBuffer((__gm__ int32_t*)counts);
  to.SetGlobalBuffer((__gm__ int32_t*)dst);
  edge.SetGlobalBuffer((__gm__ int32_t*)boundary);
  pre.SetGlobalBuffer((__gm__ int32_t*)prefixes);
  Update op;
  op.heads = heads;
  op.window = window;
  op.bf16 = bf16;
  op.init(pipe);
  op.run(s, x, r, y, from, len, to, edge, pre, batch, layers, si, pages);
}
namespace vllm_ascend {
namespace gdn_commit {
void gdn_recoverssm_commit_launch(void* stream, uint8_t* states, uint8_t* ss, uint8_t* records, uint8_t* rs,
                                  uint8_t* src, uint8_t* counts, uint8_t* dst, uint8_t* boundary, uint8_t* prefixes,
                                  int batch, int layers, int si, int pages, int heads, int window, int bf16) {
  ac_commit<<<40, nullptr, stream>>>(states, ss, records, rs, src, counts, dst, boundary, prefixes, batch, layers, si,
                                     pages, heads, window, bf16);
}

}  // namespace gdn_commit
}  // namespace vllm_ascend
