// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
// Exercise the request reader and FE commit with vLLM's extra scratch row.
#include <cassert>
#include <vector>

#include "hisparse_find_evict/op_kernel_aicpu/hisparse_find_evict.h"

#define __aicore__
#define __gm__
#include "hisparse_fused_quant_lightning_indexer_hit/op_kernel/arch22/qlih_workspace.h"
#include "hisparse_fused_quant_lightning_indexer_hit/op_kernel/qlih_schedule.h"
#define __ubuf__
#include "hisparse_fused_quant_lightning_indexer_hit/op_kernel/qlih_arch22_plan.h"
#undef __ubuf__
#undef __gm__
#undef __aicore__

// Two overlapping routes, one all-hit route and an independent miss.
// The FE list includes a hit on a different route and a duplicate slot.
static void TestArch22Merge() {
  using namespace qlih22;
  std::vector<int32_t> src(kUnion, -1), slots(kUnion, -1), ids(kUnion), dest(kUnion);
  src[0] = 100;
  src[1] = src[kTop] = 300;
  src[kTop + 1] = 500;
  src[3 * kTop] = 200;
  slots[2 * kTop] = 3;
  slots[2 * kTop + 1] = 7;
  uint32_t used[2]{}, previous[2]{0xFFFFFFFFu, 0xFFFFFFFEu};
  int32_t candidates[] = {3, 5, 5, 7, 63};
  Merge merge{src.data(), slots.data(), ids.data(), dest.data(), used, previous,
              candidates, {2, 2, 0, 1}, 4,          64,          5,    61};
  assert(merge.MarkHits(64));
  int n = merge.MergePrefixes(512);
  assert(n == 4 && ids[0] == 100 && ids[1] == 200 && ids[2] == 300 && ids[3] == 500);
  assert(merge.AssignSteady(n));
  merge.ResolveRanks();
  assert(slots[0] == 5 && slots[3 * kTop] == 63);
  assert(slots[1] == 32 && slots[kTop] == 32 && slots[kTop + 1] == 61);
  assert(slots[2 * kTop] == 3 && slots[2 * kTop + 1] == 7);
  assert(used[0] == 0xA8u && used[1] == 0xA0000001u);
  src[1] = 99;
  assert(merge.MergePrefixes(512) == -1);
}

int main() {
  TestArch22Merge();
  // DMA updates to the final count must never share a line with scalar length reads.
  for (uint64_t rows : {1, 2, 3, 4, 5, 24}) {
    using namespace MtpC8Workspace;
    const auto counts = RouteCountOffset(24, 32, 1);
    const auto last = counts + rows * ROUTE_COUNT_STRIDE * sizeof(int32_t) - 1;
    const auto lengths = counts + RouteCountBytes(rows);
    assert(last / 128 < lengths / 128);
  }
  namespace fe = hisparse::fe;
  QlihTilingData t{};
  t.poolSize = 4;
  t.poolEpochs = 1;
  t.totalQueryRows = 5;
  t.sourceCapacity = 512;
  const int ends[] = {4, 5};
  const int lengths[] = {256, 128};
  const int rows[] = {2, 3};
  const int reset[] = {1, 0};
  int epochs[] = {7, 8, 9, -1};

  qlih::Request req{};
  assert(!req.Read(1, t, ends, lengths, rows, reset, epochs));
  assert(req.Read(0, t, ends, lengths, rows, reset, epochs));
  assert(req.epoch == 9 && req.q == 4);

  int snapshot[] = {fe::kFill, 2, int(req.epoch), 4, 256, 256, 0, 128};
  int forward[4 * 512]{}, reverse[4 * 256]{}, state[4 * fe::kStateWidth]{};
  int used[4 * 8]{}, counts[4]{}, candidates[4 * fe::kCandidates]{};
  int copies = 128;
  std::vector<int> src(fe::kPlan), dst(fe::kPlan);
  for (int i = 0; i < copies; ++i) src[i] = dst[i] = i;
  fe::Batch batch{1,          4,       512,     256,     snapshot, nullptr,    used,  src.data(),
                  dst.data(), &copies, forward, reverse, state,    candidates, counts};
  fe::ProcessRow(batch, 0);
  assert(state[8] == 9 && state[9] == 1 && state[10] == 128);
  assert(forward[2 * 512 + 127] == 127 && reverse[2 * 256 + 127] == 127);
  assert(forward[2 * 512 + 128] == fe::kNotCached && forward[127] == 0);

  // Admission reuses the same physical pages. A stale append must fail, and
  // a first fill at the new epoch must drop the old request's forward map.
  epochs[2]++;
  assert(req.Read(0, t, ends, lengths, rows, reset, epochs));
  snapshot[2] = int(req.epoch);
  snapshot[0] = fe::kAppend;
  copies = 0;
  fe::ProcessRow(batch, 0);
  assert(state[9] < 0);
  snapshot[0] = fe::kFill;
  copies = 128;
  for (int i = 0; i < copies; ++i) src[i] = 128 + i;
  fe::ProcessRow(batch, 0);
  assert(state[8] == 10 && state[9] == 1);
  assert(forward[2 * 512 + 127] == fe::kNotCached && reverse[2 * 256 + 127] == 255);

  t.poolEpochs = 0;
  assert(req.Read(0, t, ends, lengths, rows, reset, epochs) && req.epoch == 7);
}
