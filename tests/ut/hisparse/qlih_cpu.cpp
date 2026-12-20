// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
// Exercise the request reader and FE commit with vLLM's extra scratch row.
#include <cassert>
#include <vector>

#include "hisparse_find_evict/op_kernel_aicpu/hisparse_find_evict.h"

#define __aicore__
#define __gm__
#include "hisparse_fused_quant_lightning_indexer_hit/op_kernel/qlih_schedule.h"
#undef __gm__
#undef __aicore__

int main() {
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
  fe::Batch batch{1,          4,          512,     256,     fe::kFull, snapshot, nullptr,    used,
                  src.data(), dst.data(), &copies, forward, reverse,   state,    candidates, counts};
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
