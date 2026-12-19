// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// FlashInfer Ascend A3 paged V6 wire layout (mode 12, PA_NZ, D256, one KV head).
// No STL or allocations on device. Use the quantizer's UB before its first tile.
namespace qfa {
struct Plan {
  uint32_t unit, r1, r2, scratch, m, cores, groups, vectors, partials, columns, rows;
  uint32_t blocks[256], panels[256];
  uint32_t bn[48], gs[48], end[48], g0[48], s0[48], g1[48], s1[48];
  uint32_t fdB[48], fdG[48], splits[48], prefix[48], items[48], last[48];
  uint32_t endGroup[96], endItem[96], lse, major, heads;
};
struct Packet {
  uint32_t magic, version, mode, mask, layout, batch, heads, kvHeads, dim, maxQ, maxKv, words;
  uint32_t index[3], actualQ, actualKv, reserved[15];
  uint32_t cap, partialCap;
  Plan plan;
};
static_assert(sizeof(Packet) == (32 + 1344) * 4);
struct Scratch {
  Packet packet;
  uint32_t cu[264], kv[256], request[257], work[257], demand[49];
};
__aicore__ inline uint32_t lesser(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t ceilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// Decode has at most one live Q per request. Skip padded entries in the task
// stream, retaining their physical indices in the V6 core boundaries.
__aicore__ inline uint32_t workAt(__ubuf__ Scratch* s, uint32_t t, uint32_t blocks) {
  uint32_t b = t / blocks;
  if (t % blocks == 0) return s->work[b];
  return s->work[b] + (t % blocks) * s->packet.plan.panels[s->request[b]];
}

__aicore__ inline void reduceGroups(__ubuf__ Plan* p) {
  uint32_t load = 0, items = 0;
  for (uint32_t g = 0; g < p->groups; ++g) {
    load += p->items[g] * p->splits[g];
    items += p->items[g];
  }
  uint32_t available = lesser(items, 2 * p->cores), used = 0, v = 0;
  for (uint32_t g = 0; g < p->groups; ++g) {
    uint32_t weight = p->splits[g];
    for (uint32_t i = 0; i < p->items[g]; ++i) {
      // Compare against half an item without device floating point.
      if ((2 * used + weight) * (available - v) > 2 * load) {
        load -= used;
        used = 0;
        ++v;
      }
      used += weight;
      p->endGroup[v] = g;
      p->endItem[v] = i;
    }
  }
  p->vectors = p->groups ? v + 1 : 0;
}

__aicore__ inline void decode(__ubuf__ Scratch* s, uint32_t aic) {
  auto h = &s->packet;
  auto p = &h->plan;
  const uint32_t heads = h->heads, panels = ceilDiv(h->maxKv, 512);
  const bool wide = heads == 128 && h->batch == 1 && panels >= 8;
  const uint32_t m = heads <= 16 ? 16 : heads <= 32 ? 32 : heads <= 64 || wide ? 64 : 128;
  const uint32_t blocks = ceilDiv(heads, m), limit = m == 128 ? 16 : 32;
  const bool compact = m == 128 && panels > limit;
  uint32_t parts = panels < 8 ? 1 : lesser(limit, panels / (compact || wide ? 3 : 2));
  const uint32_t tasks = blocks * h->batch;
  const uint32_t cap = lesser(aic, tasks * parts);
  h->cap = cap;
  h->partialCap = 2 * cap;
  p->unit = 512;
  p->r1 = m > 16 && m < 128 ? 16 : 8;
  p->r2 = 8;
  p->m = m;
  p->heads = p->columns = 1;
  p->rows = !compact && tasks < aic && panels >= 8 ? 8 : 16;
  uint32_t live = 0, longest = 0, work = 0;
  for (uint32_t b = 0; b < h->batch; ++b) {
    uint32_t n = ceilDiv(s->kv[b], 512);
    p->panels[b] = n;
    if (s->cu[b + 1] == s->cu[b]) continue;
    p->blocks[b] = blocks;
    s->request[live] = b;
    s->work[live++] = work;
    work += blocks * n;
    if (n > longest) longest = n;
  }
  s->request[live] = h->batch;
  s->work[live] = work;
  const uint32_t count = live * blocks;
  const bool split = cap > 1 && longest >= 8 && ceilDiv(count, cap) * longest >= ceilDiv(work, cap) + 3;
  const bool stream = split && count > 1 && (cap < 2 * count || (m == 128 && longest > limit && count > 2));
  uint32_t cores = lesser(count, cap);
  if (stream) {
    cores = lesser(cap, work / ceilDiv(longest, limit - 1));
  } else if (split) {
    const uint32_t divisor = count == 1 || (count == 2 && longest == 14 && work == 28) ||
                             (m == 128 && longest > limit) ? 2 : 3;
    s->demand[0] = 0;
    for (uint32_t t = 0; t < count; ++t) {
      uint32_t n = p->panels[s->request[t / blocks]];
      s->demand[t + 1] = s->demand[t] + (n < 8 ? 0 : lesser(limit, n / divisor) - 1);
    }
    uint32_t total = s->demand[count], extra = lesser(cap - count, total);
    cores = 0;
    for (uint32_t t = 0; t < count; ++t) {
      uint32_t add = !total ? 0 : work == count * longest ? extra / count :
                     s->demand[t + 1] * extra / total - s->demand[t] * extra / total;
      for (uint32_t j = 1; j <= add; ++j) {
        p->bn[cores] = s->request[t / blocks];
        p->gs[cores] = t % blocks;
        p->end[cores++] = j * p->panels[s->request[t / blocks]] / (add + 1);
      }
      p->bn[cores] = s->request[(t + 1) / blocks];
      p->gs[cores++] = (t + 1) % blocks;
    }
  }
  // Stream boundaries are exact panel cuts. Whole-task cuts choose the
  // nearest admissible request boundary, breaking ties toward the earlier one.
  if (!split || stream) {
    uint32_t t = 0;
    for (uint32_t c = 0; c < cores; ++c) {
      if (stream) {
        uint32_t target = work * (c + 1) / cores;
        while (t < count && workAt(s, t + 1, blocks) <= target) ++t;
        p->end[c] = target - workAt(s, t, blocks);
      } else {
        uint32_t left = cores - c, start = workAt(s, t, blocks);
        uint32_t target = start + (work - start) / left;
        ++t;
        while (t < count - (left - 1) && workAt(s, t, blocks) + workAt(s, t + 1, blocks) < 2 * target) ++t;
      }
      p->bn[c] = s->request[t / blocks];
      p->gs[c] = t % blocks;
    }
  }
  p->cores = cores;
  for (uint32_t c = 0; c < 48; ++c) p->g0[c] = p->g1[c] = ~0U;
  for (uint32_t c = cores; c < cap; ++c) p->bn[c] = h->batch;
  // Each run of cuts inside one task defines a reduction across adjacent cores.
  for (uint32_t c = 0; c < cores; ++c) {
    if (!p->end[c]) continue;
    uint32_t first = c, g = p->groups++;
    uint32_t b = p->bn[c], gs = p->gs[c];
    while (p->end[c] && p->bn[c] == b && p->gs[c] == gs) ++c;
    p->fdB[g] = b;
    p->fdG[g] = gs;
    p->prefix[g] = p->partials;
    p->splits[g] = c - first + 1;
    uint32_t rows = lesser(m, heads - gs * m);
    p->items[g] = ceilDiv(rows, p->rows);
    p->last[g] = (rows - 1) % p->rows + 1;
    for (uint32_t k = first; k <= c; ++k) {
      if (p->g0[k] == ~0U) {
        p->g0[k] = g;
        p->s0[k] = p->partials++;
      } else {
        p->g1[k] = g;
        p->s1[k] = p->partials++;
      }
    }
    --c;
  }
  reduceGroups(p);
}

// Inputs are copied into cu/kv before this call. Packet must be zeroed.
// Invalid bounds leave magic zero, so the consumer fails its V6 header check.
__aicore__ inline bool prepare(__ubuf__ Scratch* s, uint32_t tokens, uint32_t heads, uint32_t batch,
                              uint32_t maxQ, uint32_t maxKv, uint32_t aic) {
  auto h = &s->packet;
  h->version = 6;
  h->mode = 12;
  h->mask = maxQ == 1 ? 0 : 3;
  h->layout = 2;
  h->batch = batch;
  h->heads = heads;
  h->kvHeads = 1;
  h->dim = 256;
  h->maxQ = maxQ;
  h->maxKv = maxKv;
  h->words = sizeof(Plan) / 4 + 2;
  if (static_cast<int32_t>(s->cu[0]) > 0) return false;
  s->cu[0] = 0;
  for (uint32_t b = 0; b < batch; ++b) {
    int32_t raw = static_cast<int32_t>(s->cu[b + 1]);
    uint32_t end = raw < 0 ? 0 : lesser(raw, tokens);
    if (end < s->cu[b]) end = s->cu[b];
    uint32_t q = end - s->cu[b];
    uint32_t kv = static_cast<int32_t>(s->kv[b]) < 1 ? 1 : s->kv[b];
    if (q > maxQ || kv > maxKv) return false;
    s->cu[b + 1] = end;
    s->kv[b] = kv;
    if (q > h->actualQ) h->actualQ = q;
    if (kv > h->actualKv) h->actualKv = kv;
  }
  if (!s->cu[batch] || (maxQ >= 32 && s->cu[batch] != tokens)) return false;
  if (maxQ == 1) decode(s, aic);
  h->magic = 0x51464136U;
  return true;
}
}  // namespace qfa
