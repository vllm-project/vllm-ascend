// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include <stdint.h>

namespace GdnReplay {
constexpr uint32_t DIM = 128;
constexpr uint32_t RANK = 4;
constexpr uint32_t WINDOW = 16;
constexpr uint32_t BLOCK = 32;
constexpr uint32_t VECTOR_BYTES = DIM * sizeof(float);
constexpr uint32_t FACTOR_BYTES = DIM * RANK * sizeof(uint16_t);
constexpr uint32_t CODE_BYTES = DIM * DIM;

// Byte offsets in the K64 page layout. The physical page stride includes
// KV manager padding and may be much larger than this packed payload.
struct Page {
    uint32_t smooth, scale, left, right, d, k, g, cursor;

    static constexpr Page Make(uint32_t hk, uint32_t hv)
    {
        Page p{};
        p.smooth = hv * CODE_BYTES;
        p.scale = p.smooth + hv * VECTOR_BYTES;
        p.left = p.scale + hv * VECTOR_BYTES * 2;
        p.right = p.left + hv * FACTOR_BYTES;
        p.d = p.right + hv * FACTOR_BYTES;
        p.k = p.d + hv * WINDOW * VECTOR_BYTES;
        p.g = p.k + hk * WINDOW * VECTOR_BYTES;
        p.cursor = p.g + hv * WINDOW * sizeof(float);
        return p;
    }
};

// In split mode only the cursor remains in the checkpoint. MRV2 maps
// batch rows to stable zero-based request slots, independently of page IDs.
struct Ring {
    uintptr_t data, ids;
    uint32_t stride, slots;
};

struct Tiling {
    Page page;
    int64_t pageStride, qStride, kStride, vStride; // bytes
    uint32_t pages, rows, heads, group, blockSize, cores;
    Ring ring;
    uintptr_t codes = 0, scales = 0; // Two INT8 pairs per 64-wide block.
};

// The launch descriptor is copied into the graph. Metadata values remain
// device-resident and may change on every replay, independently per layer.
constexpr uint32_t SNAPSHOT_LAYERS = 32;
struct SnapshotLayer {
    uintptr_t pool, ids, lengths;
    int64_t stride;
    uint32_t pages, cursor;
};
struct SnapshotGroup {
    SnapshotLayer layers[SNAPSHOT_LAYERS];
    uintptr_t positions;
    uint32_t rows, depth;
};
void LaunchSnapshots(void *stream, SnapshotGroup t);

struct Inputs {
    uint8_t *pool, *ids, *lengths, *positions;
    uint8_t *q, *k, *v, *gate, *beta, *logA, *bias;
    uint8_t *out, *due;
};

void Launch(void *stream, Inputs x, Tiling t, bool snapshot, bool raw);

constexpr unsigned MAX_LAYERS = 8;
struct Layer {
    uintptr_t pool, ids, mask, basis;
    int64_t stride;
    uint32_t pages;
    Ring ring;
};

// Passed by value with the kernel launch. No pinned pointer table or device allocation.
struct Checkpoint {
    Layer layers[MAX_LAYERS];
    uintptr_t rows;
    Page page;
    uint32_t count, tasks, heads, group, depth, cores;
};
void LaunchCheckpoint(void *stream, Checkpoint t, bool knownDue);

struct Prefill {
    Page page;
    uintptr_t pool, ids, basis, workspace;
    int64_t stride;
    uint32_t pages, HV, HK, T, seqNum, coreNum;
    float scale;
    // One half-state per AIC, plus one temporary residual and
    // column sums per live K64 head until its two siblings finish.
    static constexpr uint32_t HALF_STATE = DIM * DIM / 2;
    static constexpr uint32_t TAIL = DIM * DIM + DIM;
    static constexpr uint32_t B = 1, hasInitial = 1, initialFp32 = 1, finalFp32 = 1;
    static constexpr uint32_t stateVFirst = 1, allowNegEigval = 0;
};

struct FLAInputs {
    uintptr_t q, k, v, g, beta, initial, cu, out;
};
void LaunchPrefill(void *stream, FLAInputs inputs, Prefill t);
} // namespace GdnReplay
