// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "qsfa_a5_bsnd_service_cube.h"

namespace qsfa_a5_bsnd {
// A 64-column BF16 panel occupies 16 KiB of L0B. Four panels fit, so MTE1 can
// queue three loads ahead of the Cube. Keep the query resident in L0A for the row.
constexpr int PrefillPanel = 64;
constexpr int PrefillBanks = 4;
constexpr int PrefillBankBytes = KTile * PrefillPanel * sizeof(BF);
static_assert(PrefillBanks * PrefillBankBytes == 64 * 1024);

__aicore__ inline int PrefillBankLock(int bank) {
    // IDs 2, 3 and 4 protect the two accumulators and the probability operand.
    return bank < 2 ? bank : bank + 4;
}

__aicore__ inline void LoadPrefillQuery(GlobalTensor<BF> gm, int row) {
    auto l1 = Local<BF, TPosition::A1>(QL1, Heads * KeyDim);
    CopyToL1Nd2Nz(l1, gm[static_cast<int64_t>(row) * Heads * KeyDim], Heads, KeyDim, KeyDim);
    Fence<HardEvent::MTE2_MTE1>(0);
    fa_base_matmul::MMParam shape{Heads, KTile, KeyDim, false, true};
#pragma unroll
    for (int panel = 0; panel < KeyDim / PrefillPanel; ++panel) {
        const int offset = panel * Heads * PrefillPanel;
        auto a = Local<BF, TPosition::A2>(offset * sizeof(BF), Heads * PrefillPanel);
        fa_base_matmul::LoadDataToL0A(a, l1, shape, offset, PrefillPanel, Heads);
    }
}

template <bool QK>
__aicore__ inline void LoadPrefillPanel(int panel, int tile, LocalTensor<BF> kv, LocalTensor<BF> probL0,
                                        const fa_base_matmul::MMParam &shape) {
    const int bank = panel % PrefillBanks;
    const int lock = PrefillBankLock(bank);
    Acquire<PIPE_MTE1>(lock);
    if (!QK && panel == 0) {
        auto prob = Local<BF, TPosition::A1>(PL1 + (tile & 1) * Heads * KTile * sizeof(BF), Heads * KTile);
        Acquire<PIPE_MTE1>(4);
        fa_base_matmul::LoadDataToL0A(probL0, prob, shape, 0, KTile, Heads);
        Release<PIPE_MTE1>(4);
        Send<PIPE_MTE1>(ProbSlot + (tile & 1));
    }
    auto b = Local<BF, TPosition::B2>(bank * PrefillBankBytes, KTile * PrefillPanel);
    fa_base_matmul::LoadDataToL0B(b, kv, shape, panel * KTile * PrefillPanel, QK ? PrefillPanel : KTile,
                                  QK ? KTile : PrefillPanel);
    if (!QK && panel + 1 == ValueDim / PrefillPanel) {
        Send<PIPE_MTE1>(KvSlot + tile % 3);
    }
    Release<PIPE_MTE1>(lock);
}

template <bool QK>
__aicore__ inline void ComputePrefillTile(int tile) {
    constexpr int panels = (QK ? KeyDim : ValueDim) / PrefillPanel;
    constexpr int lead = PrefillBanks - 1;
    auto kv = Local<BF, TPosition::A1>((tile % 3) * KvBytes, KTile * KeyDim);
    auto prob = Local<BF, TPosition::A2>(PL0A, Heads * KTile);
    fa_base_matmul::MMParam shape{Heads, QK ? KTile : ValueDim, QK ? KeyDim : KTile, false, QK};
    auto c = Local<float, TPosition::CO1>(QK ? 0 : Heads * KTile * sizeof(float), Heads * (QK ? KTile : ValueDim));
    Receive<PIPE_MTE1>(QK ? KvSlot + tile % 3 : ProbSlot + (tile & 1));
    Acquire<PIPE_M>(QK ? 2 : 3);
#pragma unroll
    for (int panel = 0; panel < lead; ++panel) {
        LoadPrefillPanel<QK>(panel, tile, kv, prob, shape);
    }
#pragma unroll
    for (int panel = 0; panel < panels; ++panel) {
        if (panel + lead < panels) LoadPrefillPanel<QK>(panel + lead, tile, kv, prob, shape);
        const int bank = panel % PrefillBanks;
        const int lock = PrefillBankLock(bank);
        Acquire<PIPE_M>(lock);
        if (!QK && panel == 0) Acquire<PIPE_M>(4);
        auto b = Local<BF, TPosition::B2>(bank * PrefillBankBytes, KTile * PrefillPanel);
        auto a = QK ? Local<BF, TPosition::A2>(panel * Heads * PrefillPanel * sizeof(BF), Heads * PrefillPanel) : prob;
        auto dst = QK ? c : c[panel * Heads * PrefillPanel];
        MmadParams mm{};
        mm.m = Heads;
        mm.n = QK ? KTile : PrefillPanel;
        mm.k = QK ? PrefillPanel : KTile;
        mm.cmatrixInitVal = !QK || panel == 0;
        Mmad(dst, a, b, mm);
        Release<PIPE_M>(lock);
        if (!QK && panel + 1 == panels) Release<PIPE_M>(4);
    }
    Release<PIPE_M>(QK ? 2 : 3);
    Acquire<PIPE_FIX>(QK ? 2 : 3);
    Receive<PIPE_FIX>(QK ? ScoreSlot + (tile & 1) : ValueSlot);
    FixTile(c, QK ? Ub::Score + (tile & 1) * HalfHeads * KTile * sizeof(float) : Ub::PV, QK ? KTile : ValueDim);
    Release<PIPE_FIX>(QK ? 2 : 3);
    Send<PIPE_FIX>(QK ? ScoreSlot + (tile & 1) : ValueSlot);
}

__aicore__ inline void ComputeCachedRow(GlobalTensor<BF> query, int row, int tiles) {
    LoadPrefillQuery(query, row);
    for (int tile = 0; tile < tiles; ++tile) {
        ComputePrefillTile<true>(tile);
        if (tile > 0) ComputePrefillTile<false>(tile - 1);
    }
    ComputePrefillTile<false>(tiles - 1);
}
} // namespace qsfa_a5_bsnd
