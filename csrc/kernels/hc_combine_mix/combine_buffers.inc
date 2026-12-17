// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
// Each vector sub-block owns at most 64 rows of 4 x 2048 BF16.
// Keep a single block tile for the four branches and one cast per row.
// The two combined output tiles share the normalized output's MTE3 fence.
if (rowStart >= rowEnd) {
    return;
}
LocalTensor<Element> blockT = ub[off].template ReinterpretCast<Element>();
off += colBytesT;
LocalTensor<float> blockF = ub[off].template ReinterpretCast<float>();
off += colBytesF;
LocalTensor<Element> combinedT = ub[off].template ReinterpretCast<Element>();
off += 2 * colBytesT;
LocalTensor<Element> scaleT = ub[off].template ReinterpretCast<Element>();
off += 256 * sizeof(Element);
LocalTensor<float> scaleF = ub[off].template ReinterpretCast<float>();
off += 256 * sizeof(float);
LocalTensor<float> broadcast = ub[off].template ReinterpretCast<float>();
const uint32_t scaleCount = (rowEnd - rowStart) * 4;
DataCopy(scaleT, scale_[offInv + rowStart * 4], scaleCount);
SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
Cast(scaleF, scaleT, RoundMode::CAST_NONE, scaleCount);
PipeBarrier<PIPE_V>();
Brcb(broadcast, scaleF, scaleCount / 8, {1, 8});
PipeBarrier<PIPE_V>();
DataCopy(blockT, block_[(offX / 4) + static_cast<int64_t>(rowStart) * hidden], hidden);
