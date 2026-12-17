// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
// inSlot has already been promoted to FP32. The incoming weights are final
// injection values, not logits. Preserve the BF16 store/load before RMSNorm.
if (c == 0) {
    Cast(blockF, blockT, RoundMode::CAST_NONE, hidden);
}
PipeBarrier<PIPE_V>();
Mul<float, false>(ubRowF, blockF, broadcast[(mc - mcBegin) * 8], 64, 32, mulBrcParams);
PipeBarrier<PIPE_V>();
Add(ubXFp32, ubXFp32, ubRowF, hidden);
PipeBarrier<PIPE_V>();
WaitFlag<HardEvent::MTE3_V>(ev);
Cast(combinedT[slot * hidden], ubXFp32, RoundMode::CAST_RINT, hidden);
PipeBarrier<PIPE_V>();
Cast(ubXFp32, combinedT[slot * hidden], RoundMode::CAST_NONE, hidden);
