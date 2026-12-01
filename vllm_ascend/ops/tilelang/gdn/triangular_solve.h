// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Copyright (c) 2026 ChunkGDN TileLang experiment contributors.
// The batched 16x16 inverse and fixed reduction tree follow the BSD-3-Clause
// arch22 Prepare vector implementation in flashserve/flash-linear-attention-npu
// at 7b0b1b7. This is a local TileLang vector primitive, not an installed ACLNN op.
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its contributors
//    may be used to endorse or promote products derived from this software
//    without specific prior written permission.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

// Twelve independent strict-lower 16x16 matrices occupy contiguous FP32 UB tiles.
// Solve all twelve at once. The result contains (I+L)^-1 and retains FP32 precision.
__aicore__ inline void tl_gdn_solve16_batch12(AscendC::LocalTensor<float> leaf, AscendC::LocalTensor<float> selected,
                                              AscendC::LocalTensor<float> product) {
  AscendC::Muls(leaf, leaf, -1.0f, 3072);
  AscendC::PipeBarrier<PIPE_V>();
  for (int row = 2; row < 16; ++row) {
    AscendC::DataCopy(selected, leaf[row * 16], {12, 2, 30, 0});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(product, selected, 24, {2, 16});
    AscendC::Brcb(product[8], selected, 24, {2, 16});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, leaf, product, 3072);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(product, product, product[128], 64, 12, {1, 1, 1, 32, 32, 32});
    AscendC::Add(product[64], product[64], product[192], 64, 12, {1, 1, 1, 32, 32, 32});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(product, product, product[64], 64, 12, {1, 1, 1, 32, 32, 32});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(product, product, product[32], 32, 12, {1, 1, 1, 32, 32, 32});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(product, product, product[16], 16, 12, {1, 1, 1, 32, 32, 32});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(leaf[row * 16], leaf[row * 16], product, 16, 12, {1, 1, 1, 32, 32, 32});
    AscendC::PipeBarrier<PIPE_V>();
  }
  for (int group = 0; group < 4; ++group) {
    uint64_t mask[2] = {0x0008000400020001ULL << (4 * group), 0};
    AscendC::Duplicate(leaf[group * 64], 1.0f, mask, 12, 1, 32);
  }
  AscendC::PipeBarrier<PIPE_V>();
}
