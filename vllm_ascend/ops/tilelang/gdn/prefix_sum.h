// SPDX-License-Identifier: Apache-2.0
// Three head columns share one 32-byte-padded token row. Padded columns are zero.
// Sequential FP32 addition follows the native recurrence's inclusive gate sum.
__aicore__ inline void tl_gdn_prefix3(AscendC::LocalTensor<float> rows) {
  AscendC::PipeBarrier<PIPE_V>();
  for (int row = 1; row < 64; ++row) {
    AscendC::Add(rows[row * 8], rows[row * 8], rows[(row - 1) * 8], 8);
    AscendC::PipeBarrier<PIPE_V>();
  }
}
