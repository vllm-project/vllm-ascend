// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#ifndef MLA_PROLOG_NORM_SERIAL_TILING_KEY_H
#define MLA_PROLOG_NORM_SERIAL_TILING_KEY_H

// Plain decimal integer literals required by Ascend C TILING_KEY_IS() precompilation regex.
#define MLA_NORM_SERIAL_TK_BF16 1
#define MLA_NORM_SERIAL_TK_QUANT_KV_BF16 2
#define MLA_NORM_SERIAL_TK_QUANT_KV_INT8 3
#define MLA_NORM_SERIAL_TK_QUANT_DEQUANT_KV_BF16 4
#define MLA_NORM_SERIAL_TK_QUANT_DEQUANT_KV_INT8 5

#endif // MLA_PROLOG_NORM_SERIAL_TILING_KEY_H
