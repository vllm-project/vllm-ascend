#pragma once
#include "kv_quant_sparse_flash_attention_mtp_tiling.h"

namespace optiling {
// SFA 原本只按算子名注册；作为嵌套字段时，TBE 还会查找“类型名 + Op”。
REGISTER_TILING_DATA_CLASS(KvQuantSparseFlashAttentionMtpTilingDataMlaOp,
    KvQuantSparseFlashAttentionMtpTilingDataMla)
BEGIN_TILING_DATA_DEF(A5CopySfaMtpC8TilingData)
TILING_DATA_FIELD_DEF_STRUCT(KvQuantSparseFlashAttentionMtpTilingDataMla, sfa);
TILING_DATA_FIELD_DEF(uint64_t, runtime);
TILING_DATA_FIELD_DEF(uint64_t, profile);
TILING_DATA_FIELD_DEF(uint32_t, updateMirror);
TILING_DATA_FIELD_DEF(uint32_t, mirrorStride);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(A5CopySfaMtpC8, A5CopySfaMtpC8TilingData)
}
