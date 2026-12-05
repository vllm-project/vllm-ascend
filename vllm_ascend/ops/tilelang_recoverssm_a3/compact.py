# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multilayer A3 BF16 compact with channel-contiguous batched DMA."""

from hashlib import sha256

import tilelang
from tilelang import language as T


def build(layers, rows, channels, history, index_stride=1, align=False, tile=1024):
    if channels % tile or history < 1:
        raise ValueError("Unsupported compact geometry")
    parts = channels // tile
    jobs = layers * rows * parts
    cpp = _BODY
    for key, value in {
        "LAYERS": layers,
        "PARTS": parts,
        "JOBS": jobs,
        "HISTORY": history,
        "TILE": tile,
        "INDEX": index_stride,
        "ALIGN": int(align),
    }.items():
        cpp = cpp.replace("@" + key + "@", str(value))
    source_hash = sha256(cpp.encode()).hexdigest()

    @T.prim_func
    def gdn_compact(
        cache: T.Tensor((1,), "bfloat16"),
        bases: T.Tensor((layers,), "int64"),
        page_strides: T.Tensor((layers,), "int64"),
        token_strides: T.Tensor((layers,), "int64"),
        indices: T.Tensor((1 + (rows - 1) * index_stride,), "int32"),
        lengths: T.Tensor((rows,), "int32"),
        finals: T.Tensor((rows,), "int32"),
        bounds: T.Tensor((rows,), "int32"),
        recovery: T.Tensor((rows,), "int32"),
    ):
        T.func_attr({"a3_recovery_source_hash": source_hash})
        with T.Kernel((jobs + 1) // 2, is_npu=True) as (core, sub):  # noqa: SIM117 - preserve the tested TIR scopes
            with T.Scope("V"):
                # Equal job counts can have different channel tile widths.
                # Keep every raw-code specialization visible to the TIR cache.
                T.evaluate(channels + history + tile + index_stride + int(align))
                T._src_code(cpp)

    return tilelang.compile(
        gdn_compact,
        target="ascendc",
        platform="A3",
        pass_configs={
            tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
            tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
        },
    )


_BODY = r"""
{
using namespace AscendC;
const int job = GetBlockIdx()/2*2 + GetSubBlockIdx();
if (job < @JOBS@) {
    const int row=job/(@LAYERS@*@PARTS@), layer=job/@PARTS@%@LAYERS@, lo=job%@PARTS@*@TILE@;
    const int64_t source=indices.GetValue(row*@INDEX@), final=finals.GetValue(row), boundary=bounds.GetValue(row);
    const int length=lengths.GetValue(row), recover=recovery.GetValue(row);
    if (source>0 && final>0 && length>0) {
        cache.SetGlobalBuffer((__gm__ bfloat16_t*)bases.GetValue(layer));
        const int64_t page_stride=page_strides.GetValue(layer), token_stride=token_strides.GetValue(layer);
        auto data=ascend_ub.GetWithOffset<bfloat16_t>(@HISTORY@*@TILE@,0);
        auto snapshot=ascend_ub.GetWithOffset<bfloat16_t>(@HISTORY@*@TILE@,@HISTORY@*@TILE@*2);
        DataCopyExtParams load={@HISTORY@,@TILE@*2,uint32_t((token_stride-@TILE@)*2),0,0};
        DataCopyPadExtParams<bfloat16_t> pad={false,0,0,0};
        DataCopyPad(data,cache[source*page_stride+(length-1)*token_stride+lo],load,pad);
        if (@ALIGN@ && boundary>0 && recover>0)
            DataCopyPad(snapshot,cache[source*page_stride+(recover-1)*token_stride+lo],load,pad);
        SetFlag<HardEvent::MTE2_MTE3>(0); WaitFlag<HardEvent::MTE2_MTE3>(0);
        DataCopyExtParams store={@HISTORY@,@TILE@*2,0,uint32_t((token_stride-@TILE@)*2),0};
        if (@ALIGN@ && boundary>0 && recover>0)
            DataCopyPad(cache[boundary*page_stride+lo],snapshot,store);
        DataCopyPad(cache[final*page_stride+lo],data,store);
        PipeBarrier<PIPE_ALL>();
    }
}
}
"""
