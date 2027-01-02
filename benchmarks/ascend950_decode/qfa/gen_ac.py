# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import shutil
from pathlib import Path

root = Path(os.environ["ASCEND_HOME_PATH"]) / "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc"
out = Path("ac6")
out.mkdir()
if not (out / "common").exists():
    (out / "common").symlink_to(root / "common")
args = ",".join(
    "GM_ADDR " + name
    for name in ["q", "k", "v", "qs", "ks", "vs", "table", "cu", "lens", "mask", "md", "y", "ws", "tile"]
)
name = "quant_flash_attn"
p = out / name / "op_kernel"
shutil.copytree(root / name / "op_kernel", p, dirs_exist_ok=True)
s = (p / ("quant_flash_attn_apt.cpp")).read_text().splitlines()


def lines(i, j):
    return "\n".join(s[i - 1 : j]) + "\n"


entry = "dense_mx"
code = '#include "kernel_operator.h"\n'
code += lines(16, 23) + lines(461, 462) + lines(466, 543)
code += (
    'extern "C" __global__ __aicore__ void '
    + entry
    + "("
    + args
    + "){\n KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n"
)
code += """
 QuantFlashAttnTilingData t{};
 auto &z=t.baseTiling;
 auto &b=z.quantFlashAttnBaseParams;
 b.bSize=35;b.t1Size=210;b.t2Size=0;b.n2Size=1;b.gSize=16;b.s1Size=6;b.s2Size=133120;
 b.dSize=b.dSizeV=256;b.cuSeqLensQSize=36;b.seqUsedKvSize=35;b.scaleValue=0.0625f;
 b.iscuSeqLengthsKVNull=1;b.coreNum=28;b.outputLayout=static_cast<unsigned>(FA_LAYOUT::TND);
 b.keyStrides.bnStride=b.keyStrides.n2Stride=b.valueStrides.bnStride=b.valueStrides.n2Stride=131072;
 b.kDescaleStrides.bnStride=b.kDescaleStrides.n2Stride=b.vDescaleStrides.bnStride=b.vDescaleStrides.n2Stride=4096;
 z.quantFlashAttnAttenMaskParams={3,-1,-1,1,2048,2048};
 z.quantFlashAttnPageAttentionParams={3,512,260};
 z.quantFlashAttnWorkspaceParams={8388608,1048576};
 auto old=AscendC::GetCtrlSpr<60,60>();AscendC::SetCtrlSpr<60,60>(0);
 quant_flash_attn_mxfp8<2,3,2,true,3,true,false,false>(q,k,v,qs,ks,vs,table,nullptr,cu,nullptr,nullptr,lens,nullptr,mask,md,nullptr,nullptr,nullptr,y,nullptr,ws,t);
 AscendC::SetCtrlSpr<60,60>(old);
}
"""
code += (
    'extern "C" void run(void *stream,'
    + args.replace("GM_ADDR", "uint8_t*")
    + "){"
    + entry
    + "<<<28,nullptr,stream>>>(q,k,v,qs,ks,vs,table,cu,lens,mask,md,y,ws,tile);}\n"
)
prefix, rest = code.split('extern "C" __global__')
head, body = rest.split("KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);")
body, host = body.split('extern "C" void run')
guard = "#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) || (__NPU_ARCH__ == 3510)\n"
code = (
    '#include "kernel_operator.h"\n#define __tiling_data_ptr__ __gm__\n'
    + guard
    + prefix
    + '\n#endif\nextern "C" __global__'
    + head
    + "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n"
    + guard
    + body.rstrip()[:-1]
    + '\n#endif\n}\nextern "C" void run'
    + host
)
(p / "custom.asc").write_text(code)


p = Path("ac6/quant_flash_attn/op_kernel/custom.asc")
s = (
    p.read_text()
    .replace("GM_ADDR tile)", "GM_ADDR tile,uint32_t pitch,uint32_t width,uint32_t bs)")
    .replace("uint8_t* tile)", "uint8_t* tile,uint32_t pitch,uint32_t width,uint32_t bs)")
    .replace("ws,tile);", "ws,tile,pitch,width,bs);")
    .replace("b.bSize=35;b.t1Size=210;", "b.bSize=bs;b.t1Size=6*bs;")
    .replace("b.cuSeqLensQSize=36;b.seqUsedKvSize=35;", "b.cuSeqLensQSize=bs+1;b.seqUsedKvSize=bs;")
    .replace(
        "b.keyStrides.bnStride=b.keyStrides.n2Stride=b.valueStrides.bnStride=b.valueStrides.n2Stride=131072;",
        "b.keyStrides.bnStride=b.valueStrides.bnStride=pitch;b.keyStrides.n2Stride=b.valueStrides.n2Stride=131072;",
    )
    .replace(
        "b.kDescaleStrides.bnStride=b.kDescaleStrides.n2Stride=b.vDescaleStrides.bnStride=b.vDescaleStrides.n2Stride=4096;",
        "b.kDescaleStrides.bnStride=b.vDescaleStrides.bnStride=pitch;b.kDescaleStrides.n2Stride=b.vDescaleStrides.n2Stride=4096;",
    )
    .replace("{3,512,260}", "{3,512,width}")
    .replace("void run(", "void run29(")
)
assert s.count("uint32_t pitch") == 2 and s.count("=pitch;") == 2
p.with_name("q29.asc").write_text(s)
