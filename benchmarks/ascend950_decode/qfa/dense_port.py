# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1])
# Never write through the symlink to the installed vendor files.
common = root / "common"
assert common.is_symlink()
orig = common.resolve()
common.unlink()
shutil.copytree(orig, common)
mm = common / "op_kernel/matmul.h"
src = mm.read_text()
lines = src.splitlines(True)
for line in (524, 674, 1139):
    assert "Mmad(cL0Tensor, L0ATensor, L0BTensor, m" + "madParams)" in lines[line - 1]
    dtype = "fp8_e4m3fn_t" if line == 524 else "bfloat16_t"
    op = "asc_mmad_mx" if line == 524 else "asc_mmad"
    lines[line - 1] = f"""
#ifdef __DAV_CUBE__
    // FlashMLA-style QK and PV issue. MX operand scales are staged by
    // LoadDataToL0AMx/BMx. Keep the existing L0C unit flag and K accumulation.
    {op}((__cc__ float*)cL0Tensor.GetPhyAddr(),
        (__ca__ {dtype}*)L0ATensor.GetPhyAddr(),
        (__cb__ {dtype}*)L0BTensor.GetPhyAddr(),
        mmadParams.m,mmadParams.k,mmadParams.n,static_cast<asc_unit_flag_mode>(mmadParams.unitFlag),
        true,false,mmadParams.cmatrixInitVal);
#endif
"""
mm.write_text("#include <c_api/asc_simd.h>\n" + "".join(lines))
for mx in (True,):
    base = root / ("quant_flash_attn" if mx else "flash_attn") / "op_kernel"
    cube = base / "arch35" / ("quant_flash_attn_block_cube_mxfp8.h" if mx else "flash_attn_block_cube_nd.h")
    kernel = base / ("arch35/quant_flash_attn_kernel_mxfp8.h" if mx else "flash_attn_kernel_nd.h")
    c = cube.read_text()
    k = kernel.read_text()
    ri = "RunInfoX" if mx else "RunInfo"
    # FlashMLA traverses M for QK and N for PV. These settings apply to
    # the next Cube issue, not the shape or layout of the output.
    for func, axis in [("IterateBmm1", "m"), ("IterateBmm2", "n")]:
        start = c.index("inline void " + func + "(")
        pos = c.index("{", start) + 1
        c = c[:pos] + "\n#ifdef __DAV_CUBE__\n        asc_set_mmad_direction_" + axis + "();\n#endif\n" + c[pos:]
    if mx:
        for buf, ty in [("kvGmTensor", "KV_T"), ("kScaleGmTensor", "SCALE_T"), ("vScaleGmTensor", "SCALE_T")]:
            token = buf + ".gmTensor.SetGlobalBuffer((__gm__ " + ty + "*)gm);"
            assert c.count(token) == 1
            c = c.replace(
                token, token + "\n        " + buf + ".gmTensor.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);"
            )
    cube.write_text(c)
    begin = k.index("    __aicore__ inline void ExecuteTask(")
    end = k.index("    __aicore__ inline void ComputeMm1(", begin)
    score = (
        """uint32_t count=(now.actSingleLoopS2Size+s2SplitSize-1)/s2SplitSize;
            for(uint32_t tile=0;tile<count;++tile) {
                if ASCEND_IS_AIC { cubeBlock_.IterateBmm1(now,tile); }
                else { vecFaBlock_.ProcessVec1(now,tile); }
            }"""
        if mx
        else """if ASCEND_IS_AIC { cubeBlock_.IterateBmm1(now); }
            else { vecFaBlock_.ProcessVec1(now); }"""
    )
    k = (
        k[:begin]
        + """
    // QK(i) and PV(i-2) share the four-entry L1 ring. Queue K before V while
    // waiting on P from the vector cores. Drain exactly two stages.
    __aicore__ inline void ExecuteTask(uint64_t i, RI* ring) {
        auto& now=ring[i%PRELOAD_TASK_CACHE_SIZE];
        auto& prev=ring[(i+PRELOAD_TASK_CACHE_SIZE-PRELOAD_N)%PRELOAD_TASK_CACHE_SIZE];
        const bool retire=i>=PRELOAD_N && prev.isValid;

        if(now.isValid) {
            SCORE
        }
        if(retire) {
            if ASCEND_IS_AIC { cubeBlock_.IterateBmm2(prev); }
            else { vecFaBlock_.ProcessVec2(prev); }
            prev.isValid=false;
        }
    }
""".replace("RI*", ri + "*").replace("SCORE", score)
        + k[end:]
    )
    # Keep sequence-boundary handling for masks, split-KV and tail pages.
    t = "Mx" if mx else ""
    count = "createdTaskCount_" if mx else "createdTaskCount"
    i = k.index("                    CreateTask(" + count + ",")
    j = k.index("                    UpdateAxisInfo(", i)
    k = (
        k[:i]
        + """
                    // Advance within the current dense run without parsing metadata per tile.
                    while (s2CurSUFFIX + 1 < curS2End_) {
                        CreateTask(COUNT++, bN2CurSUFFIX, gS1CurSUFFIX, s2CurSUFFIX++, taskRunInfo);
                        ExecuteTask(executedTaskCount++, taskRunInfo);
                        if (executedTaskCount <= PRELOAD_N) ++validTaskCount;
                    }
""".replace("SUFFIX", t).replace("COUNT", count)
        + k[i:]
    )
    kernel.write_text(k)
