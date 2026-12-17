# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Build the optional BF16 A3 pipeline from a *private* copy of matching CANN headers.

No installed header or kernel is changed. Refuse unreviewed layouts rather than
silently applying vector-buffer offsets or synchronization changes to a new ABI.
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V0 = "arch22/block/block_epilogue_hc_v0.hpp"
BASE = "arch22/kernel/hc_forward_mul_sum_kernel.hpp"
PINS = {
    V0: "83f3a389d921d1ab860635fe6b229027164fcf9a788ed2810ee993ba90c26003",
    BASE: "93dd49bb16a1fe6fdf23142e5fc3fa016a01f7703097affca5457c0dd49889ac",
    "arch22/kernel/hc_forward_large_kernel.hpp": "1d9e478000da0526bdf41e0fca91861018ebb211e5b5aaf7391a8a0817d8ac61",
}


def replace_once(s, needle, fragment):
    if s.count(needle) != 1:
        raise RuntimeError(f"Unrecognized CANN source around {needle}")
    return s.replace(needle, fragment)


def specialize(path: Path):
    for name, digest in PINS.items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Unsupported CANN TextGatedResidual header: {name}")
    base = (path / BASE).read_text()
    hook = "blockV0.Init("
    base = replace_once(base, hook, "blockV0.BindResidual(td->block, td->scale, td->combined);\n        " + hook)
    (path / BASE).write_text(base)
    v = (path / V0).read_text()
    hook = "    BlockEpilogueHcV0() {}"
    v = replace_once(
        v,
        hook,
        hook
        + """
    AscendC::GlobalTensor<Element> block_, scale_, combined_;
    CATLASS_DEVICE void BindResidual(GM_ADDR block, GM_ADDR scale, GM_ADDR combined) {
        block_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(block));
        scale_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(scale));
        combined_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(combined));
    }
""",
    )
    hook = "Duplicate(ubOnes, 1.0f, onesElems);"
    v = replace_once(v, hook, '#include "combine_buffers.inc"\n        ' + hook)
    # Prefetch block m+1 while consuming the last branch of row m. The V_MTE2
    # dependency on the recycled input slot includes the earlier blockT read.
    hook = "SetFlag<HardEvent::MTE2_V>(evN);"
    v = replace_once(
        v,
        hook,
        """
                if (nextC == 0) {
                    DataCopy(blockT, block_[nxtOff / 4 + offX / 4], hidden);
                }
                """
        + hook,
    )
    v = replace_once(v, "WaitFlag<HardEvent::MTE3_V>(ev);", "")
    hook = "Cast(ubXFp32, curIn, RoundMode::CAST_NONE, hidden);"
    v = replace_once(v, hook, hook + '\n#include "combine_round.inc"')
    hook = "DataCopy(gXn[outOff], outSlot[slot], hidden);"
    v = replace_once(v, hook, "DataCopy(combined_[offX + outOff], combinedT[slot * hidden], hidden);\n" + hook)
    (path / V0).write_text(v)


def build(output):
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    ops = cann / "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "hc"
        shutil.copytree(ops / "text_gated_residual/op_kernel", work)
        specialize(work)
        cmd = [
            str(cann / "bin/bisheng"),
            "-xasc",
            "--npu-arch=dav-2201",
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            "-I" + str(work),
            "-I" + str(HERE),
            "-I" + str(ops / "common/catlass/include"),
            str(HERE / "hc_combine_mix.asc"),
            "-L" + str(cann / "lib64"),
            "-lascendcl",
            "-lruntime",
            "-o",
            str(Path(tmp) / "fusion.so"),
        ]
        subprocess.run(cmd, check=True, cwd=tmp)
        shutil.copyfile(Path(tmp) / "fusion.so", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
