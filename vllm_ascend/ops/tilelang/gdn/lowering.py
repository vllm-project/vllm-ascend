# SPDX-License-Identifier: Apache-2.0
"""Strictly scoped TileLang lowering extension for the frozen A3 Cube stage.

Vector lowering and the kernel ABI are untouched. Replace the entire generated
Cube instruction scope, so generated and private Cube event IDs cannot overlap.
"""

from pathlib import Path

import regex as re


def apply_schedule(code):
    first = code.index("if ASCEND_IS_AIC {")
    second = code.index("if ASCEND_IS_AIC {", first + 1)
    opening = code.index("{", second)
    level = 1
    end = opening + 1
    while level:
        if code[end] == "{":
            level += 1
        elif code[end] == "}":
            level -= 1
        end += 1
    original = code[opening + 1 : end - 1]
    expected = {
        "CrossCoreWaitFlag(0)": 1,
        "CrossCoreWaitFlag(2)": 1,
        "CrossCoreWaitFlag(3)": 1,
        "gemm_v0<": 7,
        "gdn_coef_inverse_tiles(": 1,
        "gdn_coef_coef_to_l1(": 1,
    }
    for token, count in expected.items():
        if original.count(token) != count:
            raise RuntimeError(f"Cube lowering anchor {token}: {original.count(token)} != {count}")
    # The reserved L1 banks start above all original compiler allocations.
    widths = {"float": 4, "bfloat16_t": 2, "int": 4, "uint32_t": 4, "int32_t": 4}
    for dtype, count, offset in re.findall(r"ascend_l1.GetWithOffset<(\w+)>\((\d+), (\d+)\)", code):
        if int(offset) + int(count) * widths[dtype] > 65536:
            raise RuntimeError("private L1 region would overlap compiler allocation")
    replacement = (
        "\n          gdn_prefetch::cube(block,work,nc,KP,Gram,Inv,Lower,Cross,CoefU,U,W,"
        "ascend_l1,ascend_l0c,ascend_l0a,ascend_l0b);\n        "
    )
    code = code[: opening + 1] + replacement + code[end - 1 :]
    p = code.index('extern "C" __global__')
    helper = Path(__file__).with_name("prepare_schedule.h").read_text()
    code = code[:p] + helper + "\n" + code[p:]
    # Only the private scope is allowed to own Cube event instructions.
    start = code.index("if ASCEND_IS_AIC {", code.index('extern "C" __global__'))
    opening = code.index("{", start)
    level = 1
    end = opening + 1
    while level:
        if code[end] == "{":
            level += 1
        elif code[end] == "}":
            level -= 1
        end += 1
    outer = code[start:end]
    if re.search(r"AscendC::(?:SetFlag|WaitFlag)<", outer):
        raise RuntimeError("generated Cube event instructions escaped owned scope")
    return code
