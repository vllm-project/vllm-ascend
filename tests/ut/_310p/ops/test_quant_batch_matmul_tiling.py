# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the 310P INT8 tile picker and its cost model without CANN or an NPU."""

import subprocess
import tempfile
import unittest
from pathlib import Path

HOST = Path(__file__).resolve().parents[4] / "csrc/qbmm/quant_batch_matmul_v3/op_host"
DRIVER = r"""
#include <algorithm>
#include <functional>
#include <iostream>
#include <vector>
#include "tiling_cost_model.h"
#include "../op_kernel/quant_batch_matmul_v3_config.h"
#include "picker.inc"

int main() {
    uint32_t m, k, n, perToken, groups;
    constexpr uint64_t KiB = 1024;
    while (std::cin >> m >> k >> n >> perToken >> groups) {
        const auto t = optiling::ComputeInt8Tiling(
            m, n, k, groups, 1, 8, 256 * KiB, 64 * KiB, 64 * KiB, 256 * KiB, 1024 * KiB,
            0, 0, perToken, false, perToken && groups == 1);
        std::cout << t.baseM << ' ' << t.baseN << ' ' << t.baseK << ' ' << t.wChunkKPasses << '\n';
    }
}
"""


class TestQuantBatchMatmulTiling(unittest.TestCase):
    def test_weight_chunks_and_row_partition(self):
        # (M, K, N, per-token, groups) -> (tile M, N, K, K passes per weight copy)
        cases = {
            (1, 2560, 18432, 1, 1): (16, 320, 96, 16),
            (384, 2560, 18432, 1, 1): (48, 320, 96, 15),
            (512, 2560, 18432, 1, 1): (64, 320, 96, 14),  # Eight equal row partitions.
            (576, 2560, 18432, 1, 1): (80, 320, 96, 13),
            (3072, 9216, 2560, 1, 1): (96, 320, 96, 2),
            (3584, 9216, 2560, 1, 1): (96, 320, 96, 2),  # Avoid a separate copy for every K pass.
            (4096, 9216, 2560, 1, 1): (64, 320, 96, 7),
            (512, 2560, 18432, 0, 1): (80, 320, 96, 13),
            (3584, 9216, 2560, 1, 2): (112, 128, 64, 1),
        }
        # Compile the actual host helpers up to the CANN-dependent callback.
        source = (HOST / "quant_batch_matmul_v3_tiling.cpp").read_text()
        start = source.index("namespace optiling {")
        end = source.index("ASCENDC_EXTERN_C ge::graphStatus TilingQBM")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "picker.inc").write_text(source[start:end] + "}\n")
            driver = Path(tmp) / "driver.cpp"
            driver.write_text(DRIVER)
            exe = Path(tmp) / "picker"
            command = ["c++", "-std=c++17", "-I", HOST, driver, HOST / "tiling_cost_model.cpp", "-o", exe]
            subprocess.run(command, check=True, timeout=30)
            inputs = "".join(" ".join(map(str, case)) + "\n" for case in cases)
            lines = subprocess.check_output([exe], input=inputs, text=True, timeout=10).splitlines()
        for case, line in zip(cases, lines, strict=True):
            with self.subTest(case=case):
                self.assertEqual(tuple(map(int, line.split())), cases[case])
