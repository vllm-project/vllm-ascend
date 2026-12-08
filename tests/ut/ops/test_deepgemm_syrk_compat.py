# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Compile both supported DeepGEMM SYRK call shapes without an NPU SDK."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("new_header,explicit_precision", [(False, False), (True, False), (True, True)])
def test_syrk_workspace_call_shapes(tmp_path, new_header, explicit_precision):
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("A C++17 compiler is required")
    headers = tmp_path / "aclnnop"
    headers.mkdir()
    precision_parameter = "int8_t cube_math_type," if new_header else ""
    returned_precision = "cube_math_type" if new_header else "0"
    (headers / "aclnn_gemm_syrk.h").write_text(
        "#pragma once\n#include <cstdint>\n"
        "using aclnnStatus = int;\nstruct aclTensor {};\nstruct aclScalar {};\nstruct aclOpExecutor {};\n"
        "inline aclnnStatus aclnnGemmSyrkGetWorkspaceSize("
        "const aclTensor*, aclTensor*, const aclScalar*, const aclScalar*, bool, const char*,"
        f"{precision_parameter} uint64_t* size, aclOpExecutor**) {{"
        f"*size = 42; return {returned_precision}; }}\n"
    )
    precision_argument = "3," if explicit_precision else ""
    expected = 3 if explicit_precision else 0
    source = tmp_path / "check.cpp"
    source.write_text(
        '#include "cmake/deepgemm/gemm_syrk_compat.h"\n'
        "int main() { uint64_t size = 0; aclOpExecutor* executor = nullptr; "
        "auto status = aclnnGemmSyrkGetWorkspaceSize("
        f'nullptr, nullptr, nullptr, nullptr, false, "full", {precision_argument} &size, &executor); '
        f"return size == 42 && status == {expected} ? 0 : 1; }}\n"
    )
    binary = tmp_path / "check"
    root = Path(__file__).resolve().parents[3]
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(tmp_path), "-I", str(root), str(source), "-o", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(binary)], check=True)
