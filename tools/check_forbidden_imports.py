#!/usr/bin/env python3
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
# Adapted from https://github.com/vllm-project/vllm/tree/main/tools
#

import sys
from dataclasses import dataclass, field

import regex as re


@dataclass
class ForbiddenImport:
    pattern: str
    tip: str
    allowed_pattern: re.Pattern = re.compile(r"^$")
    allowed_files: set[str] = field(default_factory=set)


CHECK_IMPORTS = {
    "pickle/cloudpickle": ForbiddenImport(
        pattern=(
            r"^\s*(import\s+(pickle|cloudpickle)(\s|$|\sas)"
            r"|from\s+(pickle|cloudpickle)\s+import\b)"
        ),
        tip=("Avoid using pickle or cloudpickle or add this file to tools/check_forbidden_imports.py."),
        allowed_files={
            "vllm_ascend/distributed/kv_transfer/kv_pool/cpu_offload/metadata.py",
            "vllm_ascend/distributed/weight_transfer/npu_ipc_engine.py",
            "tests/ut/distributed/test_hccl_weight_transfer.py",
            # Backport the upstream MessageQueue pickle protocol and test its wire format.
            "vllm_ascend/patch/platform/patch_shm_broadcast.py",
            "tests/ut/patch/platform/test_patch_shm_broadcast.py",
            # Round-trip only a locally constructed config to verify worker-native state is omitted.
            "tests/ut/quantization/test_vq2a8_gs32_startup.py",
        },
    ),
    "re": ForbiddenImport(
        pattern=r"^\s*(?:import\s+re(?:$|\s|,)|from\s+re\s+import)",
        tip="Replace 'import re' with 'import regex as re' or 'import regex'.",
        allowed_pattern=re.compile(r"^\s*import\s+regex(\s*|\s+as\s+re\s*)$"),
        allowed_files={
            # Profiling indexes run in minimal CPU jobs without third-party dependencies.
            "tools/profiling/artifacts.py",
            # Maintainers run the contributor collector with stock Python, Git and gh.
            "tools/collect_contributors.py",
            # Cache key preparation and native build wrappers must work before
            # third-party Python build dependencies are installed.
            "csrc/scripts/build_cache.py",
            # The doctest selector runs in a minimal CPU workflow before
            # project dependencies are installed.
            "tests/e2e/doctests/scripts/doctest_helper.py",
            # Daily Issue updates run in a standalone, standard-library-only CPU job.
            ".github/workflows/scripts/update_daily_issue.py",
            # Artifact naming also runs in minimal CPU jobs without regex installed.
            "tools/profiling/__init__.py",
            # Verify that the upstream stdlib re.Pattern copyreg reducer is preserved.
            "tests/ut/patch/platform/test_patch_shm_broadcast.py",
            # Standalone checkpoint inspection and byte-copy repacking use only the stdlib.
            "tools/inspect_vq2a8_checkpoint.py",
            "tools/repack_vq2a8_dspark.py",
            "tools/repack_vq2a8_scales.py",
            # Offline transform tools require only NumPy / CPU PyTorch, not project dependencies.
            "tools/inspect_vq2a8_transforms.py",
            "tools/repack_vq2a8_non_routed.py",
            # The independent ACLNN harness uses the stdlib; its generators have their own requirements.
            "csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz/"
            "examples/arch35/mixed_w2_w4_test/run_precision.py",
        },
    ),
    "triton": ForbiddenImport(
        pattern=r"^(from|import)\s+triton(\s|\.|$)",
        tip=("Use 'from vllm.triton_utils import triton'/'tl'."),
        allowed_pattern=re.compile(
            r"^\s*import\s+triton\.language\.extra\.cann\.extension\s+as\s+_extension_module(\s+#.*)?$"
        ),
    ),
}


def check_file(path: str) -> int:
    try:
        with open(path, encoding="utf-8") as f:
            content = f.read()
    except (OSError, UnicodeDecodeError):
        return []

    return_code = 0
    for import_name, forbidden_import in CHECK_IMPORTS.items():
        if path in forbidden_import.allowed_files:
            continue

        for match in re.finditer(forbidden_import.pattern, content, re.MULTILINE):
            if forbidden_import.allowed_pattern.match(match.group()):
                continue

            line_num = content[: match.start() + 1].count("\n") + 1
            print(
                f"{path}:{line_num}: "
                "\033[91merror:\033[0m "
                f"Found forbidden import: {import_name}. {forbidden_import.tip}"
            )
            return_code = 1

    return return_code


def main() -> int:
    return_code = 0
    for path in sys.argv[1:]:
        return_code |= check_file(path)
    return return_code


if __name__ == "__main__":
    sys.exit(main())
