# SPDX-License-Identifier: Apache-2.0

import csv
from pathlib import Path

import pytest
import torch
from vllm.config import ProfilerConfig, VllmConfig

from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper


@pytest.mark.parametrize("startup_with_stack", [False, True])
def test_operator_call_stack_override_is_scoped_to_one_session(tmp_path: Path, startup_with_stack: bool):
    torch.npu.set_device(0)
    inputs = torch.full((256,), -1.0, device="npu")
    inputs.relu()
    torch.npu.synchronize()

    clear_ascend_config()
    try:
        init_ascend_config(VllmConfig(additional_config={"torch_npu_profiler_with_stack": startup_with_stack}))
        profiler = TorchNPUProfilerWrapper(
            ProfilerConfig(
                profiler="torch",
                torch_profiler_dir=str(tmp_path),
                torch_profiler_with_stack=True,
            ),
            "operator-stack-test",
        )
        seen: set[Path] = set()
        for name, kwargs, expected in (
            ("override", {"with_stack": not startup_with_stack}, not startup_with_stack),
            ("default", None, startup_with_stack),
        ):
            profiler.set_output_name(name)
            profiler.set_profiler_kwargs(kwargs)
            profiler.start()
            try:
                inputs.relu()
                torch.npu.synchronize()
            finally:
                profiler.stop()

            (operator_details,) = set(tmp_path.rglob("operator_details.csv")) - seen
            seen.add(operator_details)
            assert operator_details.relative_to(tmp_path).parts[0].startswith(f"{name}_")
            with operator_details.open(encoding="utf-8-sig", newline="") as csv_file:
                reader = csv.DictReader(csv_file)
                stack_column = next(
                    (column for column in reader.fieldnames or [] if column.casefold() == "call stack"), None
                )
                relu_rows = [row for row in reader if row["Name"] == "aten::relu"]
            assert relu_rows, "Expected at least one aten::relu record"
            has_stack = stack_column is not None and any((row[stack_column] or "").strip() for row in relu_rows)
            assert has_stack == expected
            assert inputs.relu().sum().item() == 0
    finally:
        clear_ascend_config()
