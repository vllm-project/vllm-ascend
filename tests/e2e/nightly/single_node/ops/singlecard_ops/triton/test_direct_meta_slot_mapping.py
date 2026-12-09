# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import subprocess
import sys

import pytest
import torch

from vllm_ascend.ops.direct_meta_aiv import _get_native_op, _is_a3_device


def test_off_startup_does_not_map_direct_meta_aiv():
    if not torch.npu.is_available() or not _is_a3_device(torch.npu.current_device(), capturing=False):
        pytest.skip("requires Ascend 910C")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from pathlib import Path

import torch
import torch_npu
from vllm_ascend.ops.direct_meta_aiv import prepare_direct_meta_aiv_ready
from vllm_ascend.utils import enable_custom_op

device = torch.device("npu:0")
torch.npu.set_device(device)
assert enable_custom_op()
assert not prepare_direct_meta_aiv_ready(device)
maps = Path("/proc/self/maps").read_text()
assert "libglm5next_direct_meta_aiv_" not in maps
""",
        ],
        env={**os.environ, "VLLM_ASCEND_DIRECT_META_AIV": "0"},
        check=True,
    )


@pytest.mark.parametrize("fused", [False, True])
def test_direct_slot_mapping_owns_and_versions_outputs(fused, monkeypatch):
    """Check both schemas with real output ownership, padded strides and graph replay."""
    if not torch.npu.is_available() or not _is_a3_device(torch.npu.current_device(), capturing=False):
        pytest.skip("requires Ascend 910C")
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    prefix = "glm5next_direct_meta_"
    name = "prepare_inputs_fused_v2" if fused else "slot_mapping_groups_v2"
    op = _get_native_op(prefix + name)
    assert op is not None, f"{name} is missing from the extension"

    def i32(values):
        return torch.tensor(values, dtype=torch.int32, device="npu")

    qsl = i32([0, 2, 4])
    positions = torch.tensor([15, 16, 31, 32], dtype=torch.int64, device="npu")
    table = i32([[3, 4, 999, 999], [5, 6, 999, 999]])[:, :2]
    circular_table = i32([[7], [8]])
    outputs = [i32([99] * 7), i32([99] * 7)]
    overflow = torch.empty(16, dtype=torch.float32, device="npu")
    computed = i32([200, 300])
    accepted = i32([1, 2])
    prev_pos = torch.tensor([-1, -1], dtype=torch.int64, device="npu")
    valid = i32([1, 1])
    drafts = i32([0, 0])
    cpu_computed = i32([15, 31])
    req_indices = torch.tensor([0, 0, 1, 1], dtype=torch.int64, device="npu")
    query_pos = i32([0, 1, 0, 1])
    scheduled = i32([2, 2])
    pos_out = torch.full((4,), -1, dtype=torch.int64, device="npu")
    seq_out = i32([-1] * 4)
    ensure_ready = _get_native_op(prefix + "ensure_device_ready")
    assert ensure_ready is not None and ensure_ready(torch.npu.current_device())

    def launch(slots, block_sizes=(16, 16), tokens=4):
        group_args = ([table, circular_table], slots, block_sizes, [0, 1], overflow, 2, tokens, 6, -1)
        if fused:
            return op(
                computed,
                accepted,
                prev_pos,
                valid,
                drafts,
                cpu_computed,
                overflow,
                req_indices[:tokens],
                query_pos[:tokens],
                scheduled,
                pos_out[:tokens],
                seq_out,
                qsl,
                *group_args,
                False,
            )
        return op(qsl, positions[:tokens], *group_args)

    assert not launch([outputs[0], outputs[0]])
    assert not launch([outputs[0][:-2], outputs[1]])
    assert not launch(outputs, (0, 16))
    assert [out.cpu().tolist() for out in outputs] == [[99] * 7] * 2
    assert computed.cpu().tolist() == [200, 300]
    versions = [out._version for out in outputs]
    assert launch(outputs)
    torch.npu.synchronize()
    assert [out._version for out in outputs] == [version + 1 for version in versions]

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        assert launch(outputs)
    for out in outputs:
        out.fill_(99)
    graph.replay()
    assert [out.cpu().tolist() for out in outputs] == [
        [63, 64, 111, 0, -1, -1, 99],
        [127, 112, 143, 128, -1, -1, 99],
    ]
    if fused:
        assert computed.cpu().tolist() == [15, 31]
        assert pos_out.cpu().tolist() == [15, 16, 31, 32]
        assert seq_out.cpu().tolist() == [17, 33, 0, 0]
    assert launch(outputs, tokens=0)
    assert [out.cpu().tolist() for out in outputs] == [[-1] * 6 + [99]] * 2
