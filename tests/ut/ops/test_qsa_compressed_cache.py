# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[3]
_SEGMENT_SOURCE = (_ROOT / "vllm_ascend/ops/triton/qwen4_exp/qsa_compressed_cache.py").read_text()


@pytest.mark.parametrize("zero_valid", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_segmented_source_rows_and_short_vectors(packed, zero_valid):
    """Exercise the real dispatch checks without launching a device kernel."""
    from types import SimpleNamespace
    from typing import Any, cast
    from unittest.mock import MagicMock

    import torch

    class HostTensor(torch.Tensor):
        device = cast(torch.device, SimpleNamespace(type="npu"))

    def tensor(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype).as_subclass(HostTensor)

    wrapper = "try_qsa_compress_groups_norm_rope_store"
    tree = ast.parse(_SEGMENT_SOURCE)
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign) or (isinstance(node, ast.FunctionDef) and node.name == wrapper)
    ]
    kernel = MagicMock()
    namespace: dict[str, Any] = {
        "torch": torch,
        "HAS_TRITON": True,
        "vllm_version_is": lambda _version: zero_valid,
        "_compress_qsa_groups_norm_mrope_store_segments_kernel": kernel,
    }
    exec(compile(tree, "<segmented-wrapper>", "exec"), namespace)
    launch = namespace[wrapper]
    rows, sources = 3, 2
    payload = None
    if packed:
        # Use the producer's width and check the consumer's views at the launch boundary.
        producer = _ROOT / "vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py"
        width_fn = next(
            node
            for node in ast.parse(producer.read_text(encoding="utf-8")).body
            if isinstance(node, ast.FunctionDef) and node.name == "_index_payload_width"
        )
        exec(compile(ast.Module(body=[width_fn], type_ignores=[]), str(producer), "exec"), namespace)
        width = namespace["_index_payload_width"](128)
        keys = torch.arange(sources * 128, dtype=torch.bfloat16).reshape(sources, 128)
        positions = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
        payload = tensor(sources, width, dtype=torch.int32)
        payload.copy_(torch.cat((keys.view(torch.int32), positions), dim=1))
    kwargs = dict(
        raw_keys=tensor(sources, 1, 128),
        raw_positions=tensor(sources, 1, 3, dtype=torch.int64),
        compressor_state_cache=tensor(1, 4, 1, 128),
        compressor_state_block_table=tensor(1, 1, dtype=torch.int32),
        token_to_req=tensor(rows, dtype=torch.int32),
        query_start_loc=tensor(2, dtype=torch.int32),
        logical_positions=tensor(rows, dtype=torch.int64),
        compressed_slots=tensor(rows, dtype=torch.int64),
        compress_ratio=4,
        rope_cache=tensor(1, 4, 1, 3, dtype=torch.int64),
        norm_weight=tensor(128),
        rotary_cache=tensor(16, 64),
        compressed_cache=tensor(1, 4, 1, 128),
        norm_eps=1e-6,
        source_row_map=tensor(rows, dtype=torch.int64),
        packed_payload=payload,
    )
    for key in ("logical_positions", "compressed_slots"):
        assert not launch(**{**kwargs, key: kwargs[key][:-1]})
    assert not launch(**{**kwargs, "rope_cache": None})
    assert not launch(**{**kwargs, "source_row_map": None})
    kernel.__getitem__.assert_not_called()
    assert launch(**kwargs)
    kernel.__getitem__.assert_called_once_with((rows,))
    call = kernel.__getitem__.return_value.call_args
    assert call.kwargs["STATE_BLOCK_ZERO_VALID"] is zero_valid
    offset = call.kwargs["RAW_POSITION_OFFSET"]
    if packed:
        key_view, position_view = call.args[:2]
        assert offset == keys.view(torch.int32).shape[1]
        assert torch.equal(key_view[:, 0, :128], keys)
        assert torch.equal(position_view[:, offset:], positions)
    else:
        assert offset == 0
