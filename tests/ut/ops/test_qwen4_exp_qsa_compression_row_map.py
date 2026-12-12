# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[3]
_QSA_SOURCE = (_ROOT / "vllm_ascend/ops/triton/qwen4_exp/qsa.py").read_text()
_SEGMENT_SOURCE = (_ROOT / "vllm_ascend/ops/triton/qwen4_exp/qsa_compressed_cache.py").read_text()
_MODEL_QSA_SOURCE = (_ROOT / "vllm_ascend/models/qwen4_exp/qsa.py").read_text()
_requires_projection_row_map = pytest.mark.skipif(
    "def _prepare_qsa_compression_source_row_map(" not in _QSA_SOURCE,
    reason="Combined-path test requires the optional QSA projection row-map extension",
)


def _function(source: str, name: str) -> tuple[ast.FunctionDef, str]:
    tree = ast.parse(source)
    node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == name)
    return node, ast.get_source_segment(source, node) or ""


def _default_for(node: ast.FunctionDef, name: str) -> ast.expr | None:
    positional = [*node.args.posonlyargs, *node.args.args]
    positional_defaults = [None] * (len(positional) - len(node.args.defaults)) + list(node.args.defaults)
    for argument, default in zip(positional, positional_defaults):
        if argument.arg == name:
            return default
    for argument, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
        if argument.arg == name:
            return default
    raise AssertionError(f"{name} is not an argument of {node.name}")


def _kernel_call(source: str, name: str) -> ast.Call:
    tree = ast.parse(source)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Subscript)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == name
    ]
    assert len(calls) == 1
    return calls[0]


@_requires_projection_row_map
def test_compression_wrappers_expose_optional_source_row_map() -> None:
    for source, name in (
        (_QSA_SOURCE, "qsa_compress_groups_with_ratio"),
        (_QSA_SOURCE, "qsa_compress_norm_mrope_store"),
        (_SEGMENT_SOURCE, "try_qsa_compress_groups_norm_rope_store"),
    ):
        node, function_source = _function(source, name)
        default = _default_for(node, "source_row_map")
        assert isinstance(default, ast.Constant) and default.value is None
        assert (
            "source_rows = raw_keys.shape[0]" in function_source
            or "_validate_qsa_compression_inputs(" in function_source
        )
        assert "USE_SOURCE_ROW_MAP=source_row_map is not None" in function_source


@_requires_projection_row_map
def test_qsa_compression_source_row_map_validation_on_cpu() -> None:
    import torch

    node, _ = _function(_QSA_SOURCE, "_prepare_qsa_compression_source_row_map")
    namespace = {"torch": torch}
    future_annotations = ast.ImportFrom(
        module="__future__",
        names=[ast.alias(name="annotations")],
        level=0,
    )
    module = ast.fix_missing_locations(ast.Module(body=[future_annotations, node], type_ignores=[]))
    exec(compile(module, "<qsa-compression-source-row-map>", "exec"), namespace)
    prepare = namespace["_prepare_qsa_compression_source_row_map"]

    # Values stay device-side. Kernels mask out-of-range entries without a
    # host synchronization in the validation helper.
    source_row_map = torch.tensor([0, 8, -1], dtype=torch.int64)
    assert (
        prepare(
            source_row_map,
            logical_rows=3,
            source_rows=4,
            device=source_row_map.device,
        )
        is source_row_map
    )
    assert prepare(None, logical_rows=3, source_rows=3, device=source_row_map.device) is None

    invalid_cases = (
        (None, 3, 2, source_row_map.device),
        (source_row_map.to(torch.int32), 3, 4, source_row_map.device),
        (source_row_map.reshape(1, 3), 3, 4, source_row_map.device),
        (source_row_map[:2], 3, 4, source_row_map.device),
        (torch.arange(6, dtype=torch.int64)[::2], 3, 4, source_row_map.device),
        (source_row_map, 3, 4, torch.device("meta")),
        (source_row_map, 3, 0, source_row_map.device),
    )
    for row_map, logical_rows, source_rows, device in invalid_cases:
        try:
            prepare(
                row_map,
                logical_rows=logical_rows,
                source_rows=source_rows,
                device=device,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("invalid QSA compression source row map was accepted")


@_requires_projection_row_map
def test_qsa_compression_kernels_map_only_raw_inputs() -> None:
    kernel_names = (
        (_QSA_SOURCE, "_compress_qsa_groups_kernel"),
        (_QSA_SOURCE, "_compress_qsa_groups_norm_mrope_store_kernel"),
        (_SEGMENT_SOURCE, "_compress_qsa_groups_norm_mrope_store_segments_kernel"),
    )
    for source, name in kernel_names:
        node, function_source = _function(source, name)
        arguments = {argument.arg for argument in node.args.args}
        assert {"source_row_map_ptr", "num_source_rows", "USE_SOURCE_ROW_MAP"} <= arguments
        assert "source_row_map_ptr +" in function_source
        assert "num_source_rows" in function_source
        call = _kernel_call(source, name)
        argument_names = [argument.arg for argument in node.args.args]
        supplied = set(argument_names[: len(call.args)])
        supplied.update(keyword.arg for keyword in call.keywords if keyword.arg)
        assert arguments <= supplied

    _, scalar = _function(_QSA_SOURCE, "_compress_qsa_groups_kernel")
    assert "raw_keys_ptr + safe_source_row * stride_raw_row" in scalar
    assert "safe_first_source_row * stride_raw_positions_row" in scalar
    assert "compressor_state_cache_ptr" in scalar
    assert "rope_cache_ptr" in scalar

    _, tiled = _function(_QSA_SOURCE, "_compress_qsa_groups_norm_mrope_store_kernel")
    assert "safe_source_row[:, None] * stride_raw_row" in tiled
    assert "safe_first_source_row * stride_raw_positions_row" in tiled
    assert "safe_compressor_state_block.to(tl.int64)[:, None]" in tiled
    assert "safe_compressor_state_block.to(tl.int64) * stride_rope_block" in tiled

    _, segmented = _function(
        _SEGMENT_SOURCE,
        "_compress_qsa_groups_norm_mrope_store_segments_kernel",
    )
    assert "source_base = raw_keys_ptr + source_row.to(tl.int64) * stride_raw_row" in segmented
    assert "source_row.to(tl.int64) * stride_raw_positions_row" in segmented
    assert "state_block.to(tl.int64) * stride_compressor_state_block" in segmented
    assert "state_block.to(tl.int64) * stride_rope_block" in segmented


@_requires_projection_row_map
def test_position_rows_are_remapped_only_for_raw_rope_positions() -> None:
    for source, name in (
        (_QSA_SOURCE, "qsa_compress_groups_with_ratio"),
        (_QSA_SOURCE, "_validate_qsa_compression_inputs"),
    ):
        _, function_source = _function(source, name)
        assert (
            "position_rows = source_rows if source_row_map is not None and rope_cache is not None else rows"
            in function_source
        )


@_requires_projection_row_map
def test_packed_pcp_rows_bypass_the_legacy_position_rank_guard() -> None:
    assert "packed_rows is not None or rope_position_cache is None or positions.ndim in (1, 2)" in _MODEL_QSA_SOURCE


@pytest.mark.parametrize("packed", [False, True])
def test_segmented_source_rows_and_short_vectors(packed):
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
        "_compress_qsa_groups_norm_mrope_store_segments_kernel": kernel,
    }
    exec(compile(tree, "<segmented-wrapper>", "exec"), namespace)
    launch = namespace[wrapper]
    rows, sources = 3, 2
    payload = None
    if packed:
        # Use the producer's width and check the consumer's views at the launch boundary.
        producer = _ROOT / "vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py"
        width_fn, _ = _function(producer.read_text(encoding="utf-8"), "_index_payload_width")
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
    offset = call.kwargs["RAW_POSITION_OFFSET"]
    if packed:
        key_view, position_view = call.args[:2]
        assert offset == keys.view(torch.int32).shape[1]
        assert torch.equal(key_view[:, 0, :128], keys)
        assert torch.equal(position_view[:, offset:], positions)
    else:
        assert offset == 0
