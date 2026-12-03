# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def wrappers():
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    names = {
        "_validate_rope_positions",
        "triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out",
        "triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out_fake",
    }
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: launches.append((grid, args, kwargs))

    ns = dict(torch=torch, get_vectorcore_num=lambda: 64, split_qkv_rmsnorm_mrope_kernel=Kernel())
    exec(compile(tree, str(source), "exec"), ns)
    return SimpleNamespace(
        real=ns["triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out"],
        fake=ns["triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out_fake"],
        launches=launches,
    )


def arguments(tokens, separate):
    main_width = 2 * 24 * 256 + 2 * 2 * 256
    index = torch.empty((tokens, 640), dtype=torch.bfloat16)
    return dict(
        projection=torch.empty((tokens, main_width if separate else main_width + 640), dtype=torch.bfloat16),
        q_weight=torch.zeros(256, dtype=torch.bfloat16),
        k_weight=torch.zeros(256, dtype=torch.bfloat16),
        index_q_weight=torch.zeros(128, dtype=torch.bfloat16),
        cos_sin=torch.empty((512, 64), dtype=torch.bfloat16),
        positions=torch.arange(tokens, dtype=torch.int64).repeat(3, 1),
        gate_output=torch.empty((tokens, 6144), dtype=torch.bfloat16),
        num_q_heads=24,
        num_kv_heads=2,
        head_size=256,
        index_num_q_heads=4,
        index_head_size=128,
        eps=1e-6,
        index_eps=1e-6,
        mrope_section=[11, 11, 10],
        rope_dim=64,
        index_projection=index if separate else None,
    )


@pytest.mark.parametrize("tokens", [0, 1, 17, 2048])
@pytest.mark.parametrize("separate", [False, True])
def test_real_and_fake_match_and_launch_without_materializing_projection(wrappers, tokens, separate):
    args = arguments(tokens, separate)
    actual, fake = wrappers.real(**args), wrappers.fake(**args)
    assert [tuple(t.shape) for t in actual] == [tuple(t.shape) for t in fake]
    assert actual[-1].shape == (tokens, 67)
    assert actual[-1].dtype == torch.int32
    assert len(wrappers.launches) == int(tokens > 0)
    if tokens:
        _, kernel_args, kwargs = wrappers.launches[0]
        assert kernel_args[0] is args["projection"]
        assert kwargs["SEPARATE_INDEXER_INPUT"] == separate
        assert kwargs["index_projection_ptr"] is (args["index_projection"] if separate else args["projection"])


@pytest.mark.parametrize("bad", ["width", "tokens", "dtype", "stride"])
def test_invalid_separate_projection_is_rejected_before_launch(wrappers, bad):
    args = arguments(17, True)
    if bad == "width":
        args["index_projection"] = torch.empty((17, 639), dtype=torch.bfloat16)
    elif bad == "tokens":
        args["index_projection"] = torch.empty((16, 640), dtype=torch.bfloat16)
    elif bad == "dtype":
        args["index_projection"] = args["index_projection"].float()
    else:
        args["index_projection"] = torch.empty((640, 17), dtype=torch.bfloat16).T
    with pytest.raises(ValueError, match="Separate QSA Indexer projection"):
        wrappers.real(**args)
    assert not wrappers.launches
