# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused cache staging retains physical slots, padding and shared BL pages."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _scope():
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/sfa_v1.py"
    nodes = ast.parse(source.read_text()).body
    names = {"_prepare_fused_sfa_cache", "_commit_fused_sfa_cache"}
    scope = {"torch": torch}

    def scatter(cache, values, slots):
        for i, slot in enumerate(slots.tolist()):
            if slot >= 0:
                cache[slot // cache.shape[1], slot % cache.shape[1], 0].copy_(values[i])

    scope["write_dsa_cache"] = scatter
    methods = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == "AscendSFAImpl").body
    selected = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name in names]
    selected += [
        n
        for n in methods
        if isinstance(n, ast.FunctionDef) and n.name in ("_sfa_preprocess_prolog_v3", "_sfa_preprocess_mlapo")
    ]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.Module(body=[future, *selected], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), scope)
    return scope


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 129])
@pytest.mark.parametrize("row_packed", [False, True])
def test_fused_writer_preserves_shared_cache_slots(dtype, num_tokens, row_packed):
    scope = _scope()
    prepare, commit = scope["_prepare_fused_sfa_cache"], scope["_commit_fused_sfa_cache"]
    raw = torch.full((5, 2, 128, 1, 576), -37, dtype=dtype)
    caches = (
        (raw[:, 1, ..., :512], raw[:, 1, ..., 512:])
        if row_packed
        else (
            torch.full((5, 128, 1, 512), -37, dtype=dtype),
            torch.full((5, 128, 1, 64), -37, dtype=dtype),
        )
    )
    slots = torch.arange(num_tokens, dtype=torch.int64) + 257
    if num_tokens > 1:
        slots[-1] = -1
    staged, indices = prepare(caches, slots, num_tokens)
    assert (staged is caches) is (not row_packed)
    if row_packed:
        assert staged[0].shape[0] == (num_tokens + 127) // 128
        torch.testing.assert_close(indices, torch.arange(num_tokens))
    else:
        assert indices is slots
    expected = [c.clone() for c in caches]
    for component, (target, scratch) in enumerate(zip(expected, staged)):
        values = torch.arange(num_tokens * target.shape[-1]).reshape(num_tokens, -1).to(dtype) + component
        for row, slot in enumerate(indices.tolist()):
            if slot >= 0:
                scratch[slot // 128, slot % 128, 0].copy_(values[row])
        for row, slot in enumerate(slots.tolist()):
            if slot >= 0:
                target[slot // 128, slot % 128, 0].copy_(values[row])
    commit(caches, staged, slots, num_tokens)
    for actual, wanted in zip(caches, expected):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    torch.testing.assert_close(raw[:, 0], torch.full_like(raw[:, 0], -37), rtol=0, atol=0)


@pytest.mark.parametrize("method", ["prolog_v3", "mlapo"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("quantized_indexer", [False, True])
@pytest.mark.parametrize("row_packed", [False, True])
def test_fused_preprocess_preserves_indexer_and_physical_main_slots(
    monkeypatch, method, dtype, quantized_indexer, row_packed
):
    scope = _scope()
    raw = torch.full((4, 2, 128, 1, 576), -37, dtype=dtype)
    main = (
        (raw[:, 1, ..., :512], raw[:, 1, ..., 512:])
        if row_packed
        else (
            torch.full((4, 128, 1, 512), -37, dtype=dtype),
            torch.full((4, 128, 1, 64), -37, dtype=dtype),
        )
    )
    indexer = (torch.full((4, 128, 1, 128), 23, dtype=torch.int8 if quantized_indexer else dtype),)
    if quantized_indexer:
        indexer += (torch.full((4, 128, 1, 1), 7, dtype=dtype),)
    before_indexer = [tensor.clone() for tensor in indexer]
    hidden = torch.zeros(3, 16, dtype=dtype)
    slots = torch.tensor([129, 2, -1], dtype=torch.int64)
    norm = SimpleNamespace(weight=torch.ones(512), variance_epsilon=1e-6)
    impl = SimpleNamespace(
        qk_rope_head_dim=64,
        kv_lora_rank=512,
        q_lora_rank=1536,
        local_num_heads=1,
        q_a_layernorm=norm,
        kv_a_layernorm=norm,
        use_rope=True,
        has_indexer=False,
        enable_sparse_sfa_c8=False,
        _quant_type=None,
        W_UK_T=torch.empty(1, 192, 512),
    )
    for name in (
        "weight_dq",
        "weight_uq_qr",
        "weight_dkv_kr",
        "wd_qkv",
        "deq_scale_qkv",
        "gamma1",
        "beta1",
        "wu_q",
        "qb_deq_scl",
        "gamma2",
        "quant_scale0",
        "quant_offset0",
        "quant_bias_qkv",
        "quant_scale1",
        "quant_offset1",
        "qb_qt_bias",
        "ctkv_scale",
        "q_nope_scale",
    ):
        setattr(impl, name, None)

    def write(nope, rope, indices):
        assert len(indices) == 3
        for row, slot in enumerate(indices.tolist()):
            if slot >= 0:
                nope[slot // 128, slot % 128, 0].fill_(row + 1)
                rope[slot // 128, slot % 128, 0].fill_(-row - 1)

    def prolog(**kwargs):
        write(kwargs["kv_cache"], kwargs["kr_cache"], kwargs["cache_index"])
        return torch.zeros(3, 1, 512), torch.zeros(3, 1, 64), None, None, None

    def mlapo(*args, **kwargs):
        write(args[11], args[12], args[13])
        kwargs["q_out0"].zero_()
        kwargs["q_out1"].zero_()

    impl._prolog_v3_op = prolog
    monkeypatch.setattr(torch.ops._C_ascend, "mla_preprocess", mlapo, raising=False)
    fn = scope["_sfa_preprocess_" + method].__get__(impl)
    extra = {"num_input_tokens": 3} if method == "mlapo" else {}
    fn(hidden, (*main, *indexer), torch.ones(3, 64), torch.zeros(3, 64), slots, **extra)
    for component, cache in enumerate(main):
        expected = torch.full_like(cache, -37)
        for row, slot in enumerate(slots.tolist()):
            if slot >= 0:
                expected[slot // 128, slot % 128, 0].fill_((row + 1) * (1 if component == 0 else -1))
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)
    for actual, expected in zip(indexer, before_indexer):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(raw[:, 0], torch.full_like(raw[:, 0], -37), rtol=0, atol=0)
