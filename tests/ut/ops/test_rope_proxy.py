# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops import rope_dsv4
from vllm_ascend.ops.rope_dsv4 import (
    _ROPE_STATE,
    ComplexExpRotaryEmbedding,
    RopeDataProxy,
    get_cos_and_sin_dsa,
    get_full_cos_and_sin_dsa_for_layer,
)


def test_full_rope_lookup_resolves_exact_layer_config(monkeypatch):
    first = (torch.randn(4, 1, 1, 8), torch.randn(4, 1, 1, 8))
    second = (torch.randn(4, 1, 1, 8), torch.randn(4, 1, 1, 8))
    monkeypatch.setattr(
        rope_dsv4._ROPE_STATE,
        "layer_info",
        {
            "model.layers.0.self_attn.attn": ("base", ["default"]),
            "model.layers.2.self_attn.attn": ("compressed", ["default"]),
        },
    )
    monkeypatch.setattr(
        rope_dsv4._ROPE_STATE,
        "full_rope_cache",
        {"base": first, "compressed": second},
    )

    actual = get_full_cos_and_sin_dsa_for_layer("model.layers.2.self_attn.attn")

    assert actual[0] is second[0]
    assert actual[1] is second[1]
    with pytest.raises(KeyError, match="not registered"):
        get_full_cos_and_sin_dsa_for_layer("missing")


def test_rope_runtime_views_reuse_alternating_row_counts(monkeypatch):
    state = rope_dsv4.RopeGlobalState()
    monkeypatch.setattr(rope_dsv4, "_ROPE_STATE", state)
    table = torch.arange(32, dtype=torch.float32).view(8, 1, 1, 4)
    state.full_rope_cache["base"] = (table, -table)
    state.registry_summary["base"] = {"default"}
    state.layer_info["layer"] = ("base", ["default"])
    state.runtime_buffer["base"] = {"default": (torch.empty_like(table), torch.empty_like(table))}

    first, _ = get_cos_and_sin_dsa(torch.tensor([1, 2]), use_cache=True)
    second, _ = get_cos_and_sin_dsa(torch.tensor([0, 1, 2, 3]), use_cache=True)
    repeat, sine = get_cos_and_sin_dsa(torch.tensor([4, 5]), use_cache=True)

    assert first["layer"] is repeat["layer"]
    assert second["layer"].shape[0] == 4
    torch.testing.assert_close(repeat["layer"], table[4:6])
    torch.testing.assert_close(sine["layer"], -table[4:6])


def test_rope_runtime_views_reuse_draft_list_buffers(monkeypatch):
    state = rope_dsv4.RopeGlobalState()
    monkeypatch.setattr(rope_dsv4, "_ROPE_STATE", state)
    monkeypatch.setattr(rope_dsv4, "current_platform", SimpleNamespace(device_type="cpu"))
    draft = SimpleNamespace(num_scheduled_spec_tokens=0)
    cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(
            uses_target_hidden_states=True, num_speculative_tokens=3, speculator_config=draft
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        num_scheduled_spec_tokens=0,
    )

    def register(name):
        ComplexExpRotaryEmbedding(cfg, name, 8, 8, 16, 10000, 1, apply_yarn_scaling=False)

    register("prefill")
    key, _ = state.layer_info["prefill"]
    target = state.runtime_buffer[key]["default"]
    assert not state.spec_runtime_buffer.get(key)
    positions = torch.tensor([1, 2])
    target_views = get_cos_and_sin_dsa(positions, use_cache=True)
    for view, table in zip(target_views, state.full_rope_cache[key], strict=True):
        torch.testing.assert_close(view["prefill"], table[positions])

    # A drafter can register the same RoPE config after a context-only worker.
    draft.num_scheduled_spec_tokens = 3
    register("decode")
    buffers = state.spec_runtime_buffer[key]["default"]
    register("decode.1")
    assert state.runtime_buffer[key]["default"] is target
    assert state.spec_runtime_buffer[key]["default"] is buffers
    first = get_cos_and_sin_dsa(positions, use_cache=True, draft_index=1)
    last = get_cos_and_sin_dsa(positions, use_cache=True, draft_index=3)
    repeat = get_cos_and_sin_dsa(torch.tensor([4, 5]), use_cache=True, draft_index=1)
    for i, table in enumerate(state.full_rope_cache[key]):
        assert len(buffers[i]) == 3
        assert first[i]["decode"] is repeat[i]["decode"]
        assert first[i]["decode"] is not target_views[i]["prefill"]
        assert last[i]["decode"].data_ptr() == buffers[i][2].data_ptr()
        torch.testing.assert_close(last[i]["decode"], table[positions])
        torch.testing.assert_close(repeat[i]["decode"], table[4:6])


def test_plain_rope_disables_yarn_explicitly():
    dim = 8
    base = 10000
    actual = ComplexExpRotaryEmbedding.precompute_freqs_cis(
        dim,
        seqlen=65536,
        original_seq_len=4096,
        apply_yarn_scaling=False,
        base=base,
        factor=16,
        beta_fast=32,
        beta_slow=1,
    )
    expected = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    torch.testing.assert_close(actual, expected)


# ──────────────────────────────────────────────
# Equivalence: pad_to + slice  vs  pad-positions + gather + slice
# ──────────────────────────────────────────────


def _gather_rope(
    positions: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
) -> tuple[RopeDataProxy, RopeDataProxy]:
    """Index ``rope_cos`` / ``rope_sin`` by ``positions`` and wrap in ``RopeDataProxy``.

    This mirrors what ``get_cos_and_sin_dsa`` does internally — lookup the
    RoPE table at the given positions — without depending on the global
    ``_ROPE_STATE`` singleton.
    """
    cos_t = rope_cos[positions]  # [N, 1, 1, D]
    sin_t = rope_sin[positions]
    data_map = {"_test": {"default": (cos_t, sin_t)}}
    return RopeDataProxy(data_map, is_cos=True), RopeDataProxy(data_map, is_cos=False)


def _extract_tensor(proxy: RopeDataProxy) -> torch.Tensor:
    """Extract the raw tensor from a singled-group proxy for comparison."""
    for groups in proxy._data.values():
        for tensors in groups.values():
            return tensors[proxy.idx]
    raise AssertionError("empty proxy")


def _tp_params(num_input_tokens: int, tp_size: int):
    """Yield ``(tp_rank, local_start, local_end, num_tokens_pad)`` for each TP rank."""
    num_tokens_pad = ((num_input_tokens + tp_size - 1) // tp_size) * tp_size
    tokens_per_rank = num_tokens_pad // tp_size
    for tp_rank in range(tp_size):
        local_start = tp_rank * tokens_per_rank
        local_end = local_start + tokens_per_rank
        yield tp_rank, local_start, local_end, num_tokens_pad


class TestEquivalenceWithGatherSemantics:
    """Verify that ``proxy.pad_to(N)[s:e]`` is semantically equivalent to
    the original ``get_cos_and_sin_dsa`` approach of padding positions first.
    """

    # (num_input_tokens, tp_size)
    CASES = [
        (32, 8),
        (33, 8),
        (39, 8),
        (40, 8),
        (45, 8),
        (1, 2),
        (2, 4),
        (7, 8),
        (100, 16),
        (102, 16),
    ]

    def test_all_cases(self):
        for num_input_tokens, tp_size in self.CASES:
            self._run_equivalence(num_input_tokens, tp_size)

    def _run_equivalence(self, num_input_tokens: int, tp_size: int):
        """Run the equivalence check for one (N, tp_size) combination."""
        max_pos = num_input_tokens + tp_size + 5  # rope table large enough
        rotary_dim = 32
        rng = torch.Generator().manual_seed(42)
        rope_cos = torch.randn(max_pos, 1, 1, rotary_dim, generator=rng)
        rope_sin = torch.randn(max_pos, 1, 1, rotary_dim, generator=rng)
        input_positions = torch.randint(0, max_pos - 1, (num_input_tokens,), generator=rng)

        # Gather from UNPADDED positions — this is what the optimised path does.
        ref_cos_proxy, ref_sin_proxy = _gather_rope(input_positions, rope_cos, rope_sin)

        for tp_rank, local_start, local_end, num_tokens_pad in _tp_params(num_input_tokens, tp_size):
            # ── Original path: pad positions → gather → slice ──
            padded_pos = torch.nn.functional.pad(input_positions, (0, num_tokens_pad - num_input_tokens), value=0)
            orig_cos_p, orig_sin_p = _gather_rope(padded_pos, rope_cos, rope_sin)
            orig_cos = _extract_tensor(orig_cos_p[local_start:local_end])
            orig_sin = _extract_tensor(orig_sin_p[local_start:local_end])

            # ── Optimised path: gather → pad_to → slice ──
            opt_cos_p = ref_cos_proxy.pad_to(num_tokens_pad)
            opt_sin_p = ref_sin_proxy.pad_to(num_tokens_pad)
            opt_cos = _extract_tensor(opt_cos_p[local_start:local_end])
            opt_sin = _extract_tensor(opt_sin_p[local_start:local_end])

            # ── Compare ──
            # Real-token region: exact match expected.
            real_end = min(local_end, num_input_tokens) - local_start
            if real_end > 0:
                assert torch.equal(orig_cos[:real_end], opt_cos[:real_end]), (
                    f"cos mismatch in real region, N={num_input_tokens}, tp_size={tp_size}, rank={tp_rank}"
                )
                assert torch.equal(orig_sin[:real_end], opt_sin[:real_end]), (
                    f"sin mismatch in real region, N={num_input_tokens}, tp_size={tp_size}, rank={tp_rank}"
                )


def test_get_cos_and_sin_filters_configs_by_layer(monkeypatch):
    names, configs, tables = _dspark_rope_tables(monkeypatch, shared_config=False)
    positions = torch.tensor([1, 3], device="cpu")
    cos, sin = get_cos_and_sin_dsa(positions, layer_names="mtp.0.self_attn.swa_cache")

    assert set(cos._data) == set(sin._data) == {configs[0]}
    expected = tables[configs[0]][positions]
    assert torch.equal(cos[names[0]], expected)
    assert torch.equal(sin[names[0]], -expected)


def _dspark_rope_tables(monkeypatch, shared_config):
    names = [f"mtp.{i}.self_attn.attn" for i in range(3)]
    configs = ["first", "first" if shared_config else "second", "first"]
    tables = {
        key: torch.arange(24, dtype=torch.float32, device="cpu").view(6, 1, 1, 4) + offset
        for key, offset in [("first", 0), ("second", 100), ("unused", 200)]
    }
    monkeypatch.setattr(_ROPE_STATE, "full_rope_cache", {key: (table, -table) for key, table in tables.items()})
    monkeypatch.setattr(_ROPE_STATE, "registry_summary", {key: {"default"} for key in tables})
    monkeypatch.setattr(_ROPE_STATE, "layer_info", {name: (key, ["default"]) for name, key in zip(names, configs)})
    return names, configs, tables


def test_dspark_query_rope_refreshes_once_per_forward(monkeypatch):
    from vllm_ascend.ops import dsa

    names, configs, tables = _dspark_rope_tables(monkeypatch, shared_config=False)
    target = {key: {"default": (torch.zeros_like(t), torch.zeros_like(t))} for key, t in tables.items()}
    draft = {key: {"default": ([torch.empty_like(t)], [torch.empty_like(t)])} for key, t in tables.items()}
    monkeypatch.setattr(_ROPE_STATE, "runtime_buffer", target)
    monkeypatch.setattr(_ROPE_STATE, "spec_runtime_buffer", draft)
    monkeypatch.setattr(_ROPE_STATE, "runtime_views", {})
    positions = torch.tensor([1, 3], device="cpu")
    hidden = torch.zeros(2, 4, device="cpu")
    gather = Mock(wraps=torch.gather)
    monkeypatch.setattr(torch, "gather", gather)
    cos, sin = rope_dsv4.get_dspark_rope_views(names, len(positions))
    gather.assert_not_called()

    def check_rope(hidden_states, output, name):
        table = tables[_ROPE_STATE.layer_info[name][0]]
        torch.testing.assert_close(cos[name], table[positions])
        torch.testing.assert_close(sin[name], -table[positions])

    monkeypatch.setattr(dsa, "dsa_forward", check_rope)
    wrappers = [SimpleNamespace(prefix=name, rope_update_layer_names=None) for name in names]
    wrappers[0].rope_update_layer_names = names
    for step in (1, 2):
        for wrapper in wrappers:
            dsa.AscendDeepseekSparseAttention.forward(wrapper, positions, hidden)
        assert gather.call_count == 2 * len(set(configs)) * step
        positions.add_(1)
    assert all(not buf.any() for groups in target.values() for buf in groups["default"])


@pytest.mark.parametrize("shared_config", [True, False])
def test_dspark_context_rope_reuses_all_layer_configs(monkeypatch, shared_config):
    from vllm_ascend.models.deepseek_v4 import dspark

    names, configs, tables = _dspark_rope_tables(monkeypatch, shared_config)
    positions = torch.tensor([1, 3], device="cpu")
    states = torch.zeros(2, 4, device="cpu")
    slots = [torch.tensor([i, i + 1], device="cpu") for i in range(3)]
    layers = {
        name: SimpleNamespace(self_attn=SimpleNamespace(rotary_emb=SimpleNamespace(layername=name))) for name in names
    }
    head_dim = 4
    stacked_kv = torch.arange(
        states.shape[0] * len(layers) * head_dim,
        dtype=torch.float32,
        device="cpu",
    ).view(states.shape[0], -1)
    per_layer_kv = stacked_kv.view(states.shape[0], len(layers), head_dim)
    lookup = Mock(wraps=get_cos_and_sin_dsa)
    monkeypatch.setattr(dspark, "get_cos_and_sin_dsa", lookup)
    seen = []

    def project(kv, input_positions, attn, rope):
        assert input_positions is positions
        cos, sin = rope
        assert set(cos._data) == set(configs)
        assert set(sin._data) == set(configs)
        name = attn.rotary_emb.layername
        layer_idx = names.index(name)
        torch.testing.assert_close(kv, per_layer_kv[:, layer_idx])
        table = tables[configs[layer_idx]]
        assert torch.equal(cos[name], table[positions])
        assert torch.equal(sin[name], -table[positions])
        seen.append(rope)
        return kv

    model = SimpleNamespace(
        _rope_layers=names,
        context_wkv_proj=Mock(return_value=stacked_kv),
        num_dspark_layers=len(layers),
        config=SimpleNamespace(head_dim=head_dim),
        layers=layers,
        _project_shared_kv=Mock(side_effect=project),
        _store_standard_swa_kv=Mock(),
    )
    dspark.DeepseekV4DSparkModel.precompute_and_store_context_kv(model, states, positions, slots)

    model.context_wkv_proj.assert_called_once_with(states)
    lookup.assert_called_once_with(positions, layer_names=names)
    assert len(seen) == len(layers)
    assert all(rope is seen[0] for rope in seen)
    assert model._store_standard_swa_kv.call_count == len(layers)
    for layer_idx, (call, slot, layer) in enumerate(
        zip(model._store_standard_swa_kv.call_args_list, slots, layers.values())
    ):
        torch.testing.assert_close(call.args[0], per_layer_kv[:, layer_idx])
        assert call.args[1] is slot
        assert call.args[2] is layer.self_attn


@pytest.mark.parametrize("use_tq", [False, True])
@pytest.mark.parametrize("formatted_slots", [False, True])
def test_dspark_turboquant_context_cache_uses_rotated_basis(monkeypatch, use_tq, formatted_slots):
    from vllm_ascend.attention.dsa_v1 import AscendDSAImpl
    from vllm_ascend.models.deepseek_v4 import dspark
    from vllm_ascend.models.layer.attention.layer import DSAAttention
    from vllm_ascend.ops.dsa import AscendDeepseekSparseAttention

    shared_kv = torch.zeros(2, 1, 8)
    rotated_kv = torch.ones_like(shared_kv)
    slots = torch.tensor([0, 9], dtype=torch.int32)
    slot_pairs = torch.tensor([[0, 0], [1, 1]], dtype=torch.int32)
    if formatted_slots:
        slots = slot_pairs
    cache = torch.empty(2, 8, 1, 8, dtype=torch.bfloat16)
    transform = SimpleNamespace(forward=Mock(return_value=rotated_kv))
    # Use the real wrapper hierarchy; the transform belongs to the backend
    # implementation and is not forwarded by either nn.Module wrapper.
    wrapper = AscendDeepseekSparseAttention.__new__(AscendDeepseekSparseAttention)
    torch.nn.Module.__init__(wrapper)
    wrapper.dsa_attn = DSAAttention.__new__(DSAAttention)
    torch.nn.Module.__init__(wrapper.dsa_attn)
    impl = AscendDSAImpl.__new__(AscendDSAImpl)
    impl.turboquant = transform if use_tq else None
    wrapper.dsa_attn.impl = impl
    attn = SimpleNamespace(dsa_attn=wrapper)
    swa_layer = SimpleNamespace(block_size=8, kv_cache=cache)
    attn.dsa_attn.swa_cache_layer = swa_layer
    plan = SimpleNamespace(
        format_dsa_slot_mapping=Mock(return_value=slot_pairs),
        dsa_kv_compress_scatter=Mock(),
    )
    impl.get_kv_plan = Mock(return_value=plan)
    writer = Mock()
    from vllm_ascend.attention import dsa_attn_kv_plan

    monkeypatch.setattr(dsa_attn_kv_plan, "get_dsa_attn_kv_plan", lambda _: plan)
    monkeypatch.setattr(dsa_attn_kv_plan, "write_dsa_cache", writer)

    model = SimpleNamespace(vllm_config=SimpleNamespace())
    dspark.DeepseekV4DSparkModel._store_standard_swa_kv(model, shared_kv, slots, attn)

    if use_tq:
        transform.forward.assert_called_once_with(shared_kv)
        writer.assert_called_once()
        write_args = writer.call_args.args
        assert write_args[0] is cache
        assert write_args[1] is rotated_kv
        torch.testing.assert_close(write_args[2], slot_pairs)
        if formatted_slots:
            impl.get_kv_plan.assert_not_called()
            plan.format_dsa_slot_mapping.assert_not_called()
        else:
            impl.get_kv_plan.assert_called_once_with()
            plan.format_dsa_slot_mapping.assert_called_once_with(slots, swa_layer.block_size)
        plan.dsa_kv_compress_scatter.assert_not_called()
    else:
        transform.forward.assert_not_called()
        writer.assert_not_called()
        impl.get_kv_plan.assert_not_called()
        plan.dsa_kv_compress_scatter.assert_called_once()
        write_args = plan.dsa_kv_compress_scatter.call_args.args
        assert write_args[0] is cache
        assert write_args[1] is shared_kv
        torch.testing.assert_close(write_args[2], slot_pairs)


@pytest.mark.parametrize("pos_mode", ["int64", "int32", "strided_int64", "int16"])
def test_rope_use_cache_uses_index_select_for_1d_positions(monkeypatch, pos_mode):
    state = rope_dsv4.RopeGlobalState()
    monkeypatch.setattr(rope_dsv4, "_ROPE_STATE", state)
    table = torch.arange(64, dtype=torch.float32).view(16, 1, 1, 4)
    state.full_rope_cache["base"] = (table, -table)
    state.registry_summary["base"] = {"default"}
    state.layer_info["layer"] = ("base", ["default"])
    target_cos = torch.empty_like(table)
    target_sin = torch.empty_like(table)
    state.runtime_buffer["base"] = {"default": (target_cos, target_sin)}

    if pos_mode == "int32":
        positions = torch.tensor([3, 1, 7, 0], dtype=torch.int32)
    elif pos_mode == "int16":
        positions = torch.tensor([3, 1, 7, 0], dtype=torch.int16)
    elif pos_mode == "strided_int64":
        positions = torch.tensor([3, 99, 1, 98, 7, 97, 0, 96], dtype=torch.int64)[::2]
    else:
        positions = torch.tensor([3, 1, 7, 0], dtype=torch.int64)

    index_select_spy = Mock(wraps=torch.index_select)
    gather_spy = Mock(wraps=torch.gather)
    monkeypatch.setattr(torch, "index_select", index_select_spy)
    monkeypatch.setattr(torch, "gather", gather_spy)

    out_cos, out_sin = get_cos_and_sin_dsa(positions, use_cache=True)
    assert index_select_spy.call_count == 2
    gather_spy.assert_not_called()

    cos_call, sin_call = index_select_spy.call_args_list
    if pos_mode == "int16":
        assert cos_call.args[2].dtype == torch.long
        assert sin_call.args[2].dtype == torch.long
    else:
        assert cos_call.args[2] is positions
        assert sin_call.args[2] is positions
    assert cos_call.kwargs["out"] is out_cos["layer"]
    assert sin_call.kwargs["out"] is out_sin["layer"]
    assert out_cos["layer"].data_ptr() == target_cos.data_ptr()
    assert out_sin["layer"].data_ptr() == target_sin.data_ptr()
    torch.testing.assert_close(out_cos["layer"], table[positions.to(torch.long)])
    torch.testing.assert_close(out_sin["layer"], -table[positions.to(torch.long)])


def test_rope_use_cache_index_select_empty_and_draft_buffer(monkeypatch):
    state = rope_dsv4.RopeGlobalState()
    monkeypatch.setattr(rope_dsv4, "_ROPE_STATE", state)
    table = torch.arange(32, dtype=torch.float32).view(8, 1, 1, 4)
    state.full_rope_cache["base"] = (table, -table)
    state.registry_summary["base"] = {"default"}
    state.layer_info["layer"] = ("base", ["default"])
    draft_cos = torch.empty_like(table)
    draft_sin = torch.empty_like(table)
    state.runtime_buffer["base"] = {"default": (torch.empty_like(table), torch.empty_like(table))}
    state.spec_runtime_buffer["base"] = {"default": ([draft_cos], [draft_sin])}

    index_select_spy = Mock(wraps=torch.index_select)
    monkeypatch.setattr(torch, "index_select", index_select_spy)

    empty_cos, empty_sin = get_cos_and_sin_dsa(torch.empty(0, dtype=torch.int32), use_cache=True)
    assert index_select_spy.call_count == 2
    assert empty_cos["layer"].shape == (0, 1, 1, 4)
    assert empty_sin["layer"].shape == (0, 1, 1, 4)

    positions = torch.tensor([2, 5, 1], dtype=torch.int64)
    out_cos, out_sin = get_cos_and_sin_dsa(positions, use_cache=True, draft_index=1)
    assert index_select_spy.call_count == 4
    assert out_cos["layer"].data_ptr() == draft_cos.data_ptr()
    assert out_sin["layer"].data_ptr() == draft_sin.data_ptr()
    torch.testing.assert_close(out_cos["layer"], table[positions])
    torch.testing.assert_close(out_sin["layer"], -table[positions])


def test_rope_use_cache_falls_back_to_gather_for_non_1d_positions(monkeypatch):
    state = rope_dsv4.RopeGlobalState()
    monkeypatch.setattr(rope_dsv4, "_ROPE_STATE", state)
    table = torch.arange(32, dtype=torch.float32).view(8, 1, 1, 4)
    state.full_rope_cache["base"] = (table, -table)
    state.registry_summary["base"] = {"default"}
    state.layer_info["layer"] = ("base", ["default"])
    state.runtime_buffer["base"] = {"default": (torch.empty_like(table), torch.empty_like(table))}

    index_select_spy = Mock(wraps=torch.index_select)
    gather_spy = Mock(wraps=torch.gather)
    monkeypatch.setattr(torch, "index_select", index_select_spy)
    monkeypatch.setattr(torch, "gather", gather_spy)

    positions = torch.tensor([[2], [5], [1]], dtype=torch.int64)
    out_cos, out_sin = get_cos_and_sin_dsa(positions, use_cache=True)
    assert gather_spy.call_count == 2
    index_select_spy.assert_not_called()
    torch.testing.assert_close(out_cos["layer"], table[positions.squeeze(-1)])
    torch.testing.assert_close(out_sin["layer"], -table[positions.squeeze(-1)])
