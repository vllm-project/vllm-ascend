from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.attention.mla_v1 import (
    AscendMLAImpl,
    _get_compiled_mla_output_gate,
    _update_mla_replay_metadata,
)


def _run_output_gate_forward(batch_mode, preprocess_path, gate_layout, compile_output_gate=False):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    num_tokens, hidden_size = 3, 4
    hidden = torch.ones(num_tokens, hidden_size)
    attention = torch.arange(1, num_tokens * hidden_size + 1, dtype=torch.float32).reshape_as(hidden)
    gate = torch.linspace(-3, 3, num_tokens * hidden_size).reshape_as(hidden)
    impl.num_heads = 2
    impl.v_head_dim = 2
    impl.kv_lora_rank = 2
    impl.use_output_gate = gate_layout != "none"
    impl.qkv_a_gate_fused = gate_layout == "fused"
    impl.g_proj = MagicMock(return_value=(gate, None)) if gate_layout == "standalone" else None
    impl.enable_mla_output_gate_compile = compile_output_gate
    impl.use_pcp = False
    impl.use_dcp = False
    impl.is_pcp_decode_sharded = False
    impl.enable_mlapo = False
    impl.fa_quant_layer = False
    impl.use_mla_rope = False
    impl.enable_kv_nz = False
    impl._decode_requires_current_kv = lambda _: False
    impl._prefill_requires_current_kv = lambda _: False
    impl._cache_requires_prolog_v3_writer = lambda _: preprocess_path == "prolog"
    impl._uses_strided_kv_adapter = lambda: preprocess_path == "strided"

    has_decode = batch_mode in ("decode", "mixed")
    has_prefill = batch_mode in ("prefill", "mixed")
    num_decode_tokens = num_tokens if batch_mode == "decode" else 1 if batch_mode == "mixed" else 0
    metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        num_decodes=1 if has_decode else 0,
        num_prefills=1 if has_prefill else 0,
        num_decode_tokens=num_decode_tokens,
        external_flashmla=None,
    )
    prefill = SimpleNamespace(q_nope=None, q_pe=None, k_nope=None, k_pe=None, value=None)
    prepared = (object() if has_decode else None, prefill if has_prefill else None)
    fused_gate = gate if gate_layout == "fused" else None
    impl._mla_preprocess = MagicMock(return_value=(*prepared, fused_gate))
    impl.mla_preprocess_prolog_v3 = MagicMock(return_value=prepared)
    impl._forward_prefill = MagicMock(return_value=attention[num_decode_tokens:])
    impl._forward_decode = MagicMock(return_value=attention[:num_decode_tokens])
    impl.o_proj = MagicMock(side_effect=lambda x, **_: (x, None))
    cache = torch.empty(2, 2, 4)
    if preprocess_path == "strided":
        cache = cache.transpose(0, 1)
    output = torch.empty_like(hidden)
    handwritten_gate = MagicMock(side_effect=lambda x, g: x.mul_(g.sigmoid()))
    compiled_gate = MagicMock(side_effect=lambda x, g: x.mul_(torch.sigmoid(g.float()).to(g.dtype)))
    with (
        patch("vllm_ascend.attention.mla_v1._EXTRA_CTX", SimpleNamespace(num_tokens=num_tokens)),
        patch("vllm_ascend.attention.mla_v1.maybe_save_kv_layer_to_connector"),
        patch("vllm_ascend.attention.mla_v1.flash_attention_gate", handwritten_gate),
        patch("vllm_ascend.attention.mla_v1._get_compiled_mla_output_gate", return_value=compiled_gate) as factory,
    ):
        result = impl.forward("layer", hidden, (cache, cache), metadata, output)

    assert result is output
    expected = attention if gate_layout == "none" else attention * torch.sigmoid(gate)
    return result, expected, impl, handwritten_gate, compiled_gate, factory


@pytest.mark.parametrize("batch_mode", ["decode", "prefill", "mixed"])
@pytest.mark.parametrize("preprocess_path", ["plain", "strided", "prolog"])
@pytest.mark.parametrize("gate_layout", ["standalone", "fused", "none"])
def test_mla_forward_preserves_output_gate_by_default(batch_mode, preprocess_path, gate_layout):
    if preprocess_path == "prolog" and gate_layout == "fused":
        pytest.skip("The prolog path does not support a QKV-A-fused gate")

    result, expected, impl, handwritten_gate, _, factory = _run_output_gate_forward(
        batch_mode, preprocess_path, gate_layout
    )

    torch.testing.assert_close(result, expected)
    if impl.g_proj is not None:
        impl.g_proj.assert_called_once()
    if gate_layout == "none":
        handwritten_gate.assert_not_called()
    else:
        handwritten_gate.assert_called_once()
    factory.assert_not_called()


@pytest.mark.parametrize("batch_mode", ["decode", "prefill", "mixed"])
def test_mla_forward_uses_compiled_output_gate_when_enabled(batch_mode):
    result, expected, _, handwritten_gate, compiled_gate, factory = _run_output_gate_forward(
        batch_mode, "plain", "standalone", compile_output_gate=True
    )

    torch.testing.assert_close(result, expected)
    factory.assert_called_once_with()
    compiled_gate.assert_called_once()
    handwritten_gate.assert_not_called()


def test_output_gate_compile_cache_options_and_formula():
    _get_compiled_mla_output_gate.cache_clear()
    options = {"graph_partition": False}
    compiled = MagicMock()
    try:
        with (
            patch("vllm_ascend.attention.mla_v1.maybe_disable_graph_partition", return_value=options),
            patch("vllm_ascend.attention.mla_v1.torch.compile", return_value=compiled) as compile_mock,
        ):
            assert _get_compiled_mla_output_gate() is compiled
            assert _get_compiled_mla_output_gate() is compiled
            compile_mock.assert_called_once()

        gate_fn = compile_mock.call_args.args[0]
        projected = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
        gate = torch.tensor([0.1234, -1.2345], dtype=torch.bfloat16)
        expected = projected * torch.sigmoid(gate.float()).to(gate.dtype)
        result = gate_fn(projected, gate)
        assert result is projected
        torch.testing.assert_close(result, expected)

        compile_kwargs = compile_mock.call_args.kwargs
        assert compile_kwargs["dynamic"] is True
        assert compile_kwargs["backend"] == "inductor"
        assert compile_kwargs["options"] == {
            "graph_partition": False,
            "npu_backend": "triton_experimental",
            "emulate_precision_casts": True,
        }
    finally:
        _get_compiled_mla_output_gate.cache_clear()


@pytest.mark.parametrize(
    "batch_mode,same_block_table_address",
    [("decode", True), ("decode", False), ("prefill", True), ("mixed", False)],
)
def test_update_mla_replay_metadata(batch_mode, same_block_table_address):
    captured_table = torch.tensor([[1, 1], [2, 2], [9, 9], [9, 9]])
    runtime_table = captured_table[:2] if same_block_table_address else torch.tensor([[5, 6], [7, 8]])
    runtime_seq_lens = torch.tensor([11, 12])
    has_decode = batch_mode in ("decode", "mixed")
    has_prefill = batch_mode in ("prefill", "mixed")
    captured = SimpleNamespace(
        decode=SimpleNamespace(
            block_table=captured_table,
            seq_lens=torch.tensor([1, 2, 0, 0]),
            seq_lens_list=[1, 2, 0, 0],
        )
        if has_decode
        else None,
        prefill=SimpleNamespace(name="captured") if has_prefill else None,
    )
    runtime = SimpleNamespace(
        decode=SimpleNamespace() if has_decode else None,
        prefill=SimpleNamespace(name="runtime") if has_prefill else None,
        block_tables=runtime_table,
        seq_lens=runtime_seq_lens,
    )
    no_copy = patch.object(torch.Tensor, "copy_", side_effect=AssertionError("same-address table was copied"))
    with (
        patch("vllm_ascend.attention.mla_v1.is_forward_context_available", return_value=True),
        patch(
            "vllm_ascend.attention.mla_v1.get_forward_context",
            return_value=SimpleNamespace(attn_metadata={"layer": runtime}),
        ),
        no_copy if same_block_table_address else nullcontext(),
    ):
        _update_mla_replay_metadata(captured, "layer")

    if has_prefill:
        assert captured.prefill is runtime.prefill
    if has_decode:
        assert captured.decode.seq_lens_list == [11, 12, 0, 0]
        torch.testing.assert_close(captured.decode.seq_lens, runtime_seq_lens)
        if same_block_table_address:
            torch.testing.assert_close(captured_table, torch.tensor([[1, 1], [2, 2], [9, 9], [9, 9]]))
        else:
            torch.testing.assert_close(captured_table[:2], runtime_table)
            torch.testing.assert_close(captured_table[2:], torch.zeros_like(captured_table[2:]))
