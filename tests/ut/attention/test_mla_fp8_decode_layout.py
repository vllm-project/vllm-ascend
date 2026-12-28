# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the FIA output-to-V-projection contract with token/head values."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm_ascend.attention.mla_v1 as mla_v1
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.mla_v1 import AscendMLAImpl, DecodeMLAPreprocessResult

BLOCK_SIZE = 128
LATENT_DIM = 512
ROPE_DIM = 64
PADDED_HEADS = 16
VALUE_DIM = 4
TOKEN_COUNTS = (1, 2, 4, 8, 16, 32)


class _FIAOutput:
    """Return the head-major FIA output requested by dense MLA."""

    def __init__(self, token_major: torch.Tensor):
        self.token_major = token_major
        self.kwargs: dict[str, object] = {}
        self.output: torch.Tensor | None = None

    def __call__(self, query, key, value, **kwargs):
        self.kwargs = kwargs
        layout = kwargs["input_layout"]
        assert layout in ("TND_NTD", "BNSD_NBSD")
        output = self.token_major.transpose(0, 1).contiguous()
        if layout == "BNSD_NBSD":
            output = output.unsqueeze(2)
        self.output = output
        return output, torch.empty(0, dtype=output.dtype)

    def out(self, query, key, value, **kwargs):
        output, _ = self(query, key, value, **kwargs)
        kwargs["out"][0].copy_(output)
        self.output = kwargs["out"][0]


def _make_decode(monkeypatch, num_tokens, speculative, num_heads, capturing):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.num_heads = num_heads
    impl.num_heads_padded = PADDED_HEADS
    impl.head_padding = PADDED_HEADS - num_heads
    impl.num_kv_heads = 1
    impl.kv_lora_rank = LATENT_DIM
    impl.qk_rope_head_dim = ROPE_DIM
    impl.v_head_dim = VALUE_DIM
    impl.sliding_window = None
    impl.speculative_config = (
        SimpleNamespace(use_eagle=lambda: False, uses_target_hidden_states=False) if speculative else None
    )
    impl.layer_name = "layer"
    impl.scale = 1.0

    # Each token/head has different values, and each head has its own V weight.
    tokens = torch.arange(num_tokens).view(-1, 1, 1) * 32
    heads = torch.arange(PADDED_HEADS).view(1, -1, 1) * 2
    features = torch.arange(LATENT_DIM).view(1, 1, -1) % VALUE_DIM
    token_major = (tokens + heads + features).to(torch.bfloat16)
    head_scale = (2 ** (torch.arange(num_heads) % 3)).to(torch.bfloat16)
    impl.W_UV = torch.zeros(num_heads, LATENT_DIM, VALUE_DIM, dtype=torch.bfloat16)
    for feature in range(VALUE_DIM):
        impl.W_UV[:, feature, feature] = head_scale
    expected = token_major[:, :num_heads, :VALUE_DIM] * head_scale.view(1, -1, 1)

    preprocess = DecodeMLAPreprocessResult(
        ql_nope=torch.zeros(num_tokens, num_heads, LATENT_DIM, dtype=torch.bfloat16),
        q_pe=torch.zeros(num_tokens, num_heads, ROPE_DIM, dtype=torch.bfloat16),
        k_nope=torch.zeros(1, BLOCK_SIZE, 1, LATENT_DIM, dtype=torch.bfloat16),
        k_pe=torch.zeros(1, BLOCK_SIZE, 1, ROPE_DIM, dtype=torch.bfloat16),
    )
    metadata = SimpleNamespace(
        attn_state=AscendAttentionState.DecodeOnly,
        causal=True,
        decode=SimpleNamespace(
            actual_seq_lengths_q=[num_tokens],
            seq_lens_list=[BLOCK_SIZE],
            block_table=torch.zeros(1, 1, dtype=torch.int32),
            attn_mask=torch.zeros(num_tokens, num_tokens, dtype=torch.bool),
        ),
    )
    fia = _FIAOutput(token_major)
    monkeypatch.setattr(mla_v1.torch_npu, "npu_fused_infer_attention_score_v2", fia)

    def transpose_batchmatmul(x, weight, *, perm_y):
        assert perm_y == (1, 0, 2)
        assert x.is_contiguous()
        assert x.shape == (num_heads, num_tokens, LATENT_DIM)
        return torch.bmm(x, weight).transpose(0, 1).contiguous()

    projection_op = MagicMock(side_effect=transpose_batchmatmul)
    monkeypatch.setattr(mla_v1.torch_npu, "npu_transpose_batchmatmul", projection_op)
    monkeypatch.setattr(
        mla_v1,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=capturing, is_draft_model=False, is_draft_model_prefill=False),
    )
    register_task = MagicMock(side_effect=lambda operation, kwargs, _provider: operation(**kwargs))
    if capturing:
        # CPU graph tests inspect the task registration contract, not NPU
        # workspace allocation or replay.
        monkeypatch.setattr(mla_v1, "get_capture_resource", MagicMock(return_value=object()))
        monkeypatch.setattr(mla_v1, "register_task", register_task)
    return impl, preprocess, metadata, expected, fia, register_task, projection_op


@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS)
@pytest.mark.parametrize("speculative", [False, True], ids=["ordinary", "speculative"])
@pytest.mark.parametrize("num_heads", [PADDED_HEADS, 12], ids=["no-padding", "padded-heads"])
@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "capture"])
def test_decode_preserves_token_head_values(monkeypatch, num_tokens, speculative, num_heads, capturing):
    impl, preprocess, metadata, expected, fia, register_task, projection_op = _make_decode(
        monkeypatch, num_tokens, speculative, num_heads, capturing
    )
    actual = impl._forward_decode(preprocess, BLOCK_SIZE, metadata)
    torch.testing.assert_close(actual.view_as(expected), expected, rtol=0, atol=0)
    projection_op.assert_called_once()
    projection_input, weight = projection_op.call_args.args
    assert weight is impl.W_UV
    assert projection_input.data_ptr() == fia.output.data_ptr()
    assert fia.kwargs["input_layout"] == ("TND_NTD" if speculative else "BNSD_NBSD")
    assert "query_quant_mode" not in fia.kwargs
    assert "dequant_scale_query" not in fia.kwargs

    if not capturing:
        return
    register_task.assert_called_once()
    operation, params, provider = register_task.call_args.args
    assert operation == fia.out
    assert params["input_layout"] == fia.kwargs["input_layout"]
    assert params["out"][0] is fia.output
    assert params["out"][0].shape[:2] == (PADDED_HEADS, num_tokens)
    resolved = provider.resolve({impl.layer_name: metadata})
    assert resolved["actual_seq_kvlen"][0] == metadata.decode.seq_lens_list[0]
    assert len(resolved["actual_seq_kvlen"]) == num_tokens
