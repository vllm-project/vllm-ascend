# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.models.mistral_large5.config import NanoConfig
from vllm_ascend.models.mistral_large5.ops import causal_conv, combine_tokens, expert_shard, gdp_decode, route_tokens


@pytest.mark.parametrize("length", [2047, 2048, 2049])
def test_dense_mqa_context_bound(length):
    text = SimpleNamespace(hidden_size=3072, moe_latent_size=768, linear_num_householder=3, index_topk=2048)
    model = SimpleNamespace(
        hf_text_config=text,
        hf_config=SimpleNamespace(quantization_config={"quant_method": "modelopt"}),
        model_arch_config=SimpleNamespace(quantization_config={"quant_method": "modelopt"}),
        enforce_eager=True,
        dtype=torch.bfloat16,
        multimodal_config=SimpleNamespace(language_model_only=True),
        quantization=None,
        quantization_config=None,
        max_model_len=length,
    )
    if length > 2048:
        with pytest.raises(ValueError, match="max-model-len"):
            NanoConfig.verify_and_update_model_config(model)
        assert text.index_topk == 2048
    else:
        NanoConfig.verify_and_update_model_config(model)
        assert not hasattr(text, "index_topk")
        assert model.model_arch_config.quantization_config is None
        assert not hasattr(model.hf_config, "quantization_config")


def test_conv_chunk_boundary_preserves_raw_history():
    x = torch.arange(30).reshape(10, 3).float() / 10
    weight = torch.tensor([[1, 2, 3, 4], [-2, 3, 1, -4], [1, -1, 1, -1]], dtype=torch.float32)
    history = torch.zeros(3, 3)
    outputs = []
    for chunk in x.split([1, 7, 2]):
        output, history = causal_conv(chunk, history, weight)
        outputs.append(output)
    expected = F.conv1d(F.pad(x.T, (3, 0)), weight[:, None], groups=3)
    torch.testing.assert_close(torch.cat(outputs), F.silu(expected.T))
    torch.testing.assert_close(history, x[-3:].T)


def test_three_updates_apply_decay_once_and_read_after_last_update():
    gen = torch.Generator().manual_seed(17)
    q = torch.randn(2, 3, 128, generator=gen)
    k = torch.randn(2, 3, 3, 128, generator=gen)
    v = torch.randn(2, 3, 3, 64, generator=gen)
    state = torch.randn(2, 3, 64, 128, generator=gen)
    decay = -torch.rand(2, 3, generator=gen)
    beta = torch.rand(2, 3, 3, generator=gen)
    output, final = gdp_decode(q, k, v, decay, beta, state)

    # Independent matrix form S' = S (I - beta k k^T) + beta v k^T.
    expected = state.double() * decay.double().exp()[..., None, None]
    for step in range(3):
        key = k[:, :, step].double().unsqueeze(-1)
        key = key / (key.square().sum(-2, keepdim=True) + 1e-6).sqrt()
        strength = beta[:, :, step, None, None].double()
        transform = torch.eye(128) - strength * key @ key.mT
        expected = expected @ transform + strength * v[:, :, step, :, None].double() @ key.mT
    query = q.double() / (q.double().square().sum(-1, keepdim=True) + 1e-6).sqrt()
    readout = (expected @ query.unsqueeze(-1)).squeeze(-1) / 128**0.5
    torch.testing.assert_close(final, expected.float())
    torch.testing.assert_close(output, readout.float())


@pytest.mark.parametrize("projection,dim", [("w1", 0), ("w2", 1)])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_tp_shards_keep_whole_mx_groups(projection, dim, tp):
    weight = torch.arange(16 * 128, dtype=torch.uint8).view(16, 128)
    scale = torch.arange(16 * 8, dtype=torch.uint8).view(16, 8)
    shards = [expert_shard(weight, scale, projection, rank, tp) for rank in range(tp)]
    torch.testing.assert_close(torch.cat([w for w, _ in shards], dim), weight)
    torch.testing.assert_close(torch.cat([s for _, s in shards], dim), scale)


@pytest.mark.parametrize("groups,tp", [(3, 1), (4, 8)])
def test_bad_mx_group_layout(groups, tp):
    with pytest.raises(ValueError, match="MXFP4"):
        expert_shard(torch.zeros(8, 64, dtype=torch.uint8), torch.zeros(8, groups, dtype=torch.uint8), "w2", 0, tp)


def test_grouped_experts_restore_token_order_with_unused_experts():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    ids = torch.tensor([[3, 1], [1, 0], [-1, -1]])
    scores = torch.tensor([[0.25, 0.75], [0.6, 0.4], [0.0, 0.0]])
    grouped, order, ends = route_tokens(x, ids, 5)
    assert ends.tolist() == [3, 5, 5, 6, 6]
    gains = torch.tensor([2, 3, 5, 7, 11])
    result = grouped * gains.repeat_interleave(torch.diff(ends, prepend=ends.new_zeros(1)))[:, None]
    expected = x * (scores * gains[ids]).sum(1, keepdim=True)
    torch.testing.assert_close(combine_tokens(result, order, scores), expected)
