# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.attention.dsa_v1 import AscendDSAImpl
from vllm_ascend.models.deepseek_v4 import dspark as dspark_module
from vllm_ascend.models.deepseek_v4.dspark import DeepseekV4DSparkModel


@pytest.mark.parametrize("context_only", [False, True])
def test_draft_constructor_shares_and_reserves_oproj_buffers(monkeypatch, context_only):
    config = SimpleNamespace(
        hc_mult=4,
        hidden_size=8,
        vocab_size=32,
        draft_vocab_size=None,
        dspark_block_size=6,
        dspark_target_layer_ids=[37, 38, 39],
        dspark_markov_rank=4,
        num_hidden_layers=40,
        n_mtp_layers=3,
        head_dim=4,
        rms_norm_eps=1e-6,
        hc_eps=1e-5,
        quantization_config={"quant_method": "fp8"},
    )
    quant_config = object()
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            prefill_context_kv_only=context_only,
            draft_model_config=SimpleNamespace(hf_config=config),
        ),
        model_config=SimpleNamespace(dtype=torch.float16),
        quant_config=quant_config,
    )
    draft_impls = []

    def layer(*args, **kwargs):
        result = torch.nn.Module()
        result.use_sequence_parallel_moe = False
        impl = MagicMock(spec=AscendDSAImpl)
        draft_impls.append(impl)
        cache = torch.nn.Module()
        cache.impl = impl
        cache.uses_dspark_rope = False
        result.self_attn = SimpleNamespace(
            kv_norm=torch.nn.Identity(),
            dsa_attn=SimpleNamespace(dsa_attn=cache, rope_update_layer_names=None),
            rotary_emb=SimpleNamespace(layername=f"layer-{len(draft_impls)}"),
        )
        return result

    monkeypatch.setattr(dspark_module, "DeepseekV4DecoderLayer", layer)
    monkeypatch.setattr(dspark_module, "VocabParallelEmbedding", lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(dspark_module, "MergedColumnParallelLinear", lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(dspark_module, "ColumnParallelLinear", lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(dspark_module, "RMSNorm", lambda *a, **kw: torch.nn.Identity())
    with (
        patch.object(dspark_module, "DSparkMarkovHead", autospec=True, return_value=torch.nn.Identity()),
        patch.object(dspark_module, "DSparkConfidenceHead", autospec=True, return_value=torch.nn.Identity()),
    ):
        model = DeepseekV4DSparkModel(vllm_config=vllm_config, prefix="model")

    if context_only:
        expected = {model.main_proj, model.main_norm, model.context_wkv_proj}
        for draft_layer in model.layers.values():
            expected.update((draft_layer.self_attn.kv_norm, draft_layer.self_attn.dsa_attn.dsa_attn))
        assert set(model.context_kv_modules()) == expected

    assert model._rope_layers == ["layer-1", "layer-2", "layer-3"]
    assert len(draft_impls) == 3
    for i, (layer, impl) in enumerate(zip(model.layers.values(), draft_impls, strict=True)):
        wrapper = layer.self_attn.dsa_attn
        assert wrapper.rope_update_layer_names == (model._rope_layers if not context_only and i == 0 else None)
        assert wrapper.dsa_attn.uses_dspark_rope == (not context_only)
        if context_only:
            impl.reserve_oproj_buffers.assert_not_called()
            continue
        assert impl._oproj_buffer_pool is model._oproj_buffer_pool
        impl.reserve_oproj_buffers.assert_called_once_with(
            torch.device(dspark_module.current_platform.device_type), torch.float16
        )


def test_context_wkv_weights_are_duplicated_by_layer():
    weights = [
        ("mtp.0.attn.wkv.weight", torch.arange(4)),
        ("mtp.1.attn.wq_a.weight", torch.arange(3)),
        ("mtp.2.attn.wkv.scale", torch.tensor(0.5)),
        ("mtp.3.attn.wkv.weight", torch.arange(2)),
    ]

    duplicated = list(
        dspark_module._duplicate_context_wkv_weights(
            weights,
            num_layers=3,
        )
    )

    assert [name for name, _ in duplicated] == [
        "mtp.0.attn.wkv.weight",
        "context_wkv_proj.weight",
        "mtp.1.attn.wq_a.weight",
        "mtp.2.attn.wkv.scale",
        "context_wkv_proj.scale",
        "mtp.3.attn.wkv.weight",
    ]

    assert duplicated[1][1].shard_id == 0
    assert duplicated[4][1].shard_id == 2

    # detach() does not copy storage.
    assert duplicated[0][1].data_ptr() == duplicated[1][1].data_ptr()
    assert duplicated[3][1].data_ptr() == duplicated[4][1].data_ptr()


def test_context_kv_uses_one_stacked_wkv_projection(monkeypatch):
    projection_calls = []
    rope = object()

    stacked_output = torch.arange(
        24,
        dtype=torch.float32,
    ).view(2, 12)

    class StackedProjection:
        def __call__(self, context_states):
            projection_calls.append(context_states)
            return stacked_output

    attns = [
        SimpleNamespace(
            name=f"attn-{i}",
            rotary_emb=SimpleNamespace(layername=f"layer-{i}"),
        )
        for i in range(3)
    ]

    monkeypatch.setattr(
        dspark_module,
        "get_cos_and_sin_dsa",
        lambda positions, layer_names: rope,
    )

    layers = {
        "40": SimpleNamespace(self_attn=attns[0]),
        "41": SimpleNamespace(self_attn=attns[1]),
        "42": SimpleNamespace(self_attn=attns[2]),
    }

    projected = []
    stored = []

    model = SimpleNamespace(
        context_wkv_proj=StackedProjection(),
        num_dspark_layers=3,
        config=SimpleNamespace(head_dim=4),
        layers=layers,
        _rope_layers=[attn.rotary_emb.layername for attn in attns],
    )

    def project_shared_kv(kv, positions, attn, rope=None):
        projected.append((kv.clone(), positions, attn, rope))
        return kv.unsqueeze(1)

    def store_standard_swa_kv(shared_kv, slot_mapping, attn):
        stored.append(
            (
                shared_kv.clone(),
                slot_mapping,
                attn,
            )
        )

    model._project_shared_kv = project_shared_kv
    model._store_standard_swa_kv = store_standard_swa_kv

    context_states = torch.zeros(2, 5)
    positions = torch.tensor([7, 8])

    slot_mappings = [
        torch.tensor([0, 1]),
        None,
        torch.tensor([4, 5]),
    ]

    DeepseekV4DSparkModel.precompute_and_store_context_kv(
        model,
        context_states,
        positions,
        slot_mappings,
    )

    assert len(projection_calls) == 1
    assert projection_calls[0] is context_states

    assert len(projected) == 2
    assert len(stored) == 2

    expected = stacked_output.view(2, 3, 4)

    torch.testing.assert_close(
        projected[0][0],
        expected[:, 0],
    )
    torch.testing.assert_close(
        projected[1][0],
        expected[:, 2],
    )
    assert projected[0][3] is rope
    assert projected[1][3] is rope

    assert stored[0][1] is slot_mappings[0]
    assert stored[1][1] is slot_mappings[2]


def test_context_kv_profiles_stacked_projection_without_slot_mappings():
    projection_calls = []

    class StackedProjection:
        def __call__(self, context_states):
            projection_calls.append(context_states)
            return torch.zeros(2, 12)

    model = SimpleNamespace(
        context_wkv_proj=StackedProjection(),
        num_dspark_layers=3,
        config=SimpleNamespace(head_dim=4),
        layers={str(layer_idx): SimpleNamespace(self_attn=SimpleNamespace()) for layer_idx in range(3)},
    )

    def fail_project_shared_kv(*_):
        raise AssertionError("KV preparation must be skipped without slot mappings")

    def fail_store_standard_swa_kv(*_):
        raise AssertionError("KV cache writes must be skipped without slot mappings")

    model._project_shared_kv = fail_project_shared_kv
    model._store_standard_swa_kv = fail_store_standard_swa_kv

    context_states = torch.zeros(2, 5)
    DeepseekV4DSparkModel.precompute_and_store_context_kv(
        model,
        context_states,
        torch.tensor([7, 8]),
    )

    assert len(projection_calls) == 1
    assert projection_calls[0] is context_states
