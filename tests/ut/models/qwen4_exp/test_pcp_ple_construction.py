# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import gdn
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp import model
from vllm_ascend.ops import head_parallel


@pytest.mark.parametrize("device_type", list(AscendDeviceType))
@pytest.mark.parametrize(
    ("tp", "pcp", "hc_sp", "moe_sp", "has_gdn", "local_gdn", "build_group"),
    [
        (2, 2, True, False, True, True, True),
        (2, 2, True, False, True, False, True),
        (2, 2, False, True, True, False, True),
        (2, 2, False, False, True, True, False),
        (2, 2, True, False, False, False, False),
        (2, 1, True, False, True, True, False),
        (1, 2, True, False, True, True, False),
    ],
)
def test_head_parallel_group_uses_global_model_config(
    tp, pcp, hc_sp, moe_sp, has_gdn, local_gdn, build_group, device_type, monkeypatch
):
    build_group = build_group and device_type in (AscendDeviceType.A2, AscendDeviceType.A3)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=1,
            enable_hc_sp=hc_sp,
            use_sequence_parallel_moe=moe_sp,
            use_ubatching=False,
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                layer_types=["linear_attention" if has_gdn else "full_attention", "full_attention"],
                linear_num_key_heads=16,
                linear_num_value_heads=24,
            ),
        ),
    )
    stage_layer = SimpleNamespace(linear_attn=SimpleNamespace()) if local_gdn else SimpleNamespace()
    group = SimpleNamespace(world_size=tp * pcp)
    create_group = Mock(return_value=group)
    shard_layer = Mock()

    def init_layers(self, **kwargs):
        torch.nn.Module.__init__(self)
        assert create_group.call_count == int(build_group)
        self.layers = [stage_layer]
        self.start_layer, self.end_layer = 0, 1

    monkeypatch.setattr(model, "get_ascend_device_type", lambda: device_type)
    monkeypatch.setattr(head_parallel, "get_tp_group", lambda: SimpleNamespace(world_size=tp))
    monkeypatch.setattr(head_parallel, "get_pcp_group", lambda: SimpleNamespace(world_size=pcp))
    monkeypatch.setattr(head_parallel, "get_world_group", lambda: SimpleNamespace(local_rank=0, backend="hccl"))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: tp * pcp * 2)
    monkeypatch.setattr(head_parallel, "init_model_parallel_group", create_group)
    monkeypatch.setattr(gdn, "shard_gdn_heads_over_pcp", shard_layer)
    monkeypatch.setattr(model.AscendQwen4ExpModel.__bases__[0], "__init__", init_layers)

    backbone = model.AscendQwen4ExpModel(vllm_config=config)
    expected_group = group if build_group else None
    assert backbone._head_parallel_group is expected_group
    if local_gdn:
        assert stage_layer.linear_attn.use_contiguous_conv_indices is True
        assert stage_layer.linear_attn.use_packed_gdn is True
    if build_group:
        create_group.assert_called_once_with([[0, 1, 2, 3], [4, 5, 6, 7]], 0, "hccl", group_name="head_parallel")
    if pcp > 1 and local_gdn:
        shard_layer.assert_called_once_with(
            stage_layer.linear_attn, config.parallel_config, head_parallel_group=expected_group
        )
    else:
        shard_layer.assert_not_called()


@pytest.mark.parametrize(
    ("dp", "pcp", "expected"),
    [(1, 1, ["base"]), (4, 1, ["base"]), (1, 2, ["PCP"]), (2, 2, ["PCP"]), (4, 2, ["PCP"]), (1, 4, ["PCP"])],
)
def test_ple_construction_and_registration(monkeypatch, dp, pcp, expected):
    calls = []
    registry: dict[str, object] = {}
    text = SimpleNamespace(linear_num_key_heads=16, linear_num_value_heads=24)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(
            use_ubatching=False,
            data_parallel_size=dp,
            prefill_context_parallel_size=pcp,
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(static_forward_context=registry),
    )
    prefix = "model.layers.2.ple"

    class RecordingPLE:
        def __init__(self, cfg, vllm_config, *, prefix, layer_idx, ple_dense_layer_id, use_sequence_parallel):
            assert cfg is text and vllm_config is config
            assert (layer_idx, ple_dense_layer_id, use_sequence_parallel) == (2, 1, False)
            assert prefix not in registry
            self.prefix = prefix
            self.ple_dense_layer_id = ple_dense_layer_id
            registry[prefix] = self
            calls.append("base" if type(self) is RecordingPLE else "PCP")

    class RecordingPCPPLE(RecordingPLE):
        pass

    def init_decoder(self, *, vllm_config, prefix):
        torch.nn.Module.__init__(self)
        self.config = text
        ple = model.upstream_model.Qwen4ExpPLELayer(
            text, vllm_config=vllm_config, prefix=prefix, layer_idx=2, ple_dense_layer_id=1, use_sequence_parallel=False
        )
        self.layers = [SimpleNamespace(ple=ple, layer_idx=2, use_hc_sequence_parallel=False), SimpleNamespace(ple=None)]
        self.start_layer, self.end_layer = 0, len(self.layers)

    monkeypatch.setattr(model, "AscendPLELayer", RecordingPLE)
    monkeypatch.setattr(model, "AscendPCPPLELayer", RecordingPCPPLE)
    monkeypatch.setattr(model.AscendQwen4ExpModel.__bases__[0], "__init__", init_decoder)
    backbone = model.AscendQwen4ExpModel(vllm_config=config, prefix=prefix)
    assert calls == expected
    assert registry[prefix] is backbone.layers[0].ple
    assert backbone.layers[1].ple is None


@pytest.mark.parametrize(
    ("max_num_seqs", "pcp", "pp", "prefix_caching", "replay", "opt_in", "expected"),
    [
        (2, 1, 1, True, False, True, None),
        (1, 1, 1, True, False, True, "base"),
        (2, 2, 1, True, False, True, "pcp"),
        (2, 1, 2, True, False, True, "base"),
        (2, 1, 1, False, False, True, "base"),
        (2, 1, 1, True, True, True, "base"),
        (2, 1, 1, True, False, False, "base"),
    ],
)
def test_ple_checkpoint_requires_one_active_sequence(
    monkeypatch, max_num_seqs, pcp, pp, prefix_caching, replay, opt_in, expected
):
    monkeypatch.setattr(model, "get_ascend_config", lambda: SimpleNamespace(gdn_internal_prefill_checkpoints=opt_in))
    monkeypatch.setattr(model, "AscendPLELayer", lambda *args, **kwargs: "base")
    monkeypatch.setattr(model, "AscendPCPPLELayer", lambda *args, **kwargs: "pcp")
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp, pipeline_parallel_size=pp),
        cache_config=SimpleNamespace(enable_prefix_caching=prefix_caching, use_replayssm=replay),
    )
    if expected is None:
        with pytest.raises(ValueError, match="max_num_seqs=1"):
            model._build_ascend_ple(None, config)
    else:
        assert model._build_ascend_ple(None, config) == expected


def test_checkpoint_projections_preserve_rows_and_restore_context(monkeypatch):
    from vllm_ascend.models.qwen4_exp import checkpoint

    plan = SimpleNamespace(projection_lengths=(4, 2, 1))
    prefill = SimpleNamespace(chunk=SimpleNamespace(checkpoint_plan=plan))
    ctx = SimpleNamespace(attn_metadata={"gdn": SimpleNamespace(non_spec_prefill_metadata=prefill)})
    monkeypatch.setattr(checkpoint, "get_forward_context", lambda: ctx)
    adapter = checkpoint.CheckpointProjections("gdn")
    lengths = []
    bias = torch.ones(3)
    scratch = torch.empty(7, 3)

    def linear(x):
        lengths.append(len(x))
        return x + 1, bias

    def mlp(x):
        scratch[: len(x)].copy_(x * 2)
        return scratch[: len(x)]

    projection = SimpleNamespace(forward=linear)
    moe = SimpleNamespace(forward=mlp)
    adapter.bind(projection)
    adapter.bind(moe, mlp=True)
    x = torch.arange(21).view(7, 3).float()

    def run():
        y, shared = projection.forward(x)
        assert shared is bias
        return moe.forward(y)

    torch.testing.assert_close(adapter.run(run), (x + 1) * 2)
    assert lengths == [4, 2, 1]
    with pytest.raises(RuntimeError, match="unsharded"):
        adapter.run(projection.forward, x[:3])
    assert adapter.lengths.get() == ()
    prefill.chunk.checkpoint_plan = None
    adapter.run(run)
    assert lengths == [4, 2, 1, 7]


@pytest.mark.parametrize(
    "unsupported", ["disabled", "concurrent", "graph", "quant", "spec", "sp", "dp", "no_indexer", "backend", None]
)
def test_fused_checkpoint_projection_scope(monkeypatch, unsupported):
    from vllm_ascend.models.qwen4_exp import checkpoint

    monkeypatch.setattr(checkpoint, "supports_fused_checkpoint_prefill", lambda: unsupported != "backend")

    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2 if unsupported == "concurrent" else 1),
        model_config=SimpleNamespace(enforce_eager=unsupported != "graph", dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(
            data_parallel_size=2 if unsupported == "dp" else 1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            use_ubatching=False,
        ),
        cache_config=SimpleNamespace(use_replayssm=False),
        quant_config=object() if unsupported == "quant" else None,
        speculative_config=object() if unsupported == "spec" else None,
        lora_config=None,
    )
    linear = torch.nn.Identity
    gdn = SimpleNamespace(
        prefix="gdn",
        _ascend_internal_checkpoint_enabled=unsupported != "disabled",
        in_proj_qkvz=linear(),
        in_proj_ba=linear(),
        out_proj=linear(),
    )
    qsa = SimpleNamespace(qkv_proj=linear(), o_proj=linear())
    if unsupported != "no_indexer":
        qsa.indexer = SimpleNamespace(index_qk_proj=linear())
    common = dict(use_hc_sequence_parallel=False, use_sequence_parallel=unsupported == "sp")
    layers = [
        SimpleNamespace(linear_attn=gdn, ple=SimpleNamespace(kv_proj=linear()), mlp=linear(), **common),
        SimpleNamespace(self_attn=qsa, ple=None, mlp=linear(), **common),
    ]
    adapter = checkpoint.configure_checkpoint_projections(layers, config)
    assert (adapter is not None) == (unsupported is None)
    assert getattr(gdn, "use_fused_checkpoint_prefill", False) == (unsupported is None)
    for module in (
        gdn.in_proj_qkvz,
        gdn.in_proj_ba,
        gdn.out_proj,
        qsa.qkv_proj,
        qsa.o_proj,
        layers[0].ple.kv_proj,
        layers[0].mlp,
        layers[1].mlp,
    ):
        assert ("forward" in vars(module)) == (unsupported is None)
    if adapter is not None:
        assert "forward" in vars(qsa.indexer.index_qk_proj)
