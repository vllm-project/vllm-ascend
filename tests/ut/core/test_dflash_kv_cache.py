# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder, _pool_bytes_per_block_from_builder
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.models.qwen_gdn_recoverssm import gdn_mamba_state_dtype_from_config, gdn_mamba_state_shape_from_config
from vllm_ascend.worker.v2 import attn_utils

MIB = 1 << 20
BLOCK = 4608


def _hybrid(monkeypatch, tp=2, *, replay=True):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            supports_kv_cache_grouping=False,
            hf_config=SimpleNamespace(model_type="qwen3_5_moe"),
            dtype=torch.bfloat16,
            use_mla=False,
            hf_text_config=SimpleNamespace(
                model_type="qwen3_5_moe_text",
                linear_num_key_heads=16,
                linear_num_value_heads=64,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                linear_conv_kernel_dim=4,
            ),
        ),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
            kv_cache_layout="LBHNC",
            prefix_cache_retention_interval=None,
            cache_dtype="int8",
            use_replayssm=replay,
            mamba_cache_dtype="bfloat16",
            mamba_ssm_cache_dtype="float32",
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(method="dflash", num_speculative_tokens=5),
        kv_transfer_config=None,
        additional_config={},
        quant_config=SimpleNamespace(enable_qfa_int8_quant=True),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    target = AttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=256, dtype=torch.int8, kv_quant_mode=KVQuantMode.CUSTOM
    )
    draft = AttentionSpec(block_size=BLOCK, num_kv_heads=8 // tp, head_size=128, dtype=torch.bfloat16)
    window = replace(draft, block_size=128)
    state = MambaSpec(
        block_size=BLOCK,
        shapes=gdn_mamba_state_shape_from_config(config),
        dtypes=gdn_mamba_state_dtype_from_config(config),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        page_size_padded=9 * MIB // tp,
    )
    window_config = DFlashSlidingWindowManager.layer_config(
        window, sliding_window=4096, num_speculative_tokens=5, max_in_flight_steps=2, num_lookahead_tokens=5
    )
    layers = {
        **{f"target{i}": FullAttentionManager.layer_config(target) for i in range(15)},
        **{f"state{i}": MambaManager.layer_config(state, enable_prefix_caching=True) for i in range(45)},
        "draft": FullAttentionManager.layer_config(draft),
        **{f"swa{i}": window_config for i in range(5)},
    }
    modules = {
        name: SimpleNamespace(
            is_draft_layer=name.startswith(("draft", "swa")),
            get_kv_cache_config=lambda _, layer=layer: layer,
            get_attn_backend=lambda layer=layer: AscendGDNAttentionBackend
            if isinstance(layer.spec, MambaSpec)
            else AscendAttentionBackend,
        )
        for name, layer in layers.items()
    }
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: modules)
    return config, attn_utils.get_kv_cache_layer_configs(config)


@pytest.mark.parametrize("tp", [2, 4])
def test_lbhnc_hybrid_pool(monkeypatch, tp):
    config, layers = _hybrid(monkeypatch, tp)
    native = DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, layers)
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
    assert [g.layer_names for g in groups] == [g.layer_names for g in native]
    assert [g.manager_config for g in groups] == [g.manager_config for g in native]
    assert [g.block_size for g in groups] == [BLOCK] * 5
    # BF16 draft width per TP rank versus the target's GDN padding
    # and INT8 K/V packet including one FP32 descale per token.
    wide = 18 * MIB // tp
    narrow = max(9 * MIB // tp, BLOCK * 516)
    expected = 5 * wide + 11 * narrow
    assert _pool_bytes_per_block_from_builder(DefaultKVCacheConfigBuilder(), config, native) == 16 * wide
    assert _pool_bytes_per_block_from_builder(builder, config, groups) == expected
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=2)
    assert {t.size for t in plan.kv_cache_tensors} == {2 * expected}
    slots = {
        (d.offset + i * d.layer_stride, d.block_stride) for d in plan.kv_cache_tensors for i in range(len(d.layers))
    }
    assert sorted(stride for _, stride in slots) == [narrow] * 11 + [wide] * 5
    end = 0
    for offset, stride in sorted(slots):
        assert offset == end
        end += 2 * stride
    assert end == 2 * expected


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("replay", [False, True])
def test_dflash_mooncake_strides_and_aliasing(monkeypatch, tp, replay):
    config, layers = _hybrid(monkeypatch, tp, replay=replay)
    config.kv_transfer_config = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_consumer")
    config.parallel_config.cp_kv_cache_interleave_size = 16
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=2)
    assert len({d.block_stride for d in plan.kv_cache_tensors}) == 2
    kernels = [BLOCK if issubclass(g.manager_cls, MambaManager) else 128 for g in groups]
    caches = attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), KVCacheLayout.LBHNC, kernels)
    # The metadata builder groups by backend, spec and Q-head count. Physical
    # padding must not split the target into two kernel block-table mappings.
    _, _, attention_groups = attn_utils._resolve_cache_attention_groups(config, plan, kernels)
    target_names = {name for name in layers if name.startswith("target")}
    target_groups = [g for g in attention_groups if target_names.intersection(g.layer_names)]
    assert [set(g.layer_names) for g in target_groups] == [target_names]
    strides = {name: d.block_stride for d in plan.kv_cache_tensors for name in d.layers}
    assert len({strides[name] for name in target_names}) == 2
    worker = MooncakeBaseConnectorWorker.__new__(MooncakeBaseConnectorWorker)
    worker.vllm_config = config
    worker.ascend_config = SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
    worker.pcp_rank, worker.tp_rank, worker.tp_size, worker.dcp_size = 0, 0, tp, 1
    worker.kv_cache_config = plan
    worker.engine_id, worker.te_rpc_port = "engine-d", 9000
    worker.block_size, worker.side_channel_host, worker.handshake_port = BLOCK, "127.0.0.1", 5000
    monkeypatch.setattr(worker, "_register_transfer_buffers", lambda *_: None)
    worker.register_kv_caches(caches)
    meta = worker.xfer_handshake_metadata
    assert set(meta.layer_names) == set(layers)
    group_ids = {name: i for i, group in enumerate(groups) for name in group.layer_names}
    for i, name in enumerate(meta.layer_names):
        assert meta.group_indices[i] == group_ids[name]
        for j, stride in enumerate(meta.block_strides[i]):
            view = caches[name][j]
            scale = meta.block_size_scales[i][j]
            assert scale * stride == strides[name]
            assert meta.kv_caches_base_addr[i][j] + scale * stride == view[scale].data_ptr()
            assert meta.block_lens[i][j] == view[0].nbytes
            assert scale == view.shape[0] // plan.num_blocks
        if name.startswith("state"):
            assert len(caches[name]) == 2 + int(replay)
            assert len(meta.block_strides[i]) == 2  # Replay is decoder-local.

    # Groups alias at a given block ID, but a write to a different ID
    # must leave every K/V, descale, checkpoint and replay component intact.
    for group in groups:
        for value, name in enumerate(group.layer_names, start=1):
            for view in caches[name]:
                view[: len(view) // 2].fill_(value)
        for tensors in caches.values():
            for view in tensors:
                view[len(view) // 2 :].zero_()
        for value, name in enumerate(group.layer_names, start=1):
            for view in caches[name]:
                assert torch.all(view[: len(view) // 2] == value)


@pytest.mark.parametrize(
    "case",
    [
        "other_method",
        "other_model",
        "other_layout",
        "blhnc",
        "external_connector",
        "unsupported_connector",
        "no_savings",
        "unaligned",
        "replicated_draft",
        "pp",
        "pcp",
        "dcp",
        "kvpp",
        "layerwise",
        "no_qfa",
    ],
)
def test_native_fallback(monkeypatch, case):
    config, layers = _hybrid(monkeypatch)
    if case == "other_method":
        config.speculative_config.method = "mtp"
    elif case == "other_model":
        config.model_config.hf_text_config.model_type = "qwen3_next"
    elif case in ("other_layout", "blhnc"):
        layout = KVCacheLayout.BLHNC if case == "blhnc" else KVCacheLayout.LBNHC
        config.cache_config.get_resolved_kv_cache_layout = lambda: layout
        config.cache_config.kv_cache_layout = layout.name
    elif case == "external_connector":
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="MooncakeConnectorV2", kv_role="kv_consumer", kv_connector_module_path="custom.connector"
        )
    elif case == "unsupported_connector":
        config.kv_transfer_config = KVTransferConfig(kv_connector="other", kv_role="kv_consumer")
    elif case == "layerwise":
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="MooncakeConnectorV2", kv_role="kv_consumer", kv_connector_extra_config={"use_layerwise": True}
        )
    elif case == "no_qfa":
        config.quant_config.enable_qfa_int8_quant = False
    elif case == "pp":
        config.parallel_config.pipeline_parallel_size = 2
    elif case == "pcp":
        config.parallel_config.prefill_context_parallel_size = 2
    elif case == "dcp":
        config.parallel_config.decode_context_parallel_size = 2
    elif case == "kvpp":
        config.additional_config["enable_kvpp"] = True
    elif case == "replicated_draft":
        # Replicating the single full draft shrinks the upstream group size
        # to one, which would only exercise the no-savings fallback.
        for name, layer in layers.items():
            if name.startswith("swa"):
                layers[name] = replace(layer, spec=replace(layer.spec, dcp_sharded=False))
    elif case == "unaligned":
        layer = layers["state0"]
        layers["state0"] = replace(layer, spec=replace(layer.spec, page_size_padded=layer.spec.page_size_bytes + 16))
    else:
        layers = {name: layer for name, layer in layers.items() if layer.is_draft or name in ("state0", "target0")}
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
    assert groups == DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, layers)
