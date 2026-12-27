# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheTensor,
    MambaSpec,
    compute_layout_strides,
)

from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.models.kimi_k3.paired_sfa_cache import paired_sfa_cache_config, paired_sfa_cache_groups
from vllm_ascend.ops.kimi_kda import KimiKDAHostMetadataBackend
from vllm_ascend.worker.v2 import attn_utils

NUM_BLOCKS = 4
BLOCK_SIZE = 128
ALIGNMENT = 2 * 1024 * 1024


@pytest.fixture
def vllm_config(monkeypatch):
    config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=None,
        model_config=SimpleNamespace(
            use_mla=True,
            hf_config=SimpleNamespace(model_type="kimi_k31"),
            hf_text_config=SimpleNamespace(model_type="kimi_linear", index_topk=2048),
            max_model_len=4096,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=NUM_BLOCKS, prefix_cache_retention_interval=None, cache_dtype="int8"
        ),
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    return config


def _make_paired_layers(specs):
    layers = {}
    for name, spec in specs.items():
        if isinstance(spec, AscendSFAIndexerCacheSpec):
            backend = AscendSFAIndexerBackend
        elif isinstance(spec, MambaSpec):
            backend = KimiKDAHostMetadataBackend
        elif isinstance(spec, AscendMLAAttentionSpec) and getattr(spec, "is_draft", False):
            backend = AscendMLABackend
        else:
            backend = AscendSFABackend
        layers[name] = SimpleNamespace(get_attn_backend=lambda b=backend: b, num_heads=1)
    return layers


def make_paired_cache(config, scale_dtype, with_draft=True, local_layers=None, dcp_size=1):
    config.parallel_config.decode_context_parallel_size = dcp_size
    config.parallel_config.max_dcp_size = dcp_size
    configs = {}
    for layer in (3, 7):
        configs[f"model.layers.{layer}.attn"] = FullAttentionManager.layer_config(
            AscendMLAAttentionSpec(
                block_size=BLOCK_SIZE, num_kv_heads=1, head_size=656, dtype=torch.int8, cache_sparse_sfa_c8=True
            )
        )
        configs[f"model.layers.{layer}.indexer.k_cache"] = FullAttentionManager.layer_config(
            AscendSFAIndexerCacheSpec(
                block_size=BLOCK_SIZE,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.int8,
                scale_dim=1,
                scale_dtype=scale_dtype,
                cache_sparse_li_c8=True,
                sfa_dcp_replicated_indexer_size=dcp_size,
            )
        )
    for layer in range(3):
        configs[f"model.layers.{layer}.linear_attn"] = MambaManager.layer_config(
            MambaSpec(
                block_size=BLOCK_SIZE,
                shapes=((3, 32), (8, 8)),
                dtypes=(torch.bfloat16, torch.float32),
                page_size_padded=BLOCK_SIZE * 656,
            )
        )
    if with_draft:
        for layer, dtype in ((8, torch.bfloat16), (9, torch.int8)):
            configs[f"model.layers.{layer}.attn"] = KVCacheLayerConfig(
                FullAttentionManager.config(),
                AscendMLAAttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=576,
                    dtype=dtype,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    mla_cache_layout="component_major",
                    contiguous_cache_components=False,
                    is_draft=True,
                ),
                is_draft=True,
            )
    groups = paired_sfa_cache_groups(config, configs)
    if local_layers is not None:
        groups = [
            replace(
                group,
                kv_cache_specs={
                    name: spec
                    for name, spec in group.kv_cache_specs.items()
                    if extract_layer_index(name) in local_layers
                },
            )
            for group in groups
        ]
    local_specs = {name: spec for group in groups for name, spec in group.kv_cache_specs.items()}
    plan = paired_sfa_cache_config(config, groups, num_blocks=NUM_BLOCKS)
    return plan, local_specs


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("replicas", [1, 2])
def test_k31_unified_views_keep_components_in_each_kernel_page(monkeypatch, vllm_config, packed, replicas):
    main_name, indexer_name = "model.layers.3.attn", "model.layers.3.indexer.k_cache"
    main = AscendMLAAttentionSpec(
        block_size=2 * BLOCK_SIZE,
        num_kv_heads=1,
        head_size=656 if packed else 576,
        dtype=torch.int8 if packed else torch.bfloat16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        cache_sparse_sfa_c8=packed,
    )
    indexer = AscendSFAIndexerCacheSpec(
        block_size=main.block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float32,
        cache_sparse_li_c8=True,
        sfa_dcp_replicated_indexer_size=replicas,
    )
    groups = paired_sfa_cache_groups(
        vllm_config,
        {
            main_name: FullAttentionManager.layer_config(main),
            indexer_name: FullAttentionManager.layer_config(indexer),
        },
    )
    plan = paired_sfa_cache_config(vllm_config, groups, num_blocks=NUM_BLOCKS)
    layers = {
        main_name: SimpleNamespace(get_attn_backend=lambda: AscendSFABackend),
        indexer_name: SimpleNamespace(get_attn_backend=lambda: AscendSFAIndexerBackend),
    }
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    caches = attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), KVCacheLayout.LBNHC, [BLOCK_SIZE])
    components = caches[main_name]
    assert len(components) == (1 if packed else 2)
    if not packed:
        assert components[1].data_ptr() - components[0].data_ptr() == components[0][0].nbytes
    assert all(view.stride(0) * view.element_size() == main.page_size_bytes // 2 for view in components)

    key, scale = caches[indexer_name]
    assert key.data_ptr() - components[0].data_ptr() == NUM_BLOCKS * main.page_size_bytes
    assert scale.data_ptr() - key.data_ptr() == key[0].nbytes
    parts = 2 * replicas
    key[parts : 2 * parts].fill_(1)
    scale[parts : 2 * parts].fill_(2)
    page = torch.cat(
        (
            torch.ones(BLOCK_SIZE * 128, dtype=torch.int8),
            torch.full((BLOCK_SIZE,), 2, dtype=scale.dtype).view(torch.int8),
        )
    )
    raw = key.as_strided((NUM_BLOCKS, indexer.page_size_bytes), (indexer.page_size_bytes, 1))
    torch.testing.assert_close(raw[1], page.repeat(parts))
    assert raw[0].count_nonzero() == raw[2:].count_nonzero() == 0


def test_k31_unified_allocation_with_empty_attention_group(monkeypatch, vllm_config):
    # No local SFA or Indexer layers. The two KDA groups still share main-page slots.
    plan, specs = make_paired_cache(vllm_config, torch.float32, local_layers=(0, 1, 2))
    assert not plan.kv_cache_groups[0].kv_cache_specs
    layers = {name: SimpleNamespace(get_attn_backend=lambda: KimiKDAHostMetadataBackend) for name in specs}
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(
        attn_utils, "_allocate_kv_cache", Mock(side_effect=AssertionError("unexpected legacy allocation"))
    )
    caches = attn_utils.allocate_kv_cache_main(
        plan, torch.device("cpu"), KVCacheLayout.LBNHC, [BLOCK_SIZE] * len(plan.kv_cache_groups)
    )
    assert caches.keys() == specs.keys()
    first, shared, separate = (caches[f"model.layers.{i}.linear_attn"][0] for i in range(3))
    assert first.data_ptr() == shared.data_ptr()
    assert separate.data_ptr() == first.data_ptr() + NUM_BLOCKS * BLOCK_SIZE * 656
    first[1].fill_(1)
    assert shared[1].eq(1).all()
    assert shared[0].count_nonzero() == separate.count_nonzero() == 0


def test_k31_unified_paired_cache_mooncake_registration(monkeypatch, vllm_config):
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker

    vllm_config.kv_transfer_config = SimpleNamespace(kv_connector="MooncakeConnectorV2")
    vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
    # Two KDA groups overlay the SFA slot. The Indexer and BF16 DSpark draft own separate pages.
    plan, specs = make_paired_cache(vllm_config, torch.float32, local_layers=(0, 1, 3, 8))
    main, indexer = "model.layers.3.attn", "model.layers.3.indexer.k_cache"
    draft = "model.layers.8.attn"
    kda = ("model.layers.0.linear_attn", "model.layers.1.linear_attn")
    layers = {
        main: SimpleNamespace(get_attn_backend=lambda: AscendSFABackend),
        indexer: SimpleNamespace(get_attn_backend=lambda: AscendSFAIndexerBackend),
        draft: SimpleNamespace(get_attn_backend=lambda: AscendMLABackend),
        **{name: SimpleNamespace(get_attn_backend=lambda: KimiKDAHostMetadataBackend) for name in kda},
    }
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    unified = Mock(wraps=attn_utils.unified_allocate_kv_cache)
    monkeypatch.setattr(attn_utils, "unified_allocate_kv_cache", unified)
    caches = attn_utils.allocate_kv_cache_main(
        plan, torch.device("cpu"), KVCacheLayout.LBNHC, [BLOCK_SIZE] * len(plan.kv_cache_groups)
    )
    unified.assert_called_once()
    (packed,) = caches[main]
    key, scale = caches[indexer]
    nope, rope = caches[draft]
    assert packed.data_ptr() % ALIGNMENT == 0
    for name in kda:
        conv, ssm = caches[name]
        assert conv.data_ptr() == packed.data_ptr()
        assert ssm.data_ptr() == conv.data_ptr() + conv[0].nbytes
        assert conv[1].data_ptr() == packed[1].data_ptr()
    assert key.data_ptr() == packed.data_ptr() + packed.nbytes
    assert scale.data_ptr() == key.data_ptr() + key[0].nbytes
    assert nope.data_ptr() == key.data_ptr() + NUM_BLOCKS * specs[indexer].page_size_bytes
    assert rope.data_ptr() == nope.data_ptr() + nope[0].nbytes
    assert nope.dtype == rope.dtype == torch.bfloat16

    # Exercise the shared Mooncake V2 registration path without starting the transfer engine.
    worker = base_worker.MooncakeBaseConnectorWorker.__new__(base_worker.MooncakeBaseConnectorWorker)
    worker.vllm_config = vllm_config
    worker.kv_cache_config = plan
    worker.ascend_config = SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
    worker.pcp_rank = worker.tp_rank = 0
    worker.tp_size = worker.dcp_size = 1
    worker.engine_id, worker.block_size = "test", BLOCK_SIZE
    worker.side_channel_host, worker.te_rpc_port, worker.handshake_port = "127.0.0.1", 9000, 5000
    register = Mock()
    monkeypatch.setattr(base_worker.global_te, "register_buffer", register)
    worker.register_kv_caches(caches)
    register.assert_called_once_with([packed.data_ptr()], [plan.kv_cache_tensors[0].size])
    metadata = worker.xfer_handshake_metadata
    assert set(metadata.layer_names) == set(specs)
    idx = metadata.layer_names.index(indexer)
    assert metadata.kv_caches_base_addr[idx] == [key.data_ptr(), scale.data_ptr()]
    assert metadata.block_strides[idx] == [specs[indexer].page_size_bytes] * 2
    assert metadata.block_lens[metadata.layer_names.index(draft)] == [specs[draft].page_size_bytes]


@pytest.mark.parametrize("scale_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("with_draft", "local_layers", "num_main_slots"),
    [
        (False, None, 2),
        (True, None, 2),
        (True, (3, 7), 2),
        (True, (0, 1, 2), 2),
        (True, (8, 9), 0),
        (True, (0, 1, 2, 3), 2),
    ],
    ids=["target-only", "dspark", "pp-attention", "pp-recurrent", "pp-draft", "pp-mixed"],
)
@pytest.mark.parametrize("kv_transfer", [False, True])
def test_paired_cache_allocates_one_backing(
    monkeypatch, vllm_config, scale_dtype, with_draft, local_layers, num_main_slots, kv_transfer
):
    if kv_transfer:
        vllm_config.kv_transfer_config = SimpleNamespace(kv_connector="MooncakeConnectorV2")
    plan, specs = make_paired_cache(vllm_config, scale_dtype, with_draft=with_draft, local_layers=local_layers)
    layers = _make_paired_layers(specs)
    vllm_config.compilation_config = SimpleNamespace(static_forward_context=layers)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    allocate = Mock(wraps=torch.zeros)
    monkeypatch.setattr(attn_utils.torch, "zeros", allocate)

    caches = attn_utils.allocate_kv_cache_main(
        plan, torch.device("cpu"), KVCacheLayout.LBNHC, [BLOCK_SIZE] * len(plan.kv_cache_groups)
    )

    main_layer_bytes = NUM_BLOCKS * BLOCK_SIZE * 656
    indexer_layer_bytes = NUM_BLOCKS * BLOCK_SIZE * (128 + get_dtype_size(scale_dtype))
    offsets = {
        "model.layers.3.attn": 0,
        "model.layers.7.attn": main_layer_bytes,
        "model.layers.0.linear_attn": 0,
        "model.layers.1.linear_attn": 0,
        "model.layers.2.linear_attn": main_layer_bytes,
    }
    offset = num_main_slots * main_layer_bytes
    for layer in (3, 7):
        name = f"model.layers.{layer}.indexer.k_cache"
        if name in specs:
            offsets[name] = offset
            offset += indexer_layer_bytes
    for layer, dtype_bytes in ((8, 2), (9, 1)):
        name = f"model.layers.{layer}.attn"
        if name in specs:
            offsets[name] = offset
            offset += NUM_BLOCKS * BLOCK_SIZE * 576 * dtype_bytes
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {offset}
    allocate.assert_called_once_with(
        offset + (ALIGNMENT if kv_transfer else 0), dtype=torch.int8, device=torch.device("cpu")
    )
    assert set(caches.keys()) == set(specs.keys())
    first_name = next(iter(caches))
    first_part = caches[first_name][0]
    base_ptr = first_part.data_ptr() - offsets[first_name]
    if kv_transfer:
        assert base_ptr % ALIGNMENT == 0
    storage_ptrs = {part.untyped_storage().data_ptr() for parts in caches.values() for part in parts}
    assert len(storage_ptrs) == 1
    for name, parts in caches.items():
        assert parts[0].data_ptr() == base_ptr + offsets[name]
        assert (
            sum(part.numel() * part.element_size() for part in parts) <= plan.num_blocks * specs[name].page_size_bytes
        )

    backing = torch.empty(0, dtype=torch.int8).set_(
        first_part.untyped_storage(), base_ptr - first_part.untyped_storage().data_ptr(), (offset,), (1,)
    )
    for index, (name, parts) in enumerate(caches.items(), start=1):
        before = backing.clone()
        for part in parts:
            part.view(torch.int8).fill_(index)
        start, end = offsets[name], offsets[name] + plan.num_blocks * specs[name].page_size_bytes
        torch.testing.assert_close(backing[:start], before[:start])
        torch.testing.assert_close(backing[end:], before[end:])


@pytest.mark.parametrize("draft_layer", [8, 9])
def test_draft_fia_reshape_uses_draft_cache_dtype_in_packed_target_group(monkeypatch, vllm_config, draft_layer):
    plan, specs = make_paired_cache(vllm_config, torch.float16)
    layers = _make_paired_layers(specs)
    vllm_config.compilation_config = SimpleNamespace(static_forward_context=layers)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    name = f"model.layers.{draft_layer}.attn"
    spec = specs[name]

    caches = attn_utils.allocate_kv_cache_main(
        plan, torch.device("cpu"), KVCacheLayout.LBNHC, [BLOCK_SIZE] * len(plan.kv_cache_groups)
    )

    k_cache, v_cache = caches[name]
    assert k_cache.shape == (NUM_BLOCKS, BLOCK_SIZE, 1, 512)
    assert v_cache.shape == (NUM_BLOCKS, BLOCK_SIZE, 1, 64)
    assert k_cache.dtype == v_cache.dtype == spec.dtype


@pytest.mark.parametrize("scale_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("kernel_block_size", [64, 128])
@pytest.mark.parametrize("dcp_size", [1, 8])
def test_paired_indexer_and_mamba_writes_stay_in_their_pages(
    monkeypatch, vllm_config, scale_dtype, kernel_block_size, dcp_size
):
    monkeypatch.setattr(
        AscendSFAIndexerBackend,
        "get_supported_kernel_block_sizes",
        staticmethod(lambda spec=None: [64, 128]),
    )
    monkeypatch.setattr(
        AscendSFABackend,
        "get_supported_kernel_block_sizes",
        staticmethod(lambda spec=None: [64, 128]),
    )
    monkeypatch.setattr(
        AscendMLABackend,
        "get_supported_kernel_block_sizes",
        staticmethod(lambda spec=None: [64, 128]),
    )
    plan, specs = make_paired_cache(vllm_config, scale_dtype, dcp_size=dcp_size)
    layers = _make_paired_layers(specs)
    vllm_config.compilation_config = SimpleNamespace(static_forward_context=layers)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    caches = attn_utils.allocate_kv_cache_main(
        plan, torch.device("cpu"), KVCacheLayout.LBNHC, [kernel_block_size] * len(plan.kv_cache_groups)
    )
    indexer_name = "model.layers.7.indexer.k_cache"
    indexer_spec = specs[indexer_name]
    k_cache, scale_cache = caches[indexer_name]
    backing_size = plan.kv_cache_tensors[0].size
    first = caches["model.layers.3.attn"][0]
    backing = torch.empty(0, dtype=torch.int8).set_(first.untyped_storage(), 0, (backing_size,), (1,))
    backing.fill_(42)
    before = backing.clone()
    kernel_parts = BLOCK_SIZE // kernel_block_size * dcp_size

    k_cache[kernel_parts : 2 * kernel_parts].fill_(1)
    scale_cache[kernel_parts : 2 * kernel_parts].fill_(2)

    expected_page = torch.cat(
        (
            torch.full((kernel_block_size * 128,), 1, dtype=torch.int8),
            torch.full((kernel_block_size,), 2, dtype=scale_dtype).view(torch.int8),
        )
    ).repeat(kernel_parts)
    page_bytes = indexer_spec.page_size_bytes
    indexer_start = k_cache.data_ptr() - backing.data_ptr()
    torch.testing.assert_close(backing[indexer_start + page_bytes : indexer_start + 2 * page_bytes], expected_page)
    start = indexer_start + page_bytes
    end = start + page_bytes
    torch.testing.assert_close(backing[:start], before[:start])
    torch.testing.assert_close(backing[end:], before[end:])

    mamba_name = "model.layers.2.linear_attn"
    conv, ssm = caches[mamba_name]
    before = backing.clone()
    conv[2].fill_(0.5)
    ssm[2].fill_(0.25)
    main_page_bytes = BLOCK_SIZE * 656
    start = conv.data_ptr() - backing.data_ptr() + 2 * main_page_bytes
    end = start + conv[2].numel() * conv.element_size() + ssm[2].numel() * ssm.element_size()
    torch.testing.assert_close(backing[:start], before[:start])
    torch.testing.assert_close(backing[end:], before[end:])


@pytest.mark.parametrize("model_type", ["deepseek_v32", "glm_moe_dsa"])
@pytest.mark.parametrize("num_query_heads", [2, 64])
def test_generic_sfa_mixed_group_uses_unified_isolated_views(monkeypatch, vllm_config, model_type, num_query_heads):
    """Generic DeepSeek/GLM SFA mixed groups allocate unified isolated views from one backing."""
    vllm_config.model_config.hf_config.model_type = model_type
    vllm_config.model_config.hf_text_config.model_type = model_type
    main_spec = AscendMLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_query_heads=num_query_heads,
        num_kv_heads=1,
        head_size=576,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        dtype=torch.bfloat16,
    )
    indexer_spec = AscendSFAIndexerCacheSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    # DeepSeek constructs each indexer before its MLA attention layer.
    indexer_names = [f"model.layers.{layer}.indexer.k_cache" for layer in (0, 1)]
    main_names = [f"model.layers.{layer}.attn" for layer in (0, 1)]
    specs: dict[str, AscendMLAAttentionSpec | AscendSFAIndexerCacheSpec] = {}
    for indexer_name, main_name in zip(indexer_names, main_names):
        specs[indexer_name] = indexer_spec
        specs[main_name] = main_spec
    backing_size = NUM_BLOCKS * sum(spec.page_size_bytes for spec in specs.values())
    descriptors = []
    offset = 0
    for spec, names in ((indexer_spec, indexer_names), (main_spec, main_names)):
        # The generic planner derives descriptors from the logical head shape.
        # Ascend's query-head field must not change its one-latent-head storage.
        layer_stride, block_stride, *_ = compute_layout_strides(spec, NUM_BLOCKS, len(names), KVCacheLayout.LBNHC)
        assert block_stride == spec.page_size_bytes
        assert layer_stride == NUM_BLOCKS * block_stride
        descriptors.append(
            KVCacheTensor(
                size=backing_size,
                layers=names,
                offset=offset,
                layer_stride=layer_stride,
                block_stride=block_stride,
            )
        )
        offset += len(names) * layer_stride
    assert offset == backing_size
    plan = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=descriptors,
        kv_cache_groups=[
            KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec) for name, spec in specs.items()})
        ],
    )
    layers = _make_paired_layers(specs)
    vllm_config.compilation_config = SimpleNamespace(static_forward_context=layers)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(
        attn_utils,
        "_allocate_kv_cache",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("SFA must use unified allocator")),
    )

    caches = attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), KVCacheLayout.LBNHC, [BLOCK_SIZE])
    assert len({part.untyped_storage().data_ptr() for parts in caches.values() for part in parts}) == 1
    for name in indexer_names:
        assert caches[name][0].shape == (NUM_BLOCKS, BLOCK_SIZE, 1, 128)
    for name in main_names:
        assert caches[name][0].shape == (NUM_BLOCKS, BLOCK_SIZE, 1, 512)
        assert caches[name][1].shape == (NUM_BLOCKS, BLOCK_SIZE, 1, 64)
    for name, parts in caches.items():
        for part in parts:
            part.fill_(7)
        for other_name, other_parts in caches.items():
            if other_name != name:
                assert all(torch.count_nonzero(part) == 0 for part in other_parts)
        for part in parts:
            part.zero_()
