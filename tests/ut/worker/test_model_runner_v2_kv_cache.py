# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu import model_runner as upstream

from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend, AscendSFAIndexerCache
from vllm_ascend.attention.kv_cache_interface import KVCacheComponentPlanes
from vllm_ascend.patch.worker import patch_model_runner
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.model_states.default import AscendModelState


@pytest.mark.parametrize("mode", ["no-draft", "decode", "context-only", "skip-verify"])
def test_initialize_kv_cache_preserves_target_mapping(mode):
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.v1.attention.backend import AttentionBackend, AttentionMetadataBuilder
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

    from vllm_ascend.worker.v2.attn_metadata import build_attn_metadata

    class Builder(AttentionMetadataBuilder):
        def __init__(self, *args):
            super().__init__(*args)

        def build(self, common_prefix_len, common_attn_metadata, **kwargs):
            return common_attn_metadata.block_table_tensor.item(), common_attn_metadata.slot_mapping.item()

    class Backend(AttentionBackend):
        get_builder_cls = staticmethod(lambda: Builder)
        get_impl_cls = staticmethod(lambda: object)

    context_only = mode == "context-only"
    spec = speculator = None
    names = ["target"]
    if mode != "no-draft":
        spec = SimpleNamespace(
            num_speculative_tokens=3,
            prefill_context_kv_only=context_only,
            prefill_skip_draft_verification=mode == "skip-verify",
        )
        speculator = MagicMock(
            spec=upstream.DraftModelSpeculator, draft_attn_layer_names={"draft"}, speculative_config=spec
        )
        names.insert(0, "draft")

    runner = MagicMock(is_encoder_decoder=False, max_model_len=64, speculator=speculator, device=torch.device("cpu"))
    runner.parallel_config = SimpleNamespace(
        cp_kv_cache_interleave_size=1, use_ubatching=False, decode_context_parallel_size=1, max_dcp_size=1
    )
    runner.vllm_config.parallel_config = runner.parallel_config
    runner.vllm_config.speculative_config = spec
    runner.vllm_config.cache_config = runner.cache_config
    runner.vllm_config.compilation_config.static_forward_context = {
        name: MagicMock(
            spec=AttentionLayerBase, get_attn_backend=lambda: Backend, num_heads=1, kv_sharing_target_layer_name=None
        )
        for name in names
    }
    cache_spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float16)
    groups = [KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(cache_spec)}) for name in names]
    cache = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups)
    # Stop after the real builder setup, before device allocation.
    runner.model_state.get_additional_cg_support.side_effect = StopIteration("built attention groups")
    with (
        patch.object(upstream, "init_attn_backend", wraps=upstream.init_attn_backend) as init,
        pytest.raises(StopIteration, match="built attention groups"),
    ):
        upstream.GPUModelRunner.initialize_kv_cache(runner, cache)
    assert init.call_args.kwargs["draft_layer_names"] == ({"draft"} if speculator else None)
    assert init.call_args.kwargs["no_attn_metadata_layer_names"] == ({"draft"} if context_only else set())
    expected_counts = [int(not context_only), 1] if speculator else [1]
    assert [len(group.metadata_builders) for groups in runner.attn_groups for group in groups] == expected_counts

    # Filtering group 0 must preserve the target block table and slot mapping.
    offsets = torch.tensor([0, 1], dtype=torch.int32)
    blocks = torch.tensor([[[10]], [[20]]], dtype=torch.int32)
    slots = torch.tensor([[3], [7]], dtype=torch.int32)
    metadata = build_attn_metadata(
        attn_groups=runner.attn_groups,
        num_reqs=1,
        num_tokens=1,
        query_start_loc_gpu=offsets,
        query_start_loc_cpu=offsets,
        max_query_len=1,
        seq_lens=offsets[1:],
        max_seq_len=1,
        block_tables=tuple(blocks[-len(names) :]),
        slot_mappings=slots[-len(names) :],
        kv_cache_config=runner.kv_cache_config,
    )
    expected = {"target": (20, 7)}
    if mode in ("decode", "skip-verify"):
        expected["draft"] = (10, 3)
    assert metadata == expected


def test_shared_mla_uses_final_spec_after_core_binding():
    from vllm.v1.worker.utils import add_kv_sharing_layers_to_kv_cache_groups, bind_kv_cache_to_layers

    from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec
    from vllm_ascend.attention.mla_v1 import AscendMLAAttention, AscendMLABackend

    layers = {}
    for name in ("owner", "reader"):
        layer = AscendMLAAttention.__new__(AscendMLAAttention)
        torch.nn.Module.__init__(layer)
        layer.impl = SimpleNamespace(use_flashmla=False)
        layer.attn_backend = AscendMLABackend
        layers[name] = layer
    state = AscendModelState.__new__(AscendModelState)
    state.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=layers))
    spec = AscendMLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=12,
        dtype=torch.bfloat16,
        kv_lora_rank=8,
        qk_rope_head_dim=4,
        mla_cache_layout="component_major",
        contiguous_cache_components=False,
    )
    group = SimpleNamespace(layer_names=["owner"], kv_cache_specs={"owner": spec})
    config = SimpleNamespace(kv_cache_groups=[group])
    add_kv_sharing_layers_to_kv_cache_groups({"reader": "owner"}, config.kv_cache_groups)
    for tokens in (64, 128):
        page = torch.zeros(4, 1, tokens, 12, dtype=spec.dtype)
        bind_kv_cache_to_layers(dict.fromkeys(layers, page), layers)
        state.initialize_kv_cache(config, None)
        for layer in layers.values():
            nope, rope = layer.kv_cache
            assert nope.data_ptr() == page.data_ptr()
            assert rope.data_ptr() == page.data_ptr() + tokens * 8 * page.element_size()


def test_hisparse_maps_target_and_draft_once_and_preserves_indexer_tuple():
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.v1.worker.gpu import attn_utils as core_attn

    from vllm_ascend.attention.kv_cache_interface import AscendSFAIndexerCacheSpec

    layers = {name: SimpleNamespace() for name in ("target", "draft")}
    for layer in layers.values():
        layer.bind_kv_cache = AttentionLayerBase.bind_kv_cache.__get__(layer)
    owner = AscendSFAIndexerCache.__new__(AscendSFAIndexerCache)
    torch.nn.Module.__init__(owner)
    owner.backend_cls = AscendHiSparseIndexerBackend
    layers["indexer"] = owner
    pages = {"target": torch.zeros(2), "draft": torch.zeros(3), "indexer": torch.zeros(2, 1, 128, 64, dtype=torch.int8)}
    target, draft, indexer = MagicMock(), MagicMock(), MagicMock()
    for name, group in zip(layers, (target, draft, indexer), strict=True):
        group.layer_names = [name]
        group.kernel_block_size = 128
    indexer.kv_cache_spec = AscendSFAIndexerCacheSpec(block_size=128, num_kv_heads=1, head_size=64, dtype=torch.int8)
    runner = MagicMock(attn_groups=[[target, indexer]])
    runner.speculator.attn_groups = [[draft]]
    runner.compilation_config.static_forward_context = layers
    runner.vllm_config.attention_config.hisparse_config = object()
    with (
        patch.object(core_attn, "init_hisparse_kv_cache", return_value=pages),
        patch.object(core_attn, "get_shared_kv_cache_layers", return_value={}),
    ):
        indexer.map_kv_cache_to_kernel_blocks.side_effect = lambda page: page
        caches = core_attn.init_kv_cache(
            layers,
            runner.kv_cache_config,
            torch.device("cpu"),
            [128],
            runner.vllm_config,
            block_tables=runner.block_tables,
            attn_groups=[target, indexer, draft],
        )

    assert owner.kv_cache is pages["indexer"]
    runner.vllm_config.compilation_config.static_forward_context = layers
    indexer_group = SimpleNamespace(kv_cache_specs={"indexer": indexer.kv_cache_spec})
    state = AscendModelState.__new__(AscendModelState)
    state.vllm_config = runner.vllm_config
    state.initialize_kv_cache(SimpleNamespace(kv_cache_groups=[indexer_group], num_blocks=2), runner.block_tables)
    for name, group in (("target", target), ("draft", draft)):
        group.map_kv_cache_to_kernel_blocks.assert_called_once_with(pages[name])
        assert layers[name].kv_cache is group.map_kv_cache_to_kernel_blocks.return_value
    indexer.map_kv_cache_to_kernel_blocks.assert_called_once_with(pages["indexer"])
    assert layers["indexer"].kv_cache[0].data_ptr() == pages["indexer"].data_ptr()
    assert all(isinstance(t, torch.Tensor) for t in caches.values())
    assert caches is pages


def test_initialize_hisparse_slab_padding_survives_both_runner_copies():
    pytest.importorskip("vllm.v1.hisparse.backend")
    pytest.importorskip("vllm.v1.hisparse.binding")
    from vllm.v1.hisparse import binding
    from vllm.v1.kv_cache_interface import KVCacheLayout, KVCacheTensor, SparseCacheRole

    from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    alignment = 2 * 1024 * 1024
    page = 128 * 128 * torch.bfloat16.itemsize
    stride = 3 * page
    size = 2 * stride
    source = AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    indexer = AscendSFAIndexerCacheSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, cache_role=SparseCacheRole.INDEXER
    )
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheGroupRole

    groups = [
        KVCacheGroup.from_layers({"source": FullAttentionManager.layer_config(source)}, host_resident=True),
        KVCacheGroup.from_layers(
            {"indexer": FullAttentionManager.layer_config(indexer)}, role=KVCacheGroupRole.HISPARSE_INDEXER
        ),
    ]
    tensors = [
        KVCacheTensor(3 * page, ["source"], page, page, host_resident=True),
        KVCacheTensor(size, ["indexer"], page, stride, offset=page),
    ]
    config = KVCacheConfig(2, tensors, groups, hisparse_host_num_blocks=3)
    context = {"indexer": SimpleNamespace()}
    runner = MagicMock()
    runner.device = torch.device("cpu")
    runner.speculator = runner.pcp_manager = None
    runner.is_encoder_decoder = runner.is_last_pp_rank = False
    runner.max_model_len = 256
    runner.vocab_size = 16
    runner.cache_config.kv_sharing_fast_prefill = False
    runner.jit_warmup_registry.activate.side_effect = nullcontext
    runner.compilation_config.static_forward_context = context
    runner.vllm_config.compilation_config = runner.compilation_config
    runner.vllm_config.cache_config.get_resolved_kv_cache_layout.return_value = KVCacheLayout.BLHNC
    runner.vllm_config.aux_output_config.enabled = False
    runner.vllm_config.attention_config.hisparse_config = None
    runner.vllm_config.kv_transfer_config.kv_role = "kv_both"
    runner.vllm_config.kv_transfer_config.has_connector = lambda name: name in (
        "HiSparseConnector",
        "AscendStoreConnector",
    )
    runner.ascend_config.sparse_kv_offload_config.enabled = False
    host = torch.empty(3 * page, dtype=torch.int8)
    backing = torch.empty(size + alignment - 1, dtype=torch.int8)
    host_pool = SimpleNamespace(allocate=MagicMock(return_value=host), registered=host)
    allocate = MagicMock(return_value=backing)

    def init_cache(
        forward_context, core_config, device, kernel_block_sizes, vllm_config, *_args, block_tables, **_kwargs
    ):
        assert core_config is runner.kv_cache_config
        assert core_config is not config and core_config.kv_cache_tensors is not tensors
        assert [tensor.size for tensor in core_config.kv_cache_tensors] == [3 * page, size + alignment - 1]
        return binding.init_hisparse_kv_cache(
            core_config, device, kernel_block_sizes, vllm_config, forward_context, block_tables, allocate=allocate
        )

    def bind_caches(*, kv_caches, **_kwargs):
        indexer_view = kv_caches["indexer"]
        assert indexer_view.untyped_storage().data_ptr() % alignment == 0
        return []

    def initialize_upstream(runner_config, allocation_context):
        assert runner_config is not config
        upstream.GPUModelRunner.initialize_kv_cache(
            runner, runner_config, kv_cache_allocation_context=allocation_context
        )
        assert runner.kv_cache_config is not runner_config

    runner._initialize_kv_cache_upstream.side_effect = initialize_upstream
    with (
        patch.object(binding, "get_hisparse_backend", return_value=AscendHiSparseBackend()),
        patch.object(binding, "get_hisparse_host_pool", return_value=host_pool),
        patch.object(binding, "bind_hisparse_kv_caches", side_effect=bind_caches) as bind,
        patch.object(binding, "initialize_hisparse_runtime_buffers"),
        patch.object(upstream, "init_attn_backend", return_value=([], MagicMock(), [128, 128])),
        patch.object(upstream, "maybe_create_adaptive_verification_manager", return_value=None),
        patch.object(upstream, "BlockTables"),
        patch.object(upstream.pcp, "maybe_build_pcp_manager", return_value=None),
        patch.object(upstream, "maybe_build_ubatch_runner", return_value=None),
        patch.object(upstream, "initialize_mamba_ssu_backend"),
        patch.object(upstream, "has_compiled_submodule", return_value=False),
        patch.object(upstream, "check_attention_cp_compatibility"),
        patch.object(upstream, "init_kv_cache", side_effect=init_cache),
        patch.object(upstream, "get_replayssm_block_copy_tensors", create=True),
        patch.object(upstream, "get_kv_connector") as register,
        patch("vllm_ascend.worker.v2.model_runner.ModelAclGraphManager"),
        patch("vllm_ascend.worker.v2.model_runner.prepare_v41_source_rope"),
        patch("vllm_ascend.worker.v2.model_runner.KVPPRuntime.create_from_kv_cache"),
        patch("vllm_ascend.ops.kda_state_copy_plan.initialize_kda_state_copy"),
    ):
        NPUModelRunner.initialize_kv_cache(runner, config)

    allocate.assert_called_once_with(size + alignment - 1)
    bind.assert_called_once()
    host_pool.allocate.assert_called_once_with(3 * page)
    assert config.kv_cache_tensors is tensors
    assert [tensor.size for tensor in runner.kv_cache_config.kv_cache_tensors] == [3 * page, size]
    views = register.call_args.args[2]
    assert views["source"].data_ptr() == host.data_ptr()
    if not vllm_version_is("0.36.0"):
        assert views.memory.registration_tensors[1][0] is host
    assert views["source"].shape == (3, 1, 128, 128)
    AscendHiSparseIndexerBackend.bind_kv_cache(context["indexer"], views["indexer"], indexer)
    (view,) = context["indexer"].kv_cache
    base = backing.data_ptr() + (-backing.data_ptr() % alignment)
    assert view.untyped_storage().data_ptr() == base
    assert view.data_ptr() == base + page
    assert view.storage_offset() == page // view.element_size()
    assert view.shape == (4, 128, 1, 128) and view.stride() == (128 * 128, 128, 128, 1)
    assert context["indexer"].hisparse_block_stride == 3


@pytest.mark.parametrize(
    ("mode", "pcp_size", "expected_num_tokens"),
    [
        (CUDAGraphMode.NONE, 1, 8),
        (CUDAGraphMode.PIECEWISE, 1, 5),
        (CUDAGraphMode.NONE, 2, 5),
    ],
)
def test_dispatch_pads_only_non_pcp_eager(mode, pcp_size, expected_num_tokens):
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
        parallel_config=SimpleNamespace(
            pcp_shard_decode_requests=False,
            prefill_context_parallel_size=pcp_size,
        ),
    )
    manager = SimpleNamespace(vllm_config=config)
    with (
        patch.object(patch_model_runner, "pad_num_tokens", return_value=8) as pad,
        patch.object(
            patch_model_runner,
            "get_ascend_config",
            return_value=SimpleNamespace(enable_shared_expert_dp=True),
        ),
        patch.object(patch_model_runner, "_dispatch_cg_and_sync_dp", return_value=("desc", None)) as parent,
    ):
        assert patch_model_runner.dispatch_cg_and_sync_dp(manager, 2, 5, None, 1, 0) == ("desc", None)

    assert parent.call_args.args[:4] == (manager, 2, expected_num_tokens, None)
    if mode == CUDAGraphMode.NONE and pcp_size == 1:
        pad.assert_called_once_with(5, config, True)
    else:
        pad.assert_not_called()


def test_dispatch_preserves_sharded_pcp_request_count():
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        parallel_config=SimpleNamespace(
            pcp_shard_decode_requests=True,
            prefill_context_parallel_size=2,
        ),
    )
    manager = SimpleNamespace(vllm_config=config)
    with (
        patch.object(patch_model_runner, "pad_num_tokens") as pad,
        patch.object(patch_model_runner, "_dispatch_cg_and_sync_dp", return_value=("desc", None)) as parent,
    ):
        patch_model_runner.dispatch_cg_and_sync_dp(manager, 16, 6, 2, 1, 0)

    assert parent.call_args.args[:4] == (manager, 3, 6, 2)
    pad.assert_not_called()


@pytest.mark.parametrize("is_profiling", [False, True])
@pytest.mark.parametrize("has_trackers", [False, True])
def test_initialize_keeps_core_tensors_for_runner_and_connector(is_profiling, has_trackers):
    other = torch.empty(3, 4, device="meta")
    caches = {"attention": torch.empty(3, 4), "mamba": torch.empty(3, 4), "other": other}
    expected_runner_cache_ids = [id(caches["attention"]), id(caches["mamba"])]
    runner = MagicMock()
    runner.device = torch.device("cpu")
    runner.is_encoder_decoder = False
    runner.speculator = None
    runner.vocab_size = 16
    runner.max_model_len = 128
    runner.cache_config.kv_sharing_fast_prefill = False
    # MagicMock makes aux_output_config.enabled truthy by default; disable it so
    # the test exercises the KV-connector path only (main-only branch).
    runner.vllm_config.aux_output_config.enabled = False
    runner.jit_warmup_registry.activate.side_effect = nullcontext
    trackers = [torch.zeros(3, dtype=torch.int32), torch.ones(3, dtype=torch.int32)] if has_trackers else []
    config = KVCacheConfig(num_blocks=3, kv_cache_tensors=[], kv_cache_groups=[])
    persistent_tables = MagicMock(name="persistent_block_tables")
    registration_order = []

    def allocate_caches(*_args, **_kwargs):
        registration_order.append("allocate")
        return caches

    def initialize_model_state(resolved_config, block_tables):
        # Align-mode Mamba copies index persistent request slots. Passing the
        # batch-ordered input tables here would silently corrupt reordered
        # requests, while skipping this hook leaves the first request unready.
        assert resolved_config is runner.kv_cache_config
        assert block_tables is persistent_tables
        assert block_tables is not persistent_tables.input_block_tables
        assert [id(tensor) for tensor in runner.kv_caches] == expected_runner_cache_ids
        registration_order.append("model_state")

    runner.model_state.initialize_kv_cache.side_effect = initialize_model_state

    def register_connector(*_args):
        registration_order.append("connector")

    def collect_initialized_trackers(*_args):
        # Model-state initialization can replace the tracker tensors.
        assert registration_order[-1] == "model_state"
        return trackers

    tracker_context = patch.object(
        upstream,
        "get_replayssm_block_copy_tensors",
        side_effect=collect_initialized_trackers,
        create=True,
    )
    with (
        patch.object(upstream, "init_attn_backend", return_value=([], MagicMock(), [])),
        patch.object(upstream, "maybe_create_adaptive_verification_manager", return_value=None),
        patch.object(upstream, "BlockTables", return_value=persistent_tables),
        patch.object(upstream.pcp, "maybe_build_pcp_manager", return_value=None),
        patch.object(upstream, "maybe_build_ubatch_runner", return_value=None),
        patch.object(upstream, "initialize_mamba_ssu_backend"),
        patch.object(upstream, "has_compiled_submodule", return_value=False),
        patch.object(upstream, "ModelCudaGraphManager"),
        patch.object(upstream, "check_attention_cp_compatibility"),
        patch.object(upstream, "init_kv_cache", side_effect=allocate_caches),
        tracker_context as collect_trackers,
        patch.object(upstream, "get_kv_connector", side_effect=register_connector) as connector,
    ):
        upstream.GPUModelRunner.initialize_kv_cache(runner, config, is_profiling=is_profiling)

    assert [id(tensor) for tensor in runner.kv_caches] == expected_runner_cache_ids
    collect_trackers.assert_not_called()
    assert "replayssm_block_copy_tensors" not in vars(runner)
    runner.model_state.initialize_kv_cache.assert_called_once_with(runner.kv_cache_config, persistent_tables)
    if is_profiling:
        assert registration_order == ["allocate", "model_state"]
        connector.assert_not_called()
        assert runner.kv_connector is upstream.NO_OP_KV_CONNECTOR
    else:
        assert registration_order == ["allocate", "model_state", "connector"]
        connector.assert_called_once_with(runner.vllm_config, runner.kv_cache_config, caches, runner.output_copy_stream)
        assert connector.call_args.args[2] is caches
        assert runner.kv_caches_by_layer is caches
        assert caches["other"] is other


def test_initialize_builds_aux_output_connector_when_enabled():
    """The Ascend adapter preserves upstream's AuxOutput connector wiring."""
    caches = {"attention": torch.empty(3, 4)}
    runner = MagicMock()
    runner.device = torch.device("cpu")
    runner.is_encoder_decoder = False
    runner.speculator = None
    runner.vocab_size = 16
    runner.max_model_len = 128
    runner.cache_config.kv_sharing_fast_prefill = False
    # Mirror of the case above: exercise the AuxOutput branch only.
    runner.vllm_config.aux_output_config.enabled = True
    connector = MagicMock()
    runner.aux_output_connector = None
    runner.jit_warmup_registry.activate.side_effect = nullcontext
    config = KVCacheConfig(num_blocks=3, kv_cache_tensors=[], kv_cache_groups=[])

    # Newer runners delegate connector creation to attach_aux_output_connector.
    factory_module = upstream
    if not hasattr(upstream, "get_aux_output_connector"):
        from vllm.distributed.aux_output_connector import worker as aux_worker

        factory_module = aux_worker

    with (
        patch.object(upstream, "init_attn_backend", return_value=([], MagicMock(), [])),
        patch.object(upstream, "maybe_create_adaptive_verification_manager", return_value=None),
        patch.object(upstream, "BlockTables"),
        patch.object(upstream.pcp, "maybe_build_pcp_manager", return_value=None),
        patch.object(upstream, "maybe_build_ubatch_runner", return_value=None),
        patch.object(upstream, "initialize_mamba_ssu_backend"),
        patch.object(upstream, "has_compiled_submodule", return_value=False),
        patch.object(upstream, "ModelCudaGraphManager"),
        patch.object(upstream, "check_attention_cp_compatibility"),
        patch.object(upstream, "init_kv_cache", return_value=caches),
        patch.object(upstream, "get_kv_connector"),
        patch.object(factory_module, "get_aux_output_connector", return_value=connector) as get_aux,
    ):
        upstream.GPUModelRunner.initialize_kv_cache(runner, config, is_profiling=False)

    # The initializer deep-copies the config, so assert against the resolved one
    # (identity shortcut) instead of comparing the original object by value.
    # Main creates the connector without the KV-cache config and
    # initializes its storage once the layout is resolved.
    get_aux.assert_called_once_with(runner.model, runner.vllm_config)
    connector.initialize_output_storage.assert_called_once_with(runner.kv_cache_config)
    assert runner.aux_output_connector is connector


def test_mrv2_block_copy_preserves_segmented_mamba_storage():
    storage = torch.arange(36, dtype=torch.float32)
    conv = storage[:12].view(3, 4)
    ssm = storage[12:].view(3, 8)
    before_conv, before_ssm = conv.clone(), ssm.clone()
    ring_start = torch.tensor([10, 20, 30], dtype=torch.int32)
    num_committed = torch.tensor([1, 2, 3], dtype=torch.int32)
    upstream.copy_kv_cache_blocks_inplace(
        [conv, ssm, conv, ssm, ring_start, num_committed], 3, [KVCacheBlockCopy(src_block_id=0, dst_block_id=2)]
    )
    torch.testing.assert_close(conv[2], before_conv[0])
    torch.testing.assert_close(ssm[2], before_ssm[0])
    torch.testing.assert_close(conv[:2], before_conv[:2])
    torch.testing.assert_close(ssm[:2], before_ssm[:2])
    torch.testing.assert_close(ring_start, torch.tensor([10, 20, 10], dtype=torch.int32))
    torch.testing.assert_close(num_committed, torch.tensor([1, 2, 1], dtype=torch.int32))


def test_aligned_allocator_forwards_upstream_arguments_and_restores_after_error():
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import KV_CACHE_BUFFER_ALIGNMENT
    from vllm_ascend.worker.v2.kv_cache_init import ascend_kv_cache_init

    original = MagicMock()
    module = SimpleNamespace(init_kv_cache=original)
    runtime = MagicMock()
    device = torch.device("cpu")
    config = MagicMock()
    supplied = MagicMock()
    with (
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout.is_hisparse_ascendstore_enabled",
            return_value=False,
        ),
        patch("vllm_ascend.distributed.kv_transfer.utils.utils.allocate_transfer_buffer") as allocate,
        pytest.raises(RuntimeError, match="init failed"),
        ascend_kv_cache_init(module, runtime, config, device),
    ):
        module.init_kv_cache(kv_cache_config=config, device=device, allocate=None)
        kwargs = original.call_args.kwargs
        assert kwargs["kv_cache_config"] is config and kwargs["device"] == device
        assert kwargs["allocate"](256) is allocate.return_value
        allocate.assert_called_once_with(256, KV_CACHE_BUFFER_ALIGNMENT, device)

        original.side_effect = RuntimeError("init failed")
        module.init_kv_cache(config, attn_groups=(), allocate=supplied)
    original.assert_called_with(config, attn_groups=(), allocate=supplied)
    assert module.init_kv_cache is original


def test_aligned_allocator_isolated_across_overlapping_runner_contexts():
    from contextvars import Context

    from vllm_ascend.worker.v2.kv_cache_init import ascend_kv_cache_init

    def original(*, allocate=None):
        return allocate(16) if allocate else None

    module = SimpleNamespace(init_kv_cache=original)
    runtime = SimpleNamespace(kv_transfer_config=object())
    first, second = Context(), Context()
    with (
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout.is_hisparse_ascendstore_enabled",
            return_value=False,
        ),
        patch(
            "vllm_ascend.distributed.kv_transfer.utils.utils.allocate_transfer_buffer",
            side_effect=lambda size, alignment, device: device,
        ),
    ):
        a = ascend_kv_cache_init(module, runtime, MagicMock(), "first")
        b = ascend_kv_cache_init(module, runtime, MagicMock(), "second")
        first.run(a.__enter__)
        second.run(b.__enter__)
        try:
            assert first.run(module.init_kv_cache) == "first"
            assert second.run(module.init_kv_cache) == "second"
            assert module.init_kv_cache() is None
        finally:
            first.run(a.__exit__, None, None, None)
            try:
                assert second.run(module.init_kv_cache) == "second"
            finally:
                second.run(b.__exit__, None, None, None)
    assert module.init_kv_cache is original


def test_ascend_kv_cache_init_preserves_runner_tensors_and_exposes_split_views_to_connector():
    from types import SimpleNamespace

    from vllm_ascend.attention.kv_cache_binding import bind_ascend_kv_caches, resolve_connector_kv_caches
    from vllm_ascend.worker.v2.kv_cache_init import ascend_kv_cache_init, sync_contiguous_plane_copy_views

    page = torch.empty((2, 1, 4, 8), dtype=torch.bfloat16)
    split_views = KVCacheComponentPlanes(page.view(2, 2, 4, 1, 4).unbind(0))

    class _FakeBackend:
        uses_contiguous_cache_components = True

        @staticmethod
        def bind_kv_cache(layer, _page, _spec, _cfg):
            layer.kv_cache = split_views

    layer = SimpleNamespace(kv_cache=page, get_attn_backend=lambda: _FakeBackend)
    forward_context = {"layer.0": layer}
    group = SimpleNamespace(kv_cache_specs={"layer.0": object()})
    kv_cache_config = SimpleNamespace(kv_cache_groups=[group])
    vllm_config = SimpleNamespace(kv_transfer_config=None)

    def _fake_init_kv_cache(*args, **kwargs):
        return {"layer.0": page}

    def _fake_get_kv_connector(*args, **kwargs):
        return "connector"

    fake_runner_mod = SimpleNamespace(
        init_kv_cache=_fake_init_kv_cache,
        get_kv_connector=_fake_get_kv_connector,
    )

    with ascend_kv_cache_init(fake_runner_mod, vllm_config, kv_cache_config, page.device):
        runner_caches = fake_runner_mod.init_kv_cache(forward_context, kv_cache_config, page.device, [4], vllm_config)
        # get_kv_connector must never be monkey-patched.
        assert fake_runner_mod.get_kv_connector is _fake_get_kv_connector
        # Matches upstream GPUModelRunner.initialize_kv_cache() device filtering.
        filtered = [cache for cache in runner_caches.values() if cache.device == page.device]
        assert filtered == [page]

    # ModelState hook binds split views and explicitly records block-copy views.
    copy_views: dict[str, tuple[torch.Tensor, ...]] = {}
    bind_ascend_kv_caches(forward_context, kv_cache_config, record_copy_views=copy_views)
    assert layer.kv_cache is split_views
    assert copy_views == {"layer.0": split_views}

    connector_caches = resolve_connector_kv_caches(runner_caches, forward_context)
    assert connector_caches["layer.0"] is split_views
    assert runner_caches["layer.0"] is page

    runner = SimpleNamespace(
        kv_caches=filtered,
        kv_caches_by_layer=runner_caches,
        model_state=SimpleNamespace(_block_copy_views=copy_views),
    )
    sync_contiguous_plane_copy_views(runner)
    assert runner.kv_caches == list(split_views)
    assert not copy_views
    assert fake_runner_mod.init_kv_cache is _fake_init_kv_cache


@pytest.mark.parametrize("num_kv_heads", [1, 8])
@pytest.mark.parametrize(
    "layout_name,head_major",
    [
        ("LBHNC", True),
        ("BLHNC", True),
        ("LBNHC", False),
        ("BLNHC", False),
    ],
)
def test_ascend_gqa_bind_kv_cache_preserves_head_major_layouts(layout_name, head_major, num_kv_heads):
    from types import SimpleNamespace

    from vllm.v1.kv_cache_interface import KVCacheTensor, create_kv_cache_views
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.attention.kv_cache_binding import KVCacheViewMixin, bind_ascend_kv_caches
    from vllm_ascend.attention.kv_cache_interface import AscendGQASpec

    layout = KVCacheLayout[layout_name]
    expected_shape = (3, num_kv_heads, 128, 64) if head_major else (3, 128, num_kv_heads, 64)

    spec = AscendGQASpec(block_size=128, num_kv_heads=num_kv_heads, head_size=64, head_size_v=64, dtype=torch.bfloat16)
    page_bytes = spec.page_size_bytes
    raw = torch.zeros(3 * page_bytes, dtype=torch.int8)
    descriptor = KVCacheTensor(
        size=raw.nbytes, layers=["layer.0"], layer_stride=raw.nbytes, block_stride=page_bytes, offset=0
    )
    (page,) = create_kv_cache_views(raw, spec, 3, layout, descriptor)
    layer = SimpleNamespace(layer_name="layer.0", kv_cache=page, get_attn_backend=lambda: KVCacheViewMixin)
    cfg = SimpleNamespace(
        num_blocks=3,
        kv_cache_groups=[SimpleNamespace(layer_names=["layer.0"], kv_cache_specs={"layer.0": spec})],
        kv_cache_tensors=[descriptor],
    )
    layer.bind_kv_cache = lambda views: setattr(layer, "kv_cache", views)
    # Stride inference alone must resolve 1-head LBNHC vs LBHNC without kv_cache_layout on KVCacheConfig.
    KVCacheViewMixin.bind_kv_cache(layer, page, spec, config=cfg)
    key, value = layer.kv_cache
    assert tuple(key.shape) == expected_shape
    assert tuple(value.shape) == expected_shape

    layer.kv_cache = page
    bind_ascend_kv_caches({"layer.0": layer}, cfg, kv_cache_layout=layout)
    assert not hasattr(cfg, "kv_cache_layout")
    key, value = layer.kv_cache
    assert tuple(key.shape) == expected_shape
    assert tuple(value.shape) == expected_shape
    key[1].fill_(1)
    value[1].fill_(2)
    blocks = raw.view(spec.dtype).view(3, 2, -1)
    assert blocks[1, 0].eq(1).all() and blocks[1, 1].eq(2).all()
    assert not blocks[[0, 2]].any()


def test_sharded_indexer_binds_once_preserving_kernel_slot_gaps():
    from vllm_ascend.attention.kv_cache_binding import KVCacheViewMixin
    from vllm_ascend.attention.kv_cache_interface import AscendSFAIndexerCacheSpec

    spec = AscendSFAIndexerCacheSpec(block_size=8, num_kv_heads=1, head_size=4, dtype=torch.bfloat16, indexer_cp_size=2)
    storage = torch.zeros((4, 12), dtype=spec.dtype)
    page = storage[:, 2:10].view(4, 1, 2, 4)
    layer = SimpleNamespace(bind_kv_cache=MagicMock())
    with patch.object(KVCacheViewMixin, "_bind_component_views", wraps=KVCacheViewMixin._bind_component_views) as hook:
        KVCacheViewMixin.bind_kv_cache(layer, page, spec, config=SimpleNamespace(num_blocks=2))
    layer.bind_kv_cache.assert_called_once()
    views = layer.bind_kv_cache.call_args.args[0]
    hook.assert_called_once_with(layer, views, spec)
    (key,) = views
    assert key.shape == (4, 2, 1, 4)
    assert key.stride(0) == page.stride(0)
    key[1].fill_(7)
    assert storage[1, 2:10].eq(7).all()
    assert storage.count_nonzero() == 8


def test_ascend_cache_components_split_strided_2d_pages_with_offset():
    from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec

    spec = AscendMLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.bfloat16,
        kv_lora_rank=4,
        qk_rope_head_dim=4,
        mla_cache_layout="component_major",
        contiguous_cache_components=False,
    )
    page_bytes = spec.page_size_bytes
    offset = 64
    pitch = 2 * page_bytes
    backing = torch.arange(offset + 3 * pitch, dtype=torch.uint8).view(torch.int8)
    pages = backing.as_strided((3, page_bytes), (pitch, 1), storage_offset=offset)
    nope, rope = spec.split(pages, 16, page_stride=pitch, contiguous=False, min_blocks=3)
    assert nope.shape == (3, 16, 1, 4)
    assert rope.shape == (3, 16, 1, 4)
    assert nope.storage_offset() == offset // torch.bfloat16.itemsize
    assert nope.stride(0) * nope.element_size() == pitch
    assert rope.stride(0) * rope.element_size() == pitch


def test_bind_ascend_kv_caches_shares_layer_views_for_copy_and_transfer():
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.attention.kv_cache_binding import (
        KVCacheViewMixin,
        bind_ascend_kv_caches,
        resolve_connector_kv_caches,
    )
    from vllm_ascend.attention.kv_cache_interface import AscendGQASpec

    spec = AscendGQASpec(
        block_size=128,
        num_kv_heads=8,
        head_size=64,
        dtype=torch.bfloat16,
        contiguous_cache_components=True,
    )
    page = torch.zeros((2, 16, 128, 64), dtype=torch.bfloat16)

    class _Backend(KVCacheViewMixin):
        @staticmethod
        def get_dense_kv_cache_layout(_spec, _layout):
            return "planes"

    layer: SimpleNamespace = SimpleNamespace(
        layer_name="layer.0",
        kv_cache=page,
        kv_sharing_target_layer_name=None,
        get_attn_backend=lambda: _Backend,
        bind_kv_cache=lambda views: setattr(layer, "kv_cache", views),
    )
    kv_cache_config = SimpleNamespace(
        num_blocks=2,
        kv_cache_layout=KVCacheLayout.LBHNC,
        kv_cache_groups=[SimpleNamespace(layer_names=["layer.0"], kv_cache_specs={"layer.0": spec})],
    )
    raw = {"layer.0": page}
    context = {"layer.0": layer}
    copy_views: dict[str, tuple[torch.Tensor, ...]] = {}
    bind_ascend_kv_caches(context, kv_cache_config, record_copy_views=copy_views)

    assert copy_views["layer.0"] is layer.kv_cache
    resolved = resolve_connector_kv_caches(raw, context)
    assert resolved["layer.0"] is layer.kv_cache
    assert raw["layer.0"] is page


@pytest.mark.parametrize(
    "layer_aware,padding,full_layer_aware,expect_planes",
    [
        pytest.param(True, 0, None, True, id="gemma-swa"),
        pytest.param(False, 0, None, False, id="ordinary-swa"),
        pytest.param(True, 16, None, False, id="gemma-padded-swa"),
        pytest.param(True, 0, True, True, id="shared-compatible"),
        pytest.param(True, 0, False, False, id="shared-incompatible"),
    ],
)
def test_gqa_planned_and_bound_planes(layer_aware, padding, full_layer_aware, expect_planes):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionBackendImpl
    from vllm_ascend.attention.kv_cache_binding import (
        bind_ascend_kv_caches,
        bound_component_planes,
        resolve_connector_kv_caches,
    )
    from vllm_ascend.attention.kv_cache_interface import AscendGQASpec
    from vllm_ascend.attention.kv_cache_layout import plan_component_layouts
    from vllm_ascend.worker.v2.kv_cache_init import sync_contiguous_plane_copy_views

    class Layer:
        def __init__(self, name, page, use_fia):
            self.layer_name = name
            self.kv_cache = page
            self.impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
            self.impl.sliding_window = 16 if name == "swa" else None
            self.impl._use_layer_aware_fia_graph_replay = use_fia

        def get_attn_backend(self):
            return AscendAttentionBackend

        def bind_kv_cache(self, views):
            self.kv_cache = views

    # Scaled Gemma geometry. One sliding block can alias two full-attention
    # kernel blocks per scheduler block. Disable PA to isolate the FIA policy.
    swa = AscendGQASpec(block_size=4, num_kv_heads=4, head_size=8, dtype=torch.bfloat16)
    if padding:
        from dataclasses import replace

        swa = replace(swa, page_size_padded=swa.page_size_bytes + padding)
    raw = torch.zeros(3, swa.page_size_bytes // swa.dtype.itemsize, dtype=swa.dtype)
    content = swa.real_page_size_bytes // swa.dtype.itemsize
    pages = {"swa": raw[:, :content].view(3, 4, 4, 16).transpose(1, 2)}
    context = {"swa": Layer("swa", pages["swa"], layer_aware)}
    configs = {"swa": SlidingWindowManager.layer_config(swa, sliding_window=16)}
    if full_layer_aware is not None:
        full = AscendGQASpec(block_size=8, num_kv_heads=1, head_size=16, dtype=raw.dtype)
        pages["full"] = raw.view(6, 4, 1, 32).transpose(1, 2)
        context["full"] = Layer("full", pages["full"], full_layer_aware)
        configs["full"] = FullAttentionManager.layer_config(full)
    runtime = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=context),
        model_config=SimpleNamespace(runner_type="generate"),
        speculative_config=object(),
    )
    planned = plan_component_layouts(runtime, configs)
    requested = layer_aware and not padding
    assert planned["swa"].spec.contiguous_cache_components is requested
    if full_layer_aware is not None:
        assert planned["full"].spec.contiguous_cache_components is full_layer_aware
    groups = [SimpleNamespace(layer_names=[name], kv_cache_specs={name: cfg.spec}) for name, cfg in planned.items()]
    config = SimpleNamespace(
        num_blocks=3,
        kv_cache_layout=KVCacheLayout.LBNHC,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            SimpleNamespace(offset=0, layer_stride=raw.nbytes, layers=[name], host_resident=False) for name in pages
        ],
    )
    copies: dict[str, tuple[torch.Tensor, ...]] = {}
    bind_ascend_kv_caches(context, config, record_copy_views=copies)
    transfers = resolve_connector_kv_caches(pages, context)
    assert planned["swa"].spec.contiguous_cache_components is requested
    for group in groups:
        name = group.layer_names[0]
        layer = context[name]
        planes = bound_component_planes(layer, pages[name], group.kv_cache_specs[name])
        assert transfers[name] is layer.kv_cache
        if not expect_planes:
            assert name not in copies
            assert planes is None
            assert all(not part.is_contiguous() for part in layer.kv_cache)
            continue
        assert planes is layer.kv_cache
        assert copies[name] is planes
        assert all(part.is_contiguous() for part in planes)
    if full_layer_aware and expect_planes:
        k, v = context["swa"].kv_cache
        k[1].fill_(1)
        v[1].fill_(2)
        for value, part in enumerate(context["full"].kv_cache, 1):
            assert torch.all(part[2:4] == value)
            assert not part[:2].any()
            assert not part[4:].any()
        runner = SimpleNamespace(
            kv_cache_config=config,
            kv_caches_by_layer=pages,
            kv_caches=[page.view_as(page) for page in pages.values()],
            model_state=SimpleNamespace(_block_copy_views=copies),
        )
        sync_contiguous_plane_copy_views(runner)
        # Both groups describe the same two byte ranges with different kernel block counts.
        assert runner.kv_caches == [k, v]
        upstream.copy_kv_cache_blocks_inplace(
            runner.kv_caches,
            3,
            [KVCacheBlockCopy(src_block_id=1, dst_block_id=2)],
        )
        for value, part in enumerate(context["full"].kv_cache, 1):
            assert torch.all(part[2:] == value)
            assert not part[:2].any()


def test_component_plane_overlap_is_pool_local():
    from vllm.v1.kv_cache_interface import KVCacheTensor

    from vllm_ascend.attention.kv_cache_binding import _compute_cross_group_slot_overlaps

    config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=[name]) for name in ("device", "host", "alias")],
        kv_cache_tensors=[
            KVCacheTensor(size=128, layers=[name], offset=0, layer_stride=128, block_stride=64, host_resident=host)
            for name, host in (("device", False), ("host", True), ("alias", False))
        ],
    )
    _, overlaps, has_overlap = _compute_cross_group_slot_overlaps(config)
    assert has_overlap and overlaps == {"device", "alias"}
    config.kv_cache_tensors.pop()
    _, overlaps, has_overlap = _compute_cross_group_slot_overlaps(config)
    assert not has_overlap and not overlaps


def test_component_plane_overlap_is_indexed_once_per_binding():
    from vllm_ascend.attention import kv_cache_binding as cache

    decisions = {}
    pages = torch.empty(2, 64, dtype=torch.uint8)

    class Backend:
        @staticmethod
        def bind_kv_cache(layer, page, spec, config):
            decisions[layer.layer_name] = cache.can_use_component_planes(pages, config, layer)

    groups = [
        SimpleNamespace(layer_names=names, kv_cache_specs=dict.fromkeys(names, object()))
        for names in (["a", "b"], [], ["c"])
    ]
    tensors = [
        SimpleNamespace(layers=["a", "b"], offset=0, layer_stride=64, host_resident=False),
        SimpleNamespace(layers=["c"], offset=64, layer_stride=64, host_resident=False),
    ]
    config = SimpleNamespace(kv_cache_groups=groups, kv_cache_tensors=tensors)
    context = {
        name: SimpleNamespace(layer_name=name, kv_cache=pages.view(2, 1, 1, 64), get_attn_backend=lambda: Backend)
        for name in ("a", "b", "c")
    }
    with patch.object(
        cache, "_compute_cross_group_slot_overlaps", wraps=cache._compute_cross_group_slot_overlaps
    ) as index:
        cache.bind_ascend_kv_caches(context, config)
        assert decisions == {"a": True, "b": False, "c": False}
        assert index.call_count == 1
        tensors[1].offset = 128
        cache.bind_ascend_kv_caches(context, config)
        assert decisions == {"a": True, "b": True, "c": True}
        assert index.call_count == 2
    tensors[1].offset = 64
    assert not cache.can_use_component_planes(pages, config, SimpleNamespace())

    with (
        patch.object(Backend, "bind_kv_cache", side_effect=RuntimeError("binding failed")),
        pytest.raises(RuntimeError, match="binding failed"),
    ):
        cache.bind_ascend_kv_caches(context, config)
    tensors[1].offset = 128
    assert cache.can_use_component_planes(pages, config, context["b"])


def test_plane_layout_is_explicit_even_when_page_views_are_dense():
    from vllm_ascend.attention.kv_cache_binding import bound_component_planes
    from vllm_ascend.attention.kv_cache_interface import create_contiguous_cache_component_views

    # With one block, page-local K/V have exactly the same offsets and strides.
    page = torch.zeros(1, 1, 4, 8, dtype=torch.bfloat16)
    shapes = [(1, 4, 1, 4)] * 2
    planes = create_contiguous_cache_component_views(page.view(1, -1), shapes, [page.dtype] * 2)
    layer = SimpleNamespace(kv_cache=planes)
    spec = SimpleNamespace(contiguous_cache_components=True)
    assert bound_component_planes(layer, page, spec) is planes
    layer.kv_cache = tuple(planes)
    assert bound_component_planes(layer, page, spec) is None


def test_bound_cache_rebind_drops_old_planes_and_explicit_transfer():
    from vllm_ascend.attention.kv_cache_binding import BoundKVCache, bind_ascend_kv_caches, resolve_connector_kv_caches

    class Backend:
        @staticmethod
        def bind_kv_cache(layer, page, spec, config):
            layer.kv_cache = layer.views

    page = torch.empty(3, 1, 2, 8)
    planes = KVCacheComponentPlanes(page.view(2, 3, 1, 2, 4).unbind())
    layer = SimpleNamespace(kv_cache=page, get_attn_backend=lambda: Backend, views=planes)
    context = {"owner": layer}
    config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_specs={"owner": object()})])
    copies: dict[str, tuple[torch.Tensor, ...]] = {}
    bind_ascend_kv_caches(context, config, record_copy_views=copies)
    assert copies["owner"] is planes
    BoundKVCache.set_transfer_views(layer, planes)
    current = torch.empty_like(page)
    layer.kv_cache = current
    layer.views = current.chunk(2, -1)
    bind_ascend_kv_caches(context, config, record_copy_views=copies)
    assert not copies
    assert resolve_connector_kv_caches({"owner": current}, context)["owner"] is current
    BoundKVCache.set_transfer_views(layer, None)
    binding = BoundKVCache.resolve(layer, current)
    assert binding.kernel_views is binding.transfer_views is layer.views
    assert binding.copy_views[0] is current


@pytest.mark.parametrize("failure", [None, "stale", "missing", "conflict", "stride", "geometry"])
def test_copy_mapping_validates_shared_storage_and_releases_pending_views(failure):
    from vllm_ascend.worker.v2.kv_cache_init import sync_contiguous_plane_copy_views

    storage = torch.empty(128)
    manager = storage[8:56].view(3, 1, 2, 8)
    sibling = storage[56:104].view_as(manager)
    planes = KVCacheComponentPlanes(manager.view(2, 3, 1, 2, 4).unbind())
    alias = manager.view(6, 1, 1, 8)
    copies = {"owner": planes, "alias": KVCacheComponentPlanes(part.view(6, 1, 1, 4) for part in planes)}
    managers = {"owner": manager, "alias": alias}
    pages = [sibling, manager.view_as(manager), alias]
    if failure == "stale":
        managers["owner"] = sibling
    elif failure == "missing":
        pages = [sibling]
    elif failure == "conflict":
        copies["alias"] = KVCacheComponentPlanes(manager.flatten().split([12, 36]))
    elif failure == "geometry":
        copies["alias"] = KVCacheComponentPlanes(part.view(2, 12) for part in planes)
    elif failure == "stride":
        pages = [manager.as_strided(manager.shape, (17, 16, 8, 1))]
    runner = SimpleNamespace(
        kv_caches=pages,
        kv_caches_by_layer=managers,
        model_state=SimpleNamespace(_block_copy_views=copies),
        kv_cache_config=SimpleNamespace(num_blocks=3),
    )
    if failure:
        with pytest.raises(RuntimeError, match="block-copy"):
            sync_contiguous_plane_copy_views(runner)
        assert runner.kv_caches is pages
    else:
        sync_contiguous_plane_copy_views(runner)
        assert runner.kv_caches == [sibling, *planes]
    assert not copies


def test_sync_contiguous_plane_copy_views_maps_distinct_kernel_view():
    from vllm_ascend.attention.kv_cache_binding import bind_ascend_kv_caches
    from vllm_ascend.worker.v2.kv_cache_init import sync_contiguous_plane_copy_views

    # Simulate Core keeping the manager page (3 blocks of 1024 bytes) while
    # handing the layer an as_strided kernel view (6 blocks of 512 bytes).
    manager_page = torch.zeros((3, 1, 1024, 1), dtype=torch.uint8)
    kernel_page = manager_page.as_strided((6, 1, 512, 1), (512, 512, 1, 1))
    assert id(kernel_page) != id(manager_page)

    k_plane = manager_page.view(-1)[: 3 * 768].view(3, 1, 768, 1)
    s_plane = manager_page.view(-1)[3 * 768 :].view(3, 1, 256, 1)
    k_plane[0].fill_(11)
    s_plane[0].fill_(22)
    k_plane[2].fill_(99)
    s_plane[2].fill_(88)

    class _Backend:
        @staticmethod
        def uses_contiguous_cache_components(_spec):
            return True

        @staticmethod
        def bind_kv_cache(target_layer, _page, _spec, _config):
            target_layer.kv_cache = KVCacheComponentPlanes((k_plane, s_plane))

    spec = SimpleNamespace(store_on_host=False, contiguous_cache_components=True)
    layer = SimpleNamespace(
        layer_name="layer.0",
        kv_cache=kernel_page,
        get_attn_backend=lambda: _Backend,
    )
    kv_cache_config = SimpleNamespace(
        num_blocks=3,
        kv_cache_groups=[SimpleNamespace(layer_names=["layer.0"], kv_cache_specs={"layer.0": spec})],
        kv_cache_tensors=[],
    )
    copy_views: dict[str, tuple[torch.Tensor, ...]] = {}
    bind_ascend_kv_caches({"layer.0": layer}, kv_cache_config, record_copy_views=copy_views)
    assert copy_views == {"layer.0": (k_plane, s_plane)}

    runner = SimpleNamespace(
        kv_caches=[manager_page.view_as(manager_page)],
        kv_caches_by_layer={"layer.0": manager_page},
        model_state=SimpleNamespace(_block_copy_views=copy_views),
    )
    sync_contiguous_plane_copy_views(runner)
    assert runner.kv_caches == [k_plane, s_plane]
    assert not copy_views

    # Block 0 -> Block 1 copies K and scale independently without touching Block 2.
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

    from vllm_ascend.worker.utils import copy_kv_cache_blocks_inplace

    copy_kv_cache_blocks_inplace(
        runner.kv_caches,
        3,
        [KVCacheBlockCopy(src_block_id=0, dst_block_id=1)],
    )
    assert k_plane[1].eq(11).all()
    assert s_plane[1].eq(22).all()
    assert k_plane[2].eq(99).all()
    assert s_plane[2].eq(88).all()


@pytest.fixture
def grouped_copy_runner():
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    runner = object.__new__(NPUModelRunner)
    runner.device = torch.device("cpu")
    runner.kv_cache_config = SimpleNamespace(
        num_blocks=4,
        kv_cache_groups=[SimpleNamespace(layer_names=[name], host_resident=False) for name in ("gdn", "attention")],
    )
    runner.kv_caches_by_layer = {
        "gdn": torch.arange(32).reshape(4, 8),
        "attention": torch.arange(32, 64).reshape(4, 8),
    }
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    return runner


def _make_grouped_copy_output(copies, new_tables=(), cached_tables=()):
    return SimpleNamespace(
        kv_cache_block_copies=copies,
        scheduled_new_reqs=[SimpleNamespace(block_ids=tables) for tables in new_tables],
        scheduled_cached_reqs=SimpleNamespace(new_block_ids=list(cached_tables)),
    )


def test_grouped_copy_only_writes_selected_pages(grouped_copy_runner, monkeypatch):
    runner = grouped_copy_runner
    copies = [KVCacheBlockCopy(0, 2), KVCacheBlockCopy(0, 3)]
    checkpoint = object()
    out = _make_grouped_copy_output(copies, new_tables=[([2], [])], cached_tables=[None, ([3], [])])
    out.mamba_prefill_checkpoints = checkpoint
    gdn = runner.kv_caches_by_layer["gdn"]
    attention = runner.kv_caches_by_layer["attention"]
    untouched = attention.clone()

    def prepare_requests(self, output):
        assert output.kv_cache_block_copies is None
        assert output.mamba_prefill_checkpoints is checkpoint
        gdn[2:].zero_()

    def unexpected_stack(*args, **kwargs):
        pytest.fail("grouped copies should not stage a stack")

    monkeypatch.setattr(upstream.GPUModelRunner, "update_requests", prepare_requests)
    monkeypatch.setattr(torch, "stack", unexpected_stack)
    runner.update_requests(out)

    assert out.kv_cache_block_copies is copies
    assert torch.equal(gdn[2], gdn[0])
    assert torch.equal(gdn[3], gdn[0])
    assert torch.equal(attention, untouched)


@pytest.mark.parametrize(
    ("pairs", "tables", "has_replay"),
    [
        pytest.param([(0, 2)], [([0], [])], False, id="reverse-cow"),
        pytest.param([(0, 2)], [([2], [2])], False, id="ambiguous-group"),
        pytest.param([(0, 2)], [([], [], [2])], False, id="unknown-group"),
        pytest.param([(0, 2), (1, 2)], [([2], [])], False, id="duplicate-destination"),
        pytest.param([(0, 1), (1, 0)], [([0, 1], [])], False, id="dependent-copies"),
        pytest.param([(0, 2)], [([2], [])], True, id="replay-tracker"),
    ],
)
def test_grouped_copy_falls_back(grouped_copy_runner, monkeypatch, pairs, tables, has_replay):
    runner = grouped_copy_runner
    copies = [KVCacheBlockCopy(*pair) for pair in pairs]
    if has_replay:
        runner.replayssm_block_copy_tensors = torch.ones(2)
    original = list(runner.kv_caches_by_layer.values())
    output = _make_grouped_copy_output(copies, new_tables=tables)
    seen = []

    def prepare_requests(self, output):
        seen.append(output.kv_cache_block_copies)

    monkeypatch.setattr(upstream.GPUModelRunner, "update_requests", prepare_requests)
    runner.update_requests(output)
    assert len(seen) == 1 and seen[0] is copies
    assert all(a is b for a, b in zip(original, runner.kv_caches_by_layer.values()))


@pytest.mark.parametrize("components", [list, tuple])
def test_grouped_copy_refreshes_views_when_component_changes(grouped_copy_runner, monkeypatch, components):
    runner = grouped_copy_runner
    copies = [KVCacheBlockCopy(0, 2)]
    output = _make_grouped_copy_output(copies, new_tables=[([2], [])])
    conv_state = runner.kv_caches_by_layer["gdn"]
    old_ssm_state = torch.arange(32, 64).reshape(4, 8)
    runner.kv_caches_by_layer["gdn"] = components([conv_state, old_ssm_state])

    monkeypatch.setattr(upstream.GPUModelRunner, "update_requests", lambda self, output: None)
    runner.update_requests(output)
    assert torch.equal(conv_state[2], conv_state[0])
    assert torch.equal(old_ssm_state[2], old_ssm_state[0])

    conv_state[2].fill_(-2)
    old_ssm_state[2].fill_(-1)
    new_ssm_state = torch.arange(64, 96).reshape(4, 8)
    runner.kv_caches_by_layer["gdn"] = components([conv_state, new_ssm_state])
    runner.update_requests(output)

    assert torch.equal(conv_state[2], conv_state[0])
    assert torch.equal(new_ssm_state[2], new_ssm_state[0])
    assert (old_ssm_state[2] == -1).all()


def test_grouped_copy_uses_bound_planes(grouped_copy_runner, monkeypatch):
    from vllm_ascend.attention.kv_cache_views import KVCacheComponentPlanes

    runner = grouped_copy_runner
    raw = torch.arange(64).reshape(4, 1, 2, 8)
    runner.kv_caches_by_layer["attention"] = raw
    runner.kv_cache_config.kv_cache_groups[1].kv_cache_specs = {"attention": SimpleNamespace()}
    planes = KVCacheComponentPlanes(raw.view(2, 4, 8).unbind())
    runner.compilation_config.static_forward_context["attention"] = SimpleNamespace(kv_cache=planes)
    expected = raw.clone().view(2, 4, 8)
    expected[:, 2] = expected[:, 0]
    untouched = runner.kv_caches_by_layer["gdn"].clone()
    output = _make_grouped_copy_output([KVCacheBlockCopy(0, 2)], new_tables=[([], [2])])

    def prepare_requests(self, output):
        assert output.kv_cache_block_copies is None

    monkeypatch.setattr(upstream.GPUModelRunner, "update_requests", prepare_requests)
    runner.update_requests(output)
    assert torch.equal(raw.view_as(expected), expected)
    assert torch.equal(runner.kv_caches_by_layer["gdn"], untouched)


@pytest.mark.parametrize(
    "case", ["host-id", "other-device", "mixed-components", "missing", "stale-planes", "conflicting-planes"]
)
def test_grouped_copy_rejects_unsafe_batch(grouped_copy_runner, monkeypatch, case):
    from vllm_ascend.attention.kv_cache_views import KVCacheComponentPlanes

    runner = grouped_copy_runner
    caches = runner.kv_caches_by_layer
    group = runner.kv_cache_config.kv_cache_groups[1]
    original = caches["gdn"].clone()
    if case == "host-id":
        # Reverse device CoW has no table entry, but a host block has the same ID.
        group.host_resident = True
    elif case == "other-device":
        caches["attention"] = torch.empty(4, 8, device="meta")
    elif case == "mixed-components":
        caches["attention"] = (caches["attention"], torch.empty(4, 8, device="meta"))
    elif case == "missing":
        caches["attention"] = None
    else:
        raw = caches["attention"].view(4, 1, 1, 8)
        if case == "conflicting-planes":
            group.layer_names.append("alias")
        group.kv_cache_specs = dict.fromkeys(group.layer_names, SimpleNamespace())
        for name, width in zip(group.layer_names, (4, 2)):
            caches[name] = raw
            backing = raw.clone() if case == "stale-planes" else raw
            parts = backing.view(-1).split([4 * width, 32 - 4 * width])
            planes = KVCacheComponentPlanes(tuple(t.view(4, -1) for t in parts))
            runner.compilation_config.static_forward_context[name] = SimpleNamespace(kv_cache=planes)

    copies = [KVCacheBlockCopy(0, 2), KVCacheBlockCopy(1, 3)]
    output = _make_grouped_copy_output(copies, new_tables=[([2], [3])])
    seen = []
    monkeypatch.setattr(
        upstream.GPUModelRunner, "update_requests", lambda self, out: seen.append(out.kv_cache_block_copies)
    )
    runner.update_requests(output)
    assert len(seen) == 1 and seen[0] is copies
    assert torch.equal(caches["gdn"], original)
