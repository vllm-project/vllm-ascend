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

from vllm_ascend.patch.worker import patch_model_runner
from vllm_ascend.utils import vllm_version_is


@pytest.mark.parametrize("mode", ["no-draft", "decode", "context-only", "skip-verify"])
def test_initialize_kv_cache_preserves_target_mapping(mode):
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.v1.attention.backend import AttentionBackend, AttentionMetadataBuilder
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import KVCacheGroup

    from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
    from vllm_ascend.worker.v2.attn_utils import build_attn_metadata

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
    cache_spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float16)
    groups = [KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(cache_spec)}) for name in names]
    cache = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups)
    # Stop after the real builder setup, before device allocation.
    runner.model_state.get_additional_cg_support.side_effect = StopIteration("built attention groups")
    with (
        patch.object(upstream, "init_attn_backend", wraps=upstream.init_attn_backend) as init,
        pytest.raises(StopIteration, match="built attention groups"),
    ):
        patch_model_runner.initialize_kv_cache(runner, cache)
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


def test_initialize_hisparse_slab_padding_survives_both_runner_copies():
    pytest.importorskip("vllm.v1.hisparse.backend")
    pytest.importorskip("vllm.v1.hisparse.binding")
    from vllm.v1.hisparse import binding
    from vllm.v1.kv_cache_interface import KVCacheLayout, KVCacheTensor, SparseCacheRole

    from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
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
        (indexer_view,) = kv_caches["indexer"]
        assert indexer_view.untyped_storage().data_ptr() % alignment == 0
        return []

    def initialize_upstream(runner_config, allocation_context):
        assert runner_config is not config
        patch_model_runner.initialize_kv_cache(runner, runner_config, kv_cache_allocation_context=allocation_context)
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
    (view,) = views["indexer"]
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
def test_initialize_preserves_connector_containers_and_flattens_runner_cache(is_profiling, has_trackers):
    k, v, conv, ssm, single = [torch.empty(3, 4) for _ in range(5)]
    other = torch.empty(3, 4, device="meta")
    mamba_states = [conv, ssm]
    if has_trackers and not vllm_version_is("0.36.0"):
        mamba_states.append(torch.zeros((3, 2), dtype=torch.int32))
    caches = {"attention": (k, None, v), "mamba": mamba_states, "single": single, "other": other}
    expected_runner_cache_ids = [id(tensor) for tensor in (k, v, *mamba_states, single)]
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
    runner._register_sparse_kv_caches.side_effect = lambda _: registration_order.append("offload")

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
    runner._register_sparse_kv_caches.assert_called_once_with(caches)
    runner.model_state.initialize_kv_cache.assert_called_once_with(runner.kv_cache_config, persistent_tables)
    if is_profiling:
        assert registration_order == ["allocate", "offload", "model_state"]
        connector.assert_not_called()
        assert runner.kv_connector is upstream.NO_OP_KV_CONNECTOR
    else:
        assert registration_order == ["allocate", "offload", "model_state", "connector"]
        connector.assert_called_once_with(runner.vllm_config, runner.kv_cache_config, caches, runner.output_copy_stream)
        assert connector.call_args.args[2] is caches
        assert type(caches["attention"]) is tuple
        assert type(caches["mamba"]) is list
        assert caches["attention"][2] is v
        assert caches["mamba"][1] is ssm
        assert caches["other"] is other


def test_initialize_builds_aux_output_connector_when_enabled():
    """The vendored initializer keeps upstream's AuxOutput connector wiring."""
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
    aux_symbol = "get_aux_output_connector" if vllm_version_is("0.36.0") else "attach_aux_output_connector"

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
        patch.object(upstream, aux_symbol, return_value=connector) as aux_attach,
    ):
        upstream.GPUModelRunner.initialize_kv_cache(runner, config, is_profiling=False)

    # The initializer deep-copies the config, so assert against the resolved one
    # (identity shortcut) instead of comparing the original object by value.
    # Main creates the connector without the KV-cache config and
    # initializes its storage once the layout is resolved.
    if vllm_version_is("0.36.0"):
        aux_attach.assert_called_once_with(runner.model, runner.vllm_config)
        assert runner.aux_output_connector is connector
    else:
        aux_attach.assert_called_once_with(runner)
    connector.initialize_output_storage.assert_called_once_with(runner.kv_cache_config)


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


@pytest.fixture
def grouped_copy_runner():
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    runner = object.__new__(NPUModelRunner)
    runner.kv_cache_config = SimpleNamespace(
        num_blocks=4,
        kv_cache_groups=[SimpleNamespace(layer_names=["gdn"]), SimpleNamespace(layer_names=["attention"])],
    )
    runner.kv_caches_by_layer = {
        "gdn": torch.arange(32).reshape(4, 8),
        "attention": torch.arange(32, 64).reshape(4, 8),
    }
    runner._cow_page_views = {}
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
    assert not runner._cow_page_views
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


@pytest.mark.parametrize("unknown_first", [False, True])
def test_mixed_copy_keeps_full_pages_for_unowned_blocks(grouped_copy_runner, monkeypatch, unknown_first):
    from vllm_ascend.worker import utils

    runner = grouped_copy_runner
    main = runner.kv_caches_by_layer["attention"]
    state = main[:, 1:4]
    runner.kv_caches_by_layer["gdn"] = (state, None)
    extra = main.clone() + 100
    runner.kv_caches = [main, state, extra]
    copies = [KVCacheBlockCopy(0, 2), KVCacheBlockCopy(1, 3)]
    if unknown_first:
        copies.reverse()
    output = _make_grouped_copy_output(copies, cached_tables=[None, ([2], [])])
    seen: list[int] = []
    copy_pages = utils._copy_disjoint_kv_pages

    def track(blocks, items):
        assert output.kv_cache_block_copies is copies
        seen.extend(item.dst_block_id for item in items)
        copy_pages(blocks, items)

    def prepare_requests(self, out):
        assert out.kv_cache_block_copies is None
        main[2:].zero_()
        extra[2:].zero_()

    monkeypatch.setattr(upstream.GPUModelRunner, "update_requests", prepare_requests)
    monkeypatch.setattr(utils, "_copy_disjoint_kv_pages", track)
    runner.update_requests(output)
    assert output.kv_cache_block_copies is copies
    assert seen == ([3, 3, 2] if unknown_first else [2, 3, 3])
    assert torch.equal(state[2], state[0])
    assert main[2, 0] == 0 and not main[2, 4:].any() and not extra[2].any()
    assert torch.equal(main[3], main[1]) and torch.equal(extra[3], extra[1])


@pytest.mark.parametrize("layout", ["shifted", "different-pitch", "absent", "not-on-device"])
def test_mixed_copy_cannot_prove_layout(grouped_copy_runner, monkeypatch, layout):
    runner = grouped_copy_runner
    data = torch.arange(12)
    if layout == "shifted":
        runner.kv_caches = [data[:4], data[1:5]]
    elif layout == "different-pitch":
        runner.kv_caches = [data[::3], data[:8:2]]
    elif layout == "not-on-device":
        runner.kv_caches = [data[:4]]
    if layout in ("shifted", "different-pitch"):
        runner.kv_caches_by_layer["gdn"] = runner.kv_caches[0]
    copies = [KVCacheBlockCopy(0, 2), KVCacheBlockCopy(1, 3)]
    output = _make_grouped_copy_output(copies, new_tables=[([2], [])])

    def prepare_requests(self, out):
        assert out.kv_cache_block_copies is copies

    monkeypatch.setattr(upstream.GPUModelRunner, "update_requests", prepare_requests)
    runner.update_requests(output)
    assert not runner._cow_page_views


@pytest.mark.parametrize("strides", [(8, 0, 1), (8, 1, 1)])
def test_mixed_copy_uses_parent_when_state_has_internal_overlap(grouped_copy_runner, monkeypatch, strides):
    runner = grouped_copy_runner
    main = torch.arange(32).reshape(4, 8)
    state = main.as_strided((4, 2, 2), strides, storage_offset=1)
    runner.kv_caches_by_layer["gdn"] = state
    runner.kv_caches = [state, main]
    copies = [KVCacheBlockCopy(0, 2), KVCacheBlockCopy(1, 3)]
    output = _make_grouped_copy_output(copies, new_tables=[([2], [])])

    def prepare_requests(self, out):
        from vllm_ascend.worker import utils

        assert out.kv_cache_block_copies is copies
        utils.copy_kv_cache_blocks_inplace(self.kv_caches, 4, copies)

    monkeypatch.setattr(upstream.GPUModelRunner, "update_requests", prepare_requests)
    runner.update_requests(output)
    assert torch.equal(main[2:], main[:2])


def test_mixed_copy_restores_scheduler_output_on_error(grouped_copy_runner, monkeypatch):
    runner = grouped_copy_runner
    runner.kv_caches = list(runner.kv_caches_by_layer.values())
    copies = [KVCacheBlockCopy(0, 2), KVCacheBlockCopy(1, 3)]
    output = _make_grouped_copy_output(copies, new_tables=[([2], [])])
    before = [view.clone() for view in runner.kv_caches]

    def prepare_requests(self, out):
        assert out.kv_cache_block_copies is None
        raise RuntimeError("failed to zero cache")

    monkeypatch.setattr(upstream.GPUModelRunner, "update_requests", prepare_requests)
    with pytest.raises(RuntimeError, match="failed to zero cache"):
        runner.update_requests(output)
    assert output.kv_cache_block_copies is copies
    assert all(torch.equal(a, b) for a, b in zip(runner.kv_caches, before))


@pytest.mark.parametrize("cause", ["replay", "conflict", "overlap", "duplicate", "invalid"])
def test_mixed_copy_rejects_unsafe_batch(grouped_copy_runner, monkeypatch, cause):
    runner = grouped_copy_runner
    runner.kv_caches = list(runner.kv_caches_by_layer.values())
    copies = [KVCacheBlockCopy(0, 2), KVCacheBlockCopy(1, 3)]
    if cause == "replay":
        runner.replayssm_block_copy_tensors = torch.ones(2)
    elif cause == "overlap":
        copies[1] = KVCacheBlockCopy(2, 3)
    elif cause == "duplicate":
        copies.append(KVCacheBlockCopy(0, 3))
    elif cause == "invalid":
        copies[1] = KVCacheBlockCopy(1, 4)
    tables: list[tuple[list[int], list[int]]] = [([2], [])]
    if cause == "conflict":
        tables.append(([], [2]))
    output = _make_grouped_copy_output(copies, new_tables=tables)

    def prepare_requests(self, out):
        assert out.kv_cache_block_copies is copies

    monkeypatch.setattr(upstream.GPUModelRunner, "update_requests", prepare_requests)
    runner.update_requests(output)
    assert not runner._cow_page_views


@pytest.mark.parametrize(
    ("owners", "split"),
    [
        pytest.param([0, 0, 1], False, id="more-calls"),
        pytest.param([0, 1, 1], True, id="fewer-calls"),
        pytest.param([0, 1], True, id="same-calls-fewer-bytes"),
    ],
)
def test_mixed_copy_weighs_views_by_destination_count(grouped_copy_runner, monkeypatch, owners, split):
    from vllm_ascend.worker import utils

    runner = grouped_copy_runner
    runner.kv_cache_config.num_blocks = 8
    main = torch.arange(8 * 128).reshape(8, 128)
    states = tuple(main[:, i : i + 32] for i in (0, 32, 64))
    extra = main.clone() + 2000
    # The full plan collapses the three state views into their parent.
    runner.kv_caches_by_layer = {"gdn": states, "attention": main}
    runner.kv_caches = [main, *states, extra]
    copies = [KVCacheBlockCopy(i, i + 4) for i in range(len(owners) + 1)]
    tables: tuple[list[int], list[int]] = ([], [])
    for i, owner in enumerate(owners):
        tables[owner].append(i + 4)
    output = _make_grouped_copy_output(copies, new_tables=[tables])

    def prepare_requests(self, out):
        if split:
            assert out.kv_cache_block_copies is None
        else:
            assert out.kv_cache_block_copies is copies
            utils.copy_kv_cache_blocks_inplace(self.kv_caches, 8, copies)

    monkeypatch.setattr(upstream.GPUModelRunner, "update_requests", prepare_requests)
    before = main.clone()
    runner.update_requests(output)
    assert output.kv_cache_block_copies is copies
    assert torch.equal(main[4, :96], before[0, :96])
    assert torch.equal(main[4, 96:], before[4 if split else 0, 96:])
    assert torch.equal(extra[len(owners) + 4], extra[len(owners)])


def _prefill_cow_pair(runner, packed=True, scratch=1):
    from array import array

    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager

    runner.vllm_config = SimpleNamespace(
        kv_transfer_config=None,
        scheduler_config=SimpleNamespace(scheduler_cls=None),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )
    runner.kv_cache_config.block_pool_ids = (0, 0)
    runner.kv_cache_config.num_blocks = 8
    gdn, attention = runner.kv_cache_config.kv_cache_groups
    gdn.block_size = 4096
    gdn.manager_cls = MambaManager
    gdn.manager_config = SimpleNamespace(
        params=MambaManager.Params(enable_prefix_caching=True, num_speculative_blocks=scratch)
    )
    attention.manager_cls = FullAttentionManager
    runner.kv_caches_by_layer = {name: tensor.view(8, -1) for name, tensor in runner.kv_caches_by_layer.items()}
    runner.kv_caches = list(runner.kv_caches_by_layer.values())
    tables = ([1, 2, *range(3, 3 + scratch)], [6])
    request = SimpleNamespace(req_id="reader", num_computed_tokens=4096, prompt_len=4610)
    if packed:
        request.packed_block_ids = tuple(array("i", ids) for ids in tables)
    else:
        request.block_ids = tables

    first = _make_grouped_copy_output(None)
    first.scheduled_new_reqs = [request]
    first.num_scheduled_tokens = {"reader": 512}
    first.scheduled_spec_decode_tokens = {}
    second = _make_grouped_copy_output([KVCacheBlockCopy(2, 7)], cached_tables=[None])
    second.num_scheduled_tokens = {"reader": 2}
    second.scheduled_cached_reqs.req_ids = ["reader"]
    second.scheduled_cached_reqs.num_computed_tokens = [4608]
    second.scheduled_cached_reqs.num_output_tokens = [0]
    second.finished_req_ids = set()
    second.preempted_req_ids = None
    return first, second


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("scratch", [0, 1, 3])
def test_cow_prefill_tail_uses_live_column_once(grouped_copy_runner, monkeypatch, packed, scratch):
    runner = grouped_copy_runner
    first, second = _prefill_cow_pair(runner, packed, scratch)
    calls = []
    monkeypatch.setattr(
        upstream.GPUModelRunner, "update_requests", lambda self, output: calls.append(output.kv_cache_block_copies)
    )
    copies = second.kv_cache_block_copies
    gdn = runner.kv_caches_by_layer["gdn"].view(8, -1)
    other = runner.kv_caches_by_layer["attention"]
    before = other.clone()
    runner.update_requests(first)
    runner.update_requests(second)
    assert calls == [None, None]
    assert second.kv_cache_block_copies is copies
    assert torch.equal(gdn[2], gdn[7])
    assert torch.equal(other, before)
    assert not runner._cow_page_views
    runner.update_requests(second)
    assert calls[-1] is copies


@pytest.mark.parametrize(
    "case",
    [
        "complete",
        "preempted",
        "released",
        "rewound",
        "reused",
        "decode",
        "scratch",
        "pool",
        "connector",
        "layout",
        "missing",
        "conflict",
        "gap",
        "spec",
        "missing-table",
        "null-table",
        "null-packed-table",
    ],
)
def test_cow_prefill_tail_falls_back(grouped_copy_runner, monkeypatch, case):
    runner = grouped_copy_runner
    first, second = _prefill_cow_pair(runner)
    calls = []
    monkeypatch.setattr(
        upstream.GPUModelRunner, "update_requests", lambda self, output: calls.append(output.kv_cache_block_copies)
    )
    if case == "complete":
        first.scheduled_new_reqs[0].prompt_len = 4608
    elif case == "preempted":
        second.preempted_req_ids = {"reader"}
    elif case == "released":
        second.finished_req_ids = {"reader"}
    elif case == "rewound":
        second.scheduled_cached_reqs.num_computed_tokens = [4096]
    elif case == "reused":
        second.scheduled_new_reqs = first.scheduled_new_reqs
        second.scheduled_spec_decode_tokens = {}
    elif case == "decode":
        second.scheduled_cached_reqs.num_output_tokens = [1]
    elif case == "scratch":
        second.kv_cache_block_copies = [KVCacheBlockCopy(3, 7)]
    elif case == "pool":
        runner.kv_cache_config.block_pool_ids = (0, 1)
    elif case == "connector":
        runner.vllm_config.kv_transfer_config = object()
    elif case == "layout":
        runner.kv_caches_by_layer["gdn"] = torch.arange(32).reshape(8, 4)
    elif case == "missing":
        runner.kv_caches = []
    elif case == "conflict":
        second.scheduled_cached_reqs.new_block_ids = [([], [2])]
    elif case == "spec":
        first.scheduled_spec_decode_tokens = {"reader": [3]}
    elif case == "missing-table":
        del first.scheduled_new_reqs[0].packed_block_ids
    elif case == "null-table":
        del first.scheduled_new_reqs[0].packed_block_ids
        first.scheduled_new_reqs[0].block_ids = None
    elif case == "null-packed-table":
        first.scheduled_new_reqs[0].packed_block_ids = None

    runner.update_requests(first)
    if case == "gap":
        runner.update_requests(_make_grouped_copy_output(None))
    runner.update_requests(second)
    assert calls[-1] is second.kv_cache_block_copies
    assert not runner._cow_page_views


def test_cow_prefill_tail_failure_drops_witness(grouped_copy_runner, monkeypatch):
    runner = grouped_copy_runner
    first, second = _prefill_cow_pair(runner)
    copies = second.kv_cache_block_copies

    def update(self, output):
        if output is second:
            assert output.kv_cache_block_copies is None
            raise RuntimeError("injected update failure")

    monkeypatch.setattr(upstream.GPUModelRunner, "update_requests", update)
    runner.update_requests(first)
    with pytest.raises(RuntimeError, match="injected update failure"):
        runner.update_requests(second)
    assert second.kv_cache_block_copies is copies
    assert not runner._cow_prefill_tails


def test_cow_prefill_tail_coexists_with_table_and_full_copies(grouped_copy_runner, monkeypatch):
    runner = grouped_copy_runner
    first, second = _prefill_cow_pair(runner, scratch=0)
    # An in-flight state, a copy with unknown ownership, and a new attention block.
    copies = [KVCacheBlockCopy(2, 7), KVCacheBlockCopy(1, 4), KVCacheBlockCopy(6, 5)]
    second.kv_cache_block_copies = copies
    second.scheduled_cached_reqs.new_block_ids = [([], [5])]
    gdn, attention = (runner.kv_caches_by_layer[name] for name in ("gdn", "attention"))
    expected_gdn, expected_attention = gdn.clone(), attention.clone()
    expected_gdn[7], expected_gdn[4] = gdn[2], gdn[1]
    expected_attention[4], expected_attention[5] = attention[1], attention[6]

    def update(self, output):
        assert output.kv_cache_block_copies is None

    monkeypatch.setattr(upstream.GPUModelRunner, "update_requests", update)
    runner.update_requests(first)
    runner.update_requests(second)
    assert second.kv_cache_block_copies is copies
    assert torch.equal(gdn, expected_gdn)
    assert torch.equal(attention, expected_attention)
