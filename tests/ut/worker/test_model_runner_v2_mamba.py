import ast
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import vllm.v1.worker.gpu.cp_utils as _cp_utils
from vllm.config import AttentionConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor, MambaSpec
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from tests.ut.core.test_paired_sfa_cache import make_specs as make_paired_sfa_specs
from tests.ut.kvpp_utils import make_layer_cache_configs
from tests.ut.ops.test_gdn_attn_builder import (
    BatchSpec,
    _assert_reused_gdn_metadata_matches,
    _make_vllm_config,
    create_common_attn_metadata,
)
from vllm_ascend.attention import gdn_attn_builder
from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, LegacyMambaSpec, SlidingWindowSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.kimi_k3.paired_sfa_cache import paired_sfa_cache_groups
from vllm_ascend.ops.kimi_kda import KimiKDAHostMetadataBackend, KimiKDAHostMetadataBuilder
from vllm_ascend.ops.triton.mamba.graph_state import GDNGraphStateUpdater
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.device_metadata import DeviceMetadataStage, DeviceMetadataTask, TargetDeviceMetadata
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.v2.attn_utils import (
    _align_hybrid_attention_page_sizes,
    _allocate_kv_cache,
    _reshape_kv_cache_v2,
    get_kv_cache_spec,
)
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.model_states import init_asecnd_model_state
from vllm_ascend.worker.v2.model_states import mamba_hybrid as mamba_hybrid_module
from vllm_ascend.worker.v2.model_states.mamba_hybrid import (
    AscendMambaHybridModelState,
)

if not hasattr(_cp_utils, "prepare_dcp_local_seq_lens") and hasattr(_cp_utils, "maybe_prepare_dcp_local_seq_lens"):
    _cp_utils.prepare_dcp_local_seq_lens = (
        lambda dcp_local_seq_lens, seq_lens, num_reqs, dcp_size, dcp_rank, cp_interleave: None
    )


class _MetadataState(SimpleNamespace):
    # Metadata-only doubles still use the real model state checks.
    _check_finegrained_tp_idle_graph_step = AscendMambaHybridModelState._check_finegrained_tp_idle_graph_step
    _uses_global_mamba_pcp = AscendMambaHybridModelState._uses_global_mamba_pcp
    mamba_prefix_caching = AscendMambaHybridModelState.mamba_prefix_caching
    _get_aligned_state_index_views = AscendMambaHybridModelState._get_aligned_state_index_views
    with_idle_dp_attn_metadata = AscendMambaHybridModelState.with_idle_dp_attn_metadata


class _FakeAttentionBackend:
    uses_descriptor_cache_view = False

    @staticmethod
    def customize_spec(spec):
        return spec

    @staticmethod
    def get_supported_kernel_block_sizes(spec):
        # These layout tests use arbitrary block sizes without kernel alignment.
        return [MultipleOf(1)]

    @classmethod
    def get_supported_kernel_block_sizes_for_layers(cls, spec, layer_names):
        return cls.get_supported_kernel_block_sizes(spec)


def _mock_vllm_config():
    # Config for get_kv_cache_spec: attn_utils reads attention_config.indexer_kv_dtype.
    config = MagicMock()
    config.attention_config = AttentionConfig(indexer_kv_dtype="int8")
    config.cache_config.cache_dtype = "auto"
    return config


def _make_kv_cache_tensor(
    size: int,
    layer_names: list[str],
    page_size: int = 0,
    *,
    layer_stride: int | None = None,
    offset: int = 0,
) -> KVCacheTensor:
    """Build a KVCacheTensor; vLLM #51718 renamed shared_by -> layers on main."""
    return KVCacheTensor(
        size=size,
        layers=layer_names,
        layer_stride=page_size if layer_stride is None else layer_stride,
        block_stride=page_size,
        offset=offset,
    )


def _mamba_spec() -> MambaSpec:
    return MambaSpec(
        block_size=16,
        shapes=((2, 3), (2, 2)),
        dtypes=(torch.float16, torch.float32),
    )


def _kv_cache_config(
    spec: MambaSpec,
    *,
    num_blocks: int = 3,
) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            _make_kv_cache_tensor(
                num_blocks * spec.page_size_bytes,
                ["linear_attn"],
                spec.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["linear_attn"],
                kv_cache_spec=spec,
            )
        ],
    )


def _group(spec: MambaSpec):
    return SimpleNamespace(
        kernel_block_size=None,
        kv_cache_group_id=0,
        kv_cache_spec=spec,
        layer_names=["linear_attn"],
    )


def test_mamba_model_state_inherits_upstream_state_management():
    assert issubclass(AscendMambaHybridModelState, MambaHybridModelState)
    # preprocess_state is overridden on Ascend to defer the align pre-copy
    # behind layerwise KV pool loads; postprocess stays upstream.
    assert AscendMambaHybridModelState.preprocess_state is not MambaHybridModelState.preprocess_state
    assert AscendMambaHybridModelState.postprocess_state is MambaHybridModelState.postprocess_state


def test_mrv2_advertises_standardized_shared_kv_backing():
    assert NPUModelRunner.supports_standardized_shared_kv_backing is True


def _make_defer_state(kv_cache_config):
    """Build an AscendMambaHybridModelState without running __init__."""
    state = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    state.model = SimpleNamespace(get_mamba_state_copy_func=lambda: (MagicMock(), MagicMock()))
    state._align_mode = True
    state.prefix_caching = True
    state._mamba_group_ids = [0]
    state._mamba_spec = _mamba_spec()
    state._mamba_state_idx_gpu = torch.zeros(4, dtype=torch.int32)
    state._mamba_src_col_gpu = torch.full((4,), -1, dtype=torch.int32)
    state._mamba_src_off_gpu = torch.zeros(4, dtype=torch.int32)
    state._mamba_ctx = None
    state.num_accepted_tokens_gpu = torch.ones(4, dtype=torch.int32)
    state._layerwise_mamba_copy = None
    state._layer_state_ranges = None
    state._mamba_state_copy_funcs = {
        group.kv_cache_spec.mamba_type: tuple(MagicMock() for _ in group.kv_cache_spec.shapes)
        for group in kv_cache_config.kv_cache_groups
    }
    state._layer_state_ranges = state._get_layer_state_ranges(kv_cache_config)
    return state


@pytest.mark.parametrize("ple_first", [False, True])
def test_layerwise_copy_rows_follow_each_groups_state_types(ple_first):
    gdn = replace(_mamba_spec(), mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
    ple = replace(
        gdn,
        shapes=((9, 4),),
        dtypes=(torch.float16,),
        mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
    )
    groups = [
        KVCacheGroupSpec(
            layer_names=["layers.0.linear_attn", "layers.1.linear_attn"],
            kv_cache_spec=gdn,
        ),
        KVCacheGroupSpec(layer_names=["layers.1.ple"], kv_cache_spec=ple),
    ]
    if ple_first:
        groups.reverse()
    config = KVCacheConfig(num_blocks=3, kv_cache_tensors=[], kv_cache_groups=groups)
    state = _make_defer_state(config)
    state._mamba_group_ids = [0, 1]
    state._layer_state_ranges = None
    ranges = state._get_layer_state_ranges(config)
    offset = 1 if ple_first else 0
    assert ranges["layers.0.linear_attn"] == (offset, offset + 2)
    assert ranges["layers.1.linear_attn"] == (offset + 2, offset + 4)
    assert ranges["layers.1.ple"] == ((0, 1) if ple_first else (4, 5))
    assert max(end for _, end in ranges.values()) == 5


@patch("vllm_ascend.worker.v2.model_states.mamba_hybrid.preprocess_mamba_align_fused_kernel")
@patch("vllm_ascend.worker.v2.model_states.mamba_hybrid.get_kv_transfer_group")
@patch(
    "vllm_ascend.worker.v2.model_states.mamba_hybrid.has_kv_transfer_group",
    return_value=True,
)
def test_layerwise_connector_defers_mamba_pre_copy(mock_has_group, mock_get_group, mock_decision_kernel):
    connector = SimpleNamespace(
        prepare_mamba_state_copy=MagicMock(return_value=True),
        finish_mamba_state_copy=MagicMock(),
    )
    mock_get_group.return_value = connector
    spec = _mamba_spec()
    kv_cache_config = _kv_cache_config(spec)
    state = _make_defer_state(kv_cache_config)
    ctx = MagicMock(is_initialized=True)
    # vLLM main removed `MambaHybridModelState._ensure_align_ctx`; the
    # Ascend override must resolve the context built in initialize_kv_cache.
    state._mamba_ctx = ctx
    input_batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.arange(2, dtype=torch.int32),
        query_start_loc=torch.zeros(3, dtype=torch.int32),
    )
    num_computed = torch.zeros(4, dtype=torch.int32)

    state.preprocess_state(input_batch, (), kv_cache_config, num_computed)

    # Decision kernel still runs; the bulk pre-copy launch is skipped.
    mock_decision_kernel.__getitem__.assert_called_once()
    ctx.run_fused_precopy.assert_not_called()
    connector.prepare_mamba_state_copy.assert_called_once_with(state)
    assert state._layerwise_mamba_copy is not None
    assert state._layerwise_mamba_copy.pending_layers == {"linear_attn"}

    # Next step's preprocess validates every deferred layer executed.
    with patch("vllm.v1.worker.mamba_utils.precopy_mamba_align_fused_kernel"):
        state.do_mamba_copy_for_layer("linear_attn")
    state.preprocess_state(input_batch, (), kv_cache_config, num_computed)
    connector.finish_mamba_state_copy.assert_called_once()


def test_ensure_align_ctx_preserves_initialized_persistent_tables():
    spec = _mamba_spec()
    kv_cache_config = _kv_cache_config(spec)
    state = _make_defer_state(kv_cache_config)
    persistent_tables = torch.tensor([11, 22], dtype=torch.int64)
    aligned_index_tables = torch.tensor([33, 44], dtype=torch.int64)
    ctx = SimpleNamespace(
        is_initialized=True,
        block_table_ptrs=persistent_tables,
        aligned_index_block_table_ptrs=aligned_index_tables,
        initialize_from_forward_context=MagicMock(),
    )
    state._mamba_ctx = ctx
    batch_tables = (torch.tensor([[7], [2]], dtype=torch.int32),)

    assert state._ensure_align_ctx(kv_cache_config, [0], batch_tables) is ctx

    # Incoming attention tables are batch ordered. They must not replace the
    # persistent request-slot pointers installed by initialize_kv_cache.
    assert ctx.block_table_ptrs is persistent_tables
    assert ctx.aligned_index_block_table_ptrs is aligned_index_tables
    ctx.initialize_from_forward_context.assert_not_called()


def test_ensure_align_ctx_lazily_recreates_mamba_ctx():
    # The align context can be absent when preprocess_state runs (e.g. it was
    # torn down by the CUDA-graph memory profiler), so the main-lane override
    # must lazily (re)create it like the v0.31.0 base helper did.
    spec = _mamba_spec()
    kv_cache_config = _kv_cache_config(spec)
    state = _make_defer_state(kv_cache_config)
    state._mamba_state_copy_funcs = None
    state.max_num_reqs = 4
    state.device = torch.device("cpu")
    state.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    copy_funcs = {"mamba": [MagicMock()]}
    state.model = SimpleNamespace(get_mamba_state_copy_funcs=MagicMock(return_value=copy_funcs))

    ctx = MagicMock()
    ctx.is_initialized = False
    with (
        patch(
            "vllm_ascend.worker.v2.model_states.mamba_hybrid.get_mamba_groups",
            return_value={spec: [0]},
        ),
        patch("vllm_ascend.worker.v2.model_states.mamba_hybrid.validate_mamba_state_copy_funcs"),
        patch(
            "vllm_ascend.worker.v2.model_states.mamba_hybrid.MambaSpecDecodeGPUContext.create",
            autospec=True,
            return_value=ctx,
        ) as mock_create,
    ):
        block_table = torch.zeros(3, dtype=torch.int32)
        result = state._ensure_align_ctx(kv_cache_config, [0], (block_table,))
        ctx.is_initialized = True
        assert state._ensure_align_ctx(kv_cache_config, [0], (block_table,)) is ctx

    assert result is ctx
    assert state._mamba_ctx is ctx
    assert state._mamba_state_copy_funcs is copy_funcs
    mock_create.assert_called_once()
    # Enforce the installed upstream signature, rather than accepting any
    # keyword/omitted argument through an unconstrained MagicMock.
    assert (
        mock_create.call_args.kwargs["forward_context"] is state.vllm_config.compilation_config.static_forward_context
    )
    ctx.initialize_from_forward_context.assert_called_once_with(
        kv_cache_config,
        state.vllm_config.compilation_config.static_forward_context,
        copy_funcs,
        [block_table],
    )


@patch("vllm.v1.worker.mamba_utils.precopy_mamba_align_fused_kernel")
def test_do_mamba_copy_for_layer_launches_one_sliced_kernel(mock_precopy_kernel):
    spec = _mamba_spec()
    kv_cache_config = _kv_cache_config(spec)
    state = _make_defer_state(kv_cache_config)
    ctx = MagicMock()
    state._layerwise_mamba_copy = SimpleNamespace(
        ctx=ctx,
        num_reqs=2,
        idx_mapping=torch.arange(2, dtype=torch.int32),
        pending_layers={"linear_attn"},
    )

    # Non-mamba layers and repeats are no-ops.
    state.do_mamba_copy_for_layer("layers.0.self_attn")
    mock_precopy_kernel.__getitem__.assert_not_called()
    state.do_mamba_copy_for_layer("linear_attn")
    state.do_mamba_copy_for_layer("linear_attn")
    mock_precopy_kernel.__getitem__.assert_called_once_with((2, 2))

    # The kernel sees one layer's (layer, state-type) metadata rows per
    # request row: grid == (num_reqs, num_state_types).
    launch = mock_precopy_kernel.__getitem__.return_value
    launch.assert_called_once()
    _, kwargs = launch.call_args
    assert kwargs["COPY_BLOCK_SIZE"] == 1024
    assert kwargs["HAS_IDX_MAPPING"] is True
    assert state._layerwise_mamba_copy.pending_layers == set()


@patch("vllm_ascend.worker.v2.model_states.mamba_hybrid.get_kv_transfer_group")
def test_deferred_copy_missing_layer_raises(mock_get_group):
    mock_get_group.return_value = SimpleNamespace(
        finish_mamba_state_copy=MagicMock(),
    )
    spec = _mamba_spec()
    kv_cache_config = _kv_cache_config(spec)
    state = _make_defer_state(kv_cache_config)
    state._layerwise_mamba_copy = SimpleNamespace(
        ctx=MagicMock(),
        num_reqs=1,
        idx_mapping=torch.arange(1, dtype=torch.int32),
        pending_layers={"linear_attn"},
    )

    with pytest.raises(RuntimeError, match="linear_attn"):
        state._finish_previous_layerwise_mamba_copy()


def test_prepare_inputs_propagates_padded_request_count():
    model_runner_path = Path(__file__).resolve().parents[3] / "vllm_ascend" / "worker" / "v2" / "model_runner.py"
    module = ast.parse(model_runner_path.read_text(encoding="utf-8"))
    prepare_inputs = next(
        node for node in ast.walk(module) if isinstance(node, ast.FunctionDef) and node.name == "_prepare_inputs_impl"
    )

    assignments = {
        target.id: node.value
        for node in ast.walk(prepare_inputs)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    query_start_loc_values = [
        ast.unparse(node.value)
        for node in ast.walk(prepare_inputs)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "query_start_loc" for target in node.targets)
    ]
    # prepare_inputs copies the rank-local padded request count from the
    # persistent input-buffer query_start_loc, then trims it in place.
    assert query_start_loc_values == [
        "self.input_buffers.query_start_loc",
        "query_start_loc[:num_reqs_padded + 1]",
        "self.input_buffers.query_start_loc",
    ]
    assert ast.unparse(assignments["seq_lens"]) == "self.input_buffers.seq_lens[:num_reqs_padded]"

    input_batch = next(
        node
        for node in ast.walk(prepare_inputs)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "AscendInputBatch"
    )
    keywords = {keyword.arg: keyword.value for keyword in input_batch.keywords}
    padded_count = keywords["num_reqs_after_padding"]
    assert isinstance(padded_count, ast.Name)
    assert padded_count.id == "num_reqs_padded"


@patch("vllm_ascend.worker.v2.model_states.mamba_hybrid.build_attn_metadata")
@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.FULL, CUDAGraphMode.NONE])
@pytest.mark.parametrize("recover", [False, True])
def test_prepare_attn_keeps_actual_counts_separate_from_padding(
    mock_build_attn_metadata, num_spec, graph_mode, recover
):
    expected_metadata = {"gdn": object()}
    mock_build_attn_metadata.return_value = expected_metadata
    state = _MetadataState(
        vllm_config=SimpleNamespace(
            num_speculative_tokens=num_spec,
            num_spec_tokens_for_verification=num_spec,
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        ),
        device_metadata=None,
        num_accepted_tokens_gpu=torch.tensor([2, 3], dtype=torch.int32),
        max_model_len=1024,
        recoverssm=SimpleNamespace(record_step=MagicMock()) if recover else None,
        _align_mode=False,
        prefix_caching=False,
    )
    input_batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=4,
        mamba_prefill_checkpoints=None,
        num_tokens=2 * (num_spec + 1),
        num_tokens_after_padding=4 * (num_spec + 1),
        is_prefilling_np=np.array([False, False, False, False]),
        prefill_runs_as_decode_np=np.array([False, False, False, False]),
        idx_mapping=torch.tensor([0, 1, 99, 99]),
        num_draft_tokens_per_req=np.full(4, num_spec, dtype=np.int32),
        num_scheduled_tokens=np.full(4, num_spec + 1, dtype=np.int32),
        query_start_loc=torch.arange(5, dtype=torch.int32) * (num_spec + 1),
        query_start_loc_np=np.arange(5, dtype=np.int32) * (num_spec + 1),
        seq_lens=None,
        dcp_local_seq_lens=None,
        seq_lens_np=np.ones(4, dtype=np.int32),
        positions=None,
        attn_state=None,
    )

    metadata = AscendMambaHybridModelState.prepare_attn(
        state,
        input_batch=input_batch,
        cudagraph_mode=graph_mode,
        block_tables=(),
        slot_mappings=torch.empty(0, dtype=torch.int64),
        attn_groups=[],
        kv_cache_config=MagicMock(),
    )

    assert metadata is expected_metadata
    if recover:
        state.recoverssm.record_step.assert_called_once_with(expected_metadata, [], for_capture=False)
    kwargs = mock_build_attn_metadata.call_args.kwargs
    assert kwargs["num_actual_reqs"] == 2
    assert kwargs["num_actual_tokens"] == 2 * (num_spec + 1)
    graph_requests = 4 if graph_mode == CUDAGraphMode.FULL else 2
    assert kwargs["num_reqs"] == graph_requests
    assert kwargs["num_tokens"] == graph_requests * (num_spec + 1)
    model_metadata = kwargs["model_specific_attn_metadata"]
    if num_spec:
        assert model_metadata.num_decode_draft_tokens_cpu.tolist() == [num_spec] * graph_requests
        assert model_metadata.num_accepted_tokens.tolist() == [2, 3] + [1] * (graph_requests - 2)
    else:
        assert model_metadata.num_decode_draft_tokens_cpu is None
        assert model_metadata.num_accepted_tokens is None


@patch("vllm_ascend.worker.v2.model_states.mamba_hybrid.build_attn_metadata")
@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.FULL, CUDAGraphMode.NONE])
@pytest.mark.parametrize("num_draft_tokens", [None, 0, 3])
@pytest.mark.parametrize("adaptive", [False, True])
def test_prepare_attn_classifies_one_token_prompt_tails(
    mock_build_attn_metadata, graph_mode, num_draft_tokens, adaptive
):
    """vLLM #58400 requires prompt-tail drafts to use rollback-capable decode metadata."""
    drafts_missing = num_draft_tokens is None
    num_draft_tokens = num_draft_tokens or 0
    state = _MetadataState(
        vllm_config=SimpleNamespace(
            num_speculative_tokens=3,
            num_spec_tokens_for_verification=3,
            speculative_config=SimpleNamespace(enable_adaptive_verification=adaptive),
            parallel_config=SimpleNamespace(),
        ),
        num_accepted_tokens_gpu=torch.tensor([1, 2, 3], dtype=torch.int32),
        max_model_len=1024,
        recoverssm=None,
        _align_mode=False,
        prefix_caching=False,
    )
    input_batch = SimpleNamespace(
        num_reqs=3,
        num_reqs_after_padding=3,
        mamba_prefill_checkpoints=None,
        num_tokens=6 + 2 * num_draft_tokens,
        num_tokens_after_padding=6 + 2 * num_draft_tokens,
        is_prefilling_np=np.array([True, True, False]),
        prefill_runs_as_decode_np=np.array([True, False, False]),
        idx_mapping=torch.arange(3),
        num_draft_tokens_per_req=np.array([num_draft_tokens, 0, num_draft_tokens]),
        num_scheduled_tokens=np.array([num_draft_tokens + 1, 4, num_draft_tokens + 1]),
        query_start_loc=torch.tensor([0, 1, 5, 6], dtype=torch.int32)
        + torch.tensor([0, 1, 1, 2], dtype=torch.int32) * num_draft_tokens,
        query_start_loc_np=np.array([0, 1, 5, 6], dtype=np.int32)
        + np.array([0, 1, 1, 2], dtype=np.int32) * num_draft_tokens,
        seq_lens=None,
        dcp_local_seq_lens=None,
        seq_lens_np=np.array([128, 4, 64]),
        positions=None,
        attn_state=None,
    )
    if drafts_missing:
        input_batch.num_draft_tokens_per_req = None
    if adaptive and num_draft_tokens:
        input_batch.num_scheduled_tokens = np.array([2, 4, 2])
        input_batch.query_start_loc_np = np.array([0, 2, 6, 8], dtype=np.int32)
        input_batch.query_start_loc = torch.tensor([0, 1, 5, 8], dtype=torch.int32)
        input_batch.num_tokens = input_batch.num_tokens_after_padding = 8
    AscendMambaHybridModelState.prepare_attn(
        state,
        input_batch=input_batch,
        cudagraph_mode=graph_mode,
        block_tables=(),
        slot_mappings=torch.empty(0, dtype=torch.int64),
        attn_groups=[],
        kv_cache_config=MagicMock(),
    )
    metadata = mock_build_attn_metadata.call_args.kwargs["model_specific_attn_metadata"]
    assert metadata.is_prefilling.tolist() == [False, True, False]
    expected_drafts = num_draft_tokens
    assert metadata.num_decode_draft_tokens_cpu.tolist() == [expected_drafts, -1, expected_drafts]
    np.testing.assert_array_equal(input_batch.is_prefilling_np, [True, True, False])


@pytest.mark.parametrize("is_target", [False, True])
def test_kimi_pcp_metadata_respects_target_and_draft_groups(is_target):
    context = SimpleNamespace(global_batch=object(), global_block_tables=object(), global_slot_mappings=object())
    state = _MetadataState(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type="kimi_linear", linear_attn_config={"num_heads": 96})
            )
        ),
        pcp_manager=SimpleNamespace(
            is_target_attn_groups=MagicMock(return_value=is_target),
            build_attention_context=MagicMock(return_value=context),
        ),
        device_metadata=None,
        recoverssm=None,
    )
    mamba_group = _group(_mamba_spec())
    sfa_group = SimpleNamespace(kv_cache_spec=object())
    local_batch, blocks, slots = object(), object(), object()
    with patch.object(
        AscendMambaHybridModelState,
        "_build_attn_metadata_for_batch",
        side_effect=[{"sfa": "local"}, {"kda": "global"}] if is_target else [{"draft": "global"}],
    ) as build:
        result = AscendMambaHybridModelState.prepare_attn(
            state,
            local_batch,
            CUDAGraphMode.NONE,
            blocks,
            slots,
            [[sfa_group], [mamba_group]],
            MagicMock(),
        )
    state.pcp_manager.is_target_attn_groups.assert_called_once_with([[sfa_group], [mamba_group]])
    if not is_target:
        state.pcp_manager.build_attention_context.assert_not_called()
        assert result == {"draft": "global"}
        build.assert_called_once()
        assert build.call_args.args[1] is local_batch
        assert build.call_args.args[5] == [[sfa_group], [mamba_group]]
        assert build.call_args.kwargs == {"use_pcp_padding": False, "pcp_context": None}
        return
    assert result == {"sfa": "local", "kda": "global"}
    local, global_ = build.call_args_list
    assert local.args[1] is local_batch
    assert local.args[3] is blocks
    assert local.args[5] == [[sfa_group], []]
    assert local.kwargs == {"use_pcp_padding": True, "pcp_context": context}
    assert global_.args[1] is context.global_batch
    assert global_.args[3] is context.global_block_tables
    assert global_.args[5] == [[], [mamba_group]]
    assert global_.kwargs == {"use_pcp_padding": False, "pcp_context": context}


@pytest.mark.parametrize(
    ("graph_mode", "for_capture"),
    [
        (CUDAGraphMode.NONE, False),
        (CUDAGraphMode.NONE, True),
        (CUDAGraphMode.FULL, True),
        (CUDAGraphMode.FULL, False),
    ],
)
@pytest.mark.parametrize("is_dummy", [False, True])
@pytest.mark.parametrize("is_decode_sharded", [False, True])
def test_pcp_builds_metadata_in_one_device_lifecycle(graph_mode, for_capture, is_dummy, is_decode_sharded):
    owner = TargetDeviceMetadata()
    produce = MagicMock()
    task = DeviceMetadataTask(DeviceMetadataStage.ATTENTION, produce, 0)
    provider = SimpleNamespace(
        defer_device_metadata=lambda **kwargs: nullcontext(),
        take_device_metadata_tasks=MagicMock(return_value=(task,)),
    )
    groups = [
        [SimpleNamespace(kv_cache_spec=object(), get_metadata_builder=lambda _: provider)],
        [SimpleNamespace(kv_cache_spec=_mamba_spec(), get_metadata_builder=lambda _: provider)],
    ]
    local_batch = SimpleNamespace(is_dummy=is_dummy)
    use_global_mamba = not is_dummy or is_decode_sharded
    context = SimpleNamespace(
        global_batch=object() if use_global_mamba else local_batch,
        global_block_tables=object(),
        global_slot_mappings=object(),
    )
    state = _MetadataState(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type="kimi_linear", linear_attn_config={"num_heads": 96})
            )
        ),
        pcp_manager=SimpleNamespace(
            is_target_attn_groups=MagicMock(return_value=True),
            build_attention_context=MagicMock(return_value=context),
        ),
        device_metadata=owner,
        recoverssm=None,
    )
    sfa, kda = SimpleNamespace(), SimpleNamespace()
    with patch.object(
        AscendMambaHybridModelState,
        "_build_attn_metadata_for_batch",
        side_effect=[{"sfa": sfa}, {"kda": kda}] if use_global_mamba else [{"sfa": sfa, "kda": kda}],
    ) as build:
        result = AscendMambaHybridModelState.prepare_attn(
            state,
            local_batch,
            graph_mode,
            (),
            object(),
            groups,
            MagicMock(),
            for_capture=for_capture,
        )
    assert result == {"sfa": sfa, "kda": kda}
    assert build.call_count == (2 if use_global_mamba else 1)
    if use_global_mamba:
        assert build.call_args.args[1] is context.global_batch
    assert sfa.device_metadata_executor is owner.executor
    assert kda.device_metadata_executor is owner.executor
    provider.take_device_metadata_tasks.assert_called_once_with()
    if graph_mode == CUDAGraphMode.FULL or for_capture:
        produce.assert_not_called()
    if graph_mode == CUDAGraphMode.FULL and not for_capture:
        owner.finish_replay()
        assert not owner.executor.submission_in_flight
        return
    if for_capture:
        owner.begin_forward()
    produce.assert_called_once()
    owner.finish()
    assert not owner.executor.submission_in_flight


@patch("vllm_ascend.worker.v2.model_states.mamba_hybrid.build_attn_metadata")
@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
@pytest.mark.parametrize("use_pcp_padding", [False, True])
@pytest.mark.parametrize("has_pcp_context", [False, True])
def test_mamba_padding_is_independent_of_pcp_context(
    mock_build_attn_metadata, graph_mode, use_pcp_padding, has_pcp_context
):
    state = _MetadataState(
        vllm_config=SimpleNamespace(
            num_speculative_tokens=0, num_spec_tokens_for_verification=0, parallel_config=SimpleNamespace()
        ),
        max_model_len=1024,
        recoverssm=None,
        _align_mode=False,
        prefix_caching=False,
    )
    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=2,
        mamba_prefill_checkpoints=None,
        num_tokens=3,
        num_tokens_after_padding=8,
        is_dummy=False,
        is_prefilling_np=np.array([True]),
        prefill_runs_as_decode_np=None,
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        query_start_loc_np=np.array([0, 3], dtype=np.int32),
        num_scheduled_tokens=np.array([3], dtype=np.int32),
        seq_lens=None,
        dcp_local_seq_lens=None,
        seq_lens_np=np.array([3], dtype=np.int32),
        positions=None,
        attn_state=None,
    )
    context = object() if has_pcp_context else None
    AscendMambaHybridModelState._build_attn_metadata_for_batch(
        state,
        batch,
        graph_mode,
        (),
        torch.empty(0, dtype=torch.int64),
        [],
        MagicMock(),
        False,
        use_pcp_padding=use_pcp_padding,
        pcp_context=context,
    )

    kwargs = mock_build_attn_metadata.call_args.kwargs
    assert kwargs["num_tokens"] == (8 if graph_mode == CUDAGraphMode.FULL or use_pcp_padding else 3)
    assert kwargs["num_input_tokens"] == kwargs["num_tokens"]
    assert kwargs["num_actual_tokens"] == 3
    assert kwargs["num_reqs"] == (2 if graph_mode == CUDAGraphMode.FULL else 1)
    assert kwargs["pcp_context"] is context


@pytest.mark.parametrize("recover", [False, True])
@pytest.mark.parametrize("for_capture", [False, True])
@pytest.mark.parametrize("is_dummy", [False, True])
def test_glm_kpool_pcp_builds_mamba_metadata_from_global_requests(recover, for_capture, is_dummy):
    local_batch = SimpleNamespace(is_dummy=is_dummy)
    global_batch = SimpleNamespace(num_reqs=1)
    pcp_context = SimpleNamespace(
        global_batch=global_batch,
        global_block_tables=("global_table",),
        global_slot_mappings="global_slots",
    )
    pcp_manager = SimpleNamespace(
        shard_decode_requests=True,
        is_target_attn_groups=MagicMock(return_value=True),
        build_attention_context=MagicMock(return_value=pcp_context),
    )
    state = object.__new__(AscendMambaHybridModelState)
    vars(state).update(
        pcp_manager=pcp_manager,
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_kpool=4))),
        recoverssm=SimpleNamespace(record_step=MagicMock()) if recover else None,
    )
    mamba_spec = _mamba_spec()
    attn_groups = [[SimpleNamespace(kv_cache_spec=object())], [_group(mamba_spec)]]
    local_metadata = {"sfa": object()}
    mamba_metadata = SimpleNamespace(pcp_context=pcp_context)
    with patch.object(
        AscendMambaHybridModelState,
        "_build_attn_metadata_for_batch",
        side_effect=[local_metadata, {"linear_attn": mamba_metadata}],
    ) as build_batch:
        metadata = AscendMambaHybridModelState.prepare_attn(
            state,
            input_batch=local_batch,
            cudagraph_mode=CUDAGraphMode.NONE,
            block_tables=("local_table",),
            slot_mappings="local_slots",
            attn_groups=attn_groups,
            kv_cache_config=MagicMock(),
            for_capture=for_capture,
        )

    pcp_manager.is_target_attn_groups.assert_called_once_with(attn_groups)
    assert metadata == {"sfa": local_metadata["sfa"], "linear_attn": mamba_metadata}
    assert mamba_metadata.pcp_context is pcp_context
    if recover:
        state.recoverssm.record_step.assert_called_once_with(metadata, attn_groups, for_capture=for_capture)
    assert build_batch.call_args_list[0].args[1] is local_batch
    assert build_batch.call_args_list[0].args[5][0][0] is attn_groups[0][0]
    assert build_batch.call_args_list[0].args[5][1] == []
    assert build_batch.call_args_list[1].args[1] is global_batch
    assert build_batch.call_args_list[1].args[2] == CUDAGraphMode.NONE
    assert build_batch.call_args_list[1].args[3] == ("global_table",)
    assert build_batch.call_args_list[1].args[4] == "global_slots"
    assert build_batch.call_args_list[1].args[5][0] == []
    assert build_batch.call_args_list[1].args[5][1][0] is attn_groups[1][0]
    assert build_batch.call_args_list[0].kwargs == {"use_pcp_padding": True, "pcp_context": pcp_context}
    assert build_batch.call_args_list[1].kwargs == {"use_pcp_padding": False, "pcp_context": pcp_context}


@patch("vllm_ascend.worker.v2.model_states.mamba_hybrid.preprocess_mamba_align_fused_kernel")
def test_glm_kpool_pcp_advances_mamba_align_state_once_per_global_request(mock_kernel):
    global_batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping=torch.tensor([3], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
    )
    global_tables = (torch.zeros(1, 2, dtype=torch.int32),)
    pcp_context = SimpleNamespace(global_batch=global_batch, global_block_tables=global_tables)
    pcp_manager = SimpleNamespace(build_attention_context=MagicMock(return_value=pcp_context))
    spec = _mamba_spec()
    state = object.__new__(AscendMambaHybridModelState)
    vars(state).update(
        _align_mode=True,
        prefix_caching=True,
        pcp_manager=pcp_manager,
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_kpool=4))),
        _finish_previous_layerwise_mamba_copy=MagicMock(),
        _get_mamba_group_info=MagicMock(return_value=([0], spec)),
        _ensure_align_ctx=MagicMock(return_value=MagicMock()),
        _prepare_layerwise_mamba_copy=MagicMock(return_value=True),
        _mamba_state_idx_gpu=torch.zeros(4, dtype=torch.int32),
        num_accepted_tokens_gpu=torch.ones(4, dtype=torch.int32),
        _mamba_src_col_gpu=torch.zeros(4, dtype=torch.int32),
        _mamba_src_off_gpu=torch.zeros(4, dtype=torch.int32),
    )
    local_batch = SimpleNamespace(num_reqs=2)
    num_computed_tokens = torch.zeros(4, dtype=torch.int32)

    AscendMambaHybridModelState.preprocess_state(
        state, local_batch, (torch.ones(2, 2, dtype=torch.int32),), MagicMock(), num_computed_tokens
    )

    assert state._ensure_align_ctx.call_args.args[2] is global_tables
    assert mock_kernel.__getitem__.return_value.call_args.args[0] is global_batch.idx_mapping
    assert mock_kernel.__getitem__.return_value.call_args.args[3] is global_batch.query_start_loc
    assert mock_kernel.__getitem__.return_value.call_args.kwargs["MAMBA_BLOCK_SIZE"] == spec.block_size


@patch(
    "vllm_ascend.worker.v2.attn_utils.get_current_vllm_config",
    return_value=SimpleNamespace(
        kv_transfer_config=None, additional_config={}, model_config=SimpleNamespace(hf_config=SimpleNamespace())
    ),
)
def test_mamba_cache_reshape_uses_page_strided_state_tensors(_mock_config):
    spec = _mamba_spec()
    kv_cache_config = _kv_cache_config(spec)

    raw_caches = _allocate_kv_cache(
        kv_cache_config,
        shared_layers={},
        device=torch.device("cpu"),
    )
    raw_cache = raw_caches["linear_attn"]
    assert isinstance(raw_cache, torch.Tensor)
    assert raw_cache.numel() == 3 * spec.page_size_bytes

    caches = _reshape_kv_cache_v2(
        attn_groups=[_group(spec)],
        kv_cache_raw_tensors=raw_caches,
        cache_dtype="auto",
        kernel_block_sizes=[spec.block_size],
        shared_kv_cache_layers={},
        kv_cache_config=kv_cache_config,
    )
    state_tensors = caches["linear_attn"]
    assert isinstance(state_tensors, list)
    assert len(state_tensors) == len(spec.shapes)

    conv_state, ssm_state = state_tensors
    assert conv_state.shape == (3, 2, 3)
    assert ssm_state.shape == (3, 2, 2)
    assert conv_state.dtype == torch.float16
    assert ssm_state.dtype == torch.float32
    assert not conv_state.is_contiguous()
    assert not ssm_state.is_contiguous()
    assert conv_state.stride(0) * conv_state.element_size() == spec.page_size_bytes
    assert ssm_state.stride(0) * ssm_state.element_size() == spec.page_size_bytes
    assert conv_state.data_ptr() == raw_cache.data_ptr()
    assert ssm_state.data_ptr() - raw_cache.data_ptr() == (conv_state[0].numel() * conv_state.element_size())


@patch(
    "vllm_ascend.worker.v2.attn_utils.get_current_vllm_config",
    return_value=SimpleNamespace(
        kv_transfer_config=None, additional_config={}, model_config=SimpleNamespace(hf_config=SimpleNamespace())
    ),
)
def test_hybrid_cache_exposes_attention_views_and_mamba_states(_mock_config):
    attention_spec = FullAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float16,
        page_size_padded=20,
    )
    mamba_spec = MambaSpec(
        block_size=4,
        shapes=((2,), (4,)),
        dtypes=(torch.float16, torch.float16),
        page_size_padded=20,
    )
    assert attention_spec.real_page_size_bytes == 16
    assert attention_spec.page_size_bytes == 20
    assert mamba_spec.page_size_bytes == 20
    kv_cache_tensors = [
        _make_kv_cache_tensor(
            80,
            ["full_attn", "mtp_attn"],
            20,
            layer_stride=40,
        ),
        # Every descriptor aliases the same backing. The Mamba group starts
        # at byte zero and overlays the first attention-layer region.
        _make_kv_cache_tensor(
            80,
            ["linear_attn"],
            20,
            layer_stride=40,
        ),
    ]

    kv_cache_config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["full_attn", "mtp_attn"],
                kv_cache_spec=attention_spec,
            ),
            KVCacheGroupSpec(
                layer_names=["linear_attn"],
                kv_cache_spec=mamba_spec,
            ),
        ],
    )
    raw_caches = _allocate_kv_cache(
        kv_cache_config,
        shared_layers={},
        device=torch.device("cpu"),
    )
    raw_cache = raw_caches["linear_attn"]
    assert isinstance(raw_cache, torch.Tensor)
    full_attn_raw = raw_caches["full_attn"]
    mtp_attn_raw = raw_caches["mtp_attn"]
    assert isinstance(full_attn_raw, torch.Tensor)
    assert isinstance(mtp_attn_raw, torch.Tensor)
    assert full_attn_raw.data_ptr() == raw_cache.data_ptr()
    backing_ptr = raw_cache.untyped_storage().data_ptr()
    assert full_attn_raw.untyped_storage().data_ptr() == backing_ptr
    assert mtp_attn_raw.untyped_storage().data_ptr() == backing_ptr
    assert mtp_attn_raw.data_ptr() - backing_ptr == 40

    backend = MagicMock()
    backend.get_kv_cache_shape.return_value = (2, 2, 4, 1, 1)
    attention_group = SimpleNamespace(
        kernel_block_size=None,
        kv_cache_group_id=0,
        kv_cache_spec=attention_spec,
        layer_names=["full_attn", "mtp_attn"],
        backend=backend,
    )
    mamba_group = SimpleNamespace(
        kernel_block_size=None,
        kv_cache_group_id=1,
        kv_cache_spec=mamba_spec,
        layer_names=["linear_attn"],
    )
    caches = _reshape_kv_cache_v2(
        attn_groups=[attention_group, mamba_group],
        kv_cache_raw_tensors=raw_caches,
        cache_dtype="auto",
        kernel_block_sizes=[4, 4],
        shared_kv_cache_layers={},
        kv_cache_config=kv_cache_config,
    )

    key_cache, value_cache = caches["full_attn"]
    mtp_key_cache, mtp_value_cache = caches["mtp_attn"]
    mamba_states = caches["linear_attn"]
    assert isinstance(mamba_states, list)
    conv_state, ssm_state = mamba_states
    assert conv_state.shape == (2, 2)
    assert ssm_state.shape == (2, 4)
    assert not conv_state.is_contiguous()
    assert not ssm_state.is_contiguous()
    assert conv_state.stride(0) * conv_state.element_size() == mamba_spec.page_size_bytes
    assert ssm_state.stride(0) * ssm_state.element_size() == mamba_spec.page_size_bytes
    assert conv_state.data_ptr() == raw_cache.data_ptr()
    assert ssm_state.data_ptr() - raw_cache.data_ptr() == (conv_state[0].numel() * conv_state.element_size())
    assert key_cache.data_ptr() == raw_cache.data_ptr()
    assert value_cache.data_ptr() - raw_cache.data_ptr() == 8
    assert key_cache.stride(0) * key_cache.element_size() == attention_spec.page_size_bytes
    assert value_cache.stride(0) * value_cache.element_size() == attention_spec.page_size_bytes
    assert not key_cache.is_contiguous()
    assert not value_cache.is_contiguous()
    assert mtp_key_cache.shape == key_cache.shape
    assert mtp_value_cache.shape == value_cache.shape
    assert mtp_key_cache.data_ptr() - key_cache.data_ptr() == 40
    assert mtp_value_cache.data_ptr() - value_cache.data_ptr() == 40


@patch(
    "vllm_ascend.worker.v2.attn_utils._get_attention_kv_cache_dims",
    return_value=(4, 4),
)
@patch(
    "vllm_ascend.worker.v2.attn_utils.get_layers_from_vllm_config",
    return_value={},
)
@patch(
    "vllm_ascend.worker.v2.attn_utils.get_current_vllm_config",
    return_value=SimpleNamespace(kv_transfer_config=None, additional_config={}),
)
def test_attention_cache_reshape_uses_virtual_kernel_block_count(
    _mock_config,
    _mock_layers,
    _mock_cache_dims,
):
    spec = AscendMLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
    )
    assert spec.page_size_bytes == 1024

    num_blocks = 3
    raw_cache = torch.zeros(num_blocks * spec.page_size_bytes, dtype=torch.int8)
    backend = MagicMock()
    backend.get_kv_cache_shape.side_effect = (
        lambda num_kernel_blocks, block_size, _num_heads, _head_size, _cache_dtype: (
            num_kernel_blocks,
            block_size,
            1,
            8,
        )
    )
    group = SimpleNamespace(
        kernel_block_size=None,
        kv_cache_group_id=0,
        kv_cache_spec=spec,
        layer_names=["mla_attn"],
        backend=backend,
    )

    caches = _reshape_kv_cache_v2(
        attn_groups=[group],
        kv_cache_raw_tensors={"mla_attn": raw_cache},
        cache_dtype="auto",
        kernel_block_sizes=[4],
        shared_kv_cache_layers={},
        kv_cache_config=KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[
                _make_kv_cache_tensor(
                    raw_cache.numel(),
                    ["mla_attn"],
                    spec.page_size_bytes,
                ),
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names=["mla_attn"],
                    kv_cache_spec=spec,
                )
            ],
        ),
    )

    key_cache, value_cache = caches["mla_attn"]
    num_kernel_blocks = num_blocks * spec.block_size // 4
    assert key_cache.shape == (num_kernel_blocks, 4, 1, 4)
    assert value_cache.shape == key_cache.shape
    # A bare MLA raw cache represents a hybrid shared pool. Each manager
    # page holds interleaved kernel slots of [K | V | padding].
    assert key_cache.stride() == (32, 4, 4, 1)
    assert value_cache.stride() == (32, 4, 4, 1)
    assert value_cache.storage_offset() - key_cache.storage_offset() == 16
    assert backend.get_kv_cache_shape.call_args.args[0] == num_kernel_blocks


@patch("vllm_ascend.worker.v2.attn_utils.get_layers_from_vllm_config")
def test_get_kv_cache_spec_keeps_mamba_layers(mock_get_layers):
    spec = _mamba_spec()
    mamba_layer = MagicMock()
    mamba_layer.kv_sharing_target_layer_name = None
    mamba_layer.get_kv_cache_spec.return_value = spec
    if not vllm_version_is("0.34.0"):
        mamba_layer.is_draft_layer = False
        mamba_layer.get_kv_cache_config.return_value = make_layer_cache_configs({"linear_attn": spec})["linear_attn"]
    mock_get_layers.return_value = {"linear_attn": mamba_layer}

    assert get_kv_cache_spec(_mock_vllm_config()) == {"linear_attn": spec}


@patch("vllm_ascend.worker.v2.attn_utils.get_layers_from_vllm_config")
def test_mamba_spec_follows_aligned_attention_spec(
    mock_get_layers,
):
    attention_spec = FullAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float16,
    )
    mamba_spec = MambaSpec(
        block_size=4,
        shapes=((2,), (4,)),
        dtypes=(torch.float16, torch.float16),
        page_size_padded=20,
    )

    class FakeAttention:
        kv_sharing_target_layer_name = None
        is_draft_layer = False

        def get_kv_cache_spec(self, _vllm_config):
            return attention_spec

        def get_kv_cache_config(self, _vllm_config):
            return make_layer_cache_configs({"full_attn": attention_spec})["full_attn"]

        def get_attn_backend(self):
            return _FakeAttentionBackend

    mamba_layer = MagicMock()
    mamba_layer.kv_sharing_target_layer_name = None
    mamba_layer.get_kv_cache_spec.return_value = mamba_spec
    if not vllm_version_is("0.34.0"):
        mamba_layer.is_draft_layer = False
        mamba_layer.get_kv_cache_config.return_value = make_layer_cache_configs({"linear_attn": mamba_spec})[
            "linear_attn"
        ]
    mock_get_layers.return_value = {
        "linear_attn": mamba_layer,
        "full_attn": FakeAttention(),
    }

    specs = get_kv_cache_spec(_mock_vllm_config())

    assert list(specs) == ["full_attn", "linear_attn"]
    assert specs["full_attn"].page_size_bytes == 20
    assert specs["full_attn"].page_size_padded == 20


@pytest.mark.parametrize("include_mamba", [False, True])
@patch("vllm_ascend.worker.v2.attn_utils.get_layers_from_vllm_config")
def test_get_kv_cache_spec_pads_nondivisible_hybrid_attention_pages(
    mock_get_layers,
    include_mamba,
):
    small_attention_spec = FullAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=3,
        dtype=torch.float16,
    )
    large_attention_spec = FullAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=5,
        dtype=torch.float16,
    )
    mamba_spec = MambaSpec(
        block_size=4,
        shapes=((2,), (4,)),
        dtypes=(torch.float16, torch.float16),
        page_size_padded=20,
    )
    assert small_attention_spec.page_size_bytes == 48
    assert large_attention_spec.page_size_bytes == 80
    assert mamba_spec.page_size_bytes == 20

    class FakeAttention:
        kv_sharing_target_layer_name = None
        is_draft_layer = False

        def __init__(self, spec):
            self.spec = spec

        def get_kv_cache_spec(self, _vllm_config):
            return self.spec

        def get_kv_cache_config(self, _vllm_config):
            return make_layer_cache_configs({"attn": self.spec})["attn"]

        def get_attn_backend(self):
            return _FakeAttentionBackend

    mamba_layer = MagicMock()
    mamba_layer.kv_sharing_target_layer_name = None
    mamba_layer.get_kv_cache_spec.return_value = mamba_spec
    if not vllm_version_is("0.34.0"):
        mamba_layer.is_draft_layer = False
        mamba_layer.get_kv_cache_config.return_value = make_layer_cache_configs({"linear_attn": mamba_spec})[
            "linear_attn"
        ]
    mock_get_layers.return_value = {
        "small_attn": FakeAttention(small_attention_spec),
        "linear_attn": mamba_layer,
        "large_attn": FakeAttention(large_attention_spec),
    }

    if not include_mamba:
        del mock_get_layers.return_value["linear_attn"]

    specs = get_kv_cache_spec(_mock_vllm_config())

    if include_mamba:
        assert specs["small_attn"] == replace(small_attention_spec, page_size_padded=80)
        assert specs["large_attn"] == large_attention_spec
        assert specs["linear_attn"] == replace(mamba_spec, page_size_padded=80)
    else:
        assert specs == {"small_attn": small_attention_spec, "large_attn": large_attention_spec}


@pytest.mark.parametrize("full_block_size", [128, 512])
@pytest.mark.parametrize("draft_num_kv_heads", [1, 2])
@pytest.mark.parametrize("padded_sliding", [False, True])
def test_hybrid_dflash_writes_preserve_other_request_blocks(
    monkeypatch, full_block_size, draft_num_kv_heads, padded_sliding
):
    """Draft writes must not alias another block ID in target attention or GDN."""
    full = FullAttentionSpec(block_size=full_block_size, num_kv_heads=1, head_size=2, dtype=torch.bfloat16)
    padded_page_size = full.real_page_size_bytes + 64
    sliding = SlidingWindowSpec(
        block_size=128,
        num_kv_heads=draft_num_kv_heads,
        head_size=1,
        dtype=torch.bfloat16,
        sliding_window=4096,
        extra_retained_tokens=15,
        page_size_padded=padded_page_size if padded_sliding else None,
    )
    mamba = MambaSpec(
        block_size=full_block_size,
        shapes=((32,), (full.real_page_size_bytes // 8,)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=padded_page_size,
    )
    draft_full = FullAttentionSpec(
        block_size=full_block_size, num_kv_heads=draft_num_kv_heads, head_size=1, dtype=torch.bfloat16, non_causal=True
    )
    original_specs = {"target.full": full, "draft.sliding": sliding, "draft.full": draft_full, "target.gdn": mamba}
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        attention_config=AttentionConfig(indexer_kv_dtype="int8"),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_config=SimpleNamespace()),
        kv_transfer_config=None,
        additional_config={},
    )
    layers = {
        name: SimpleNamespace(
            is_draft_layer=name.startswith("draft."),
            get_kv_cache_spec=lambda _config, spec=spec: spec,
            get_kv_cache_config=lambda _config, spec=spec: make_layer_cache_configs({"layer": spec})["layer"],
            get_attn_backend=lambda: _FakeAttentionBackend,
        )
        for name, spec in original_specs.items()
    }
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_args: layers)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda _config: False)
    monkeypatch.setattr(attn_utils, "enable_fa_quant", lambda _config: False)
    specs = get_kv_cache_spec(config)
    num_blocks = 8
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            _make_kv_cache_tensor(
                num_blocks * spec.page_size_bytes,
                [name],
                spec.page_size_bytes,
                layer_stride=num_blocks * spec.page_size_bytes,
            )
            for name, spec in specs.items()
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec) for name, spec in specs.items()],
    )
    backend = SimpleNamespace(get_kv_cache_shape=lambda n, b, h, d, _dtype: (2, n, b, h, d))
    groups = [
        SimpleNamespace(
            kernel_block_size=None, kv_cache_group_id=i, kv_cache_spec=spec, layer_names=[name], backend=backend
        )
        for i, (name, spec) in enumerate(specs.items())
    ]
    raw_caches = _allocate_kv_cache(kv_cache_config, {}, torch.device("cpu"))
    caches = _reshape_kv_cache_v2(groups, raw_caches, "auto", [128] * len(groups), {}, kv_cache_config)

    def group_by_logical_block(cache):
        assert cache.shape[0] % num_blocks == 0
        splits = cache.shape[0] // num_blocks
        return cache.unflatten(0, (num_blocks, splits))

    # Group virtual kernel blocks back into scheduler blocks. The groups alias
    # one backing by design, but only the SAME scheduler block ID may overlap.
    target_caches = [
        group_by_logical_block(tensor) for name in ("target.full", "target.gdn") for tensor in caches[name]
    ]
    for name in ("draft.sliding", "draft.full"):
        for cache in caches[name]:
            assert cache.shape[1] == 128
            draft_cache = group_by_logical_block(cache)
            for block_id in range(num_blocks):
                raw_caches["target.full"].zero_()
                before = [tensor.clone() for tensor in target_caches]
                draft_cache[block_id].fill_(99)
                other_blocks = torch.arange(num_blocks) != block_id
                for target_cache, expected in zip(target_caches, before):
                    torch.testing.assert_close(target_cache[other_blocks], expected[other_blocks])
    assert specs["draft.sliding"].sliding_window == sliding.sliding_window
    assert specs["draft.sliding"].extra_retained_tokens == sliding.extra_retained_tokens
    assert specs["draft.sliding"].block_size == full_block_size * 2 // draft_num_kv_heads
    assert specs["draft.full"].block_size == specs["draft.sliding"].block_size
    assert specs["draft.full"].non_causal is True
    assert specs["target.gdn"] == mamba
    assert sliding.block_size == 128


@pytest.mark.parametrize("draft_block_size", [128, 96])
def test_hybrid_attention_alignment_rejects_different_k_v_proportions(draft_block_size):
    full = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=2, dtype=torch.float16)
    sliding = SlidingWindowSpec(
        block_size=draft_block_size,
        num_kv_heads=1,
        head_size=1,
        head_size_v=3,
        dtype=torch.float16,
        sliding_window=4096,
    )
    with pytest.raises(ValueError, match="matching K/V size ratios"):
        _align_hybrid_attention_page_sizes({"full": full, "sliding": sliding})


def test_hybrid_attention_alignment_preserves_mla_specs():
    mla = AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=8, dtype=torch.float16)
    specs = {"mla": mla, "padded_mla": replace(mla, page_size_padded=4096)}
    original = specs.copy()
    _align_hybrid_attention_page_sizes(specs)
    assert specs == original


@patch("vllm_ascend.worker.v2.model_states.mamba_hybrid.AscendMambaHybridModelState")
def test_hybrid_model_selects_mamba_model_state(mock_mamba_state):
    vllm_config = MagicMock()
    vllm_config.model_config.is_hybrid = True
    model = torch.nn.Module()
    encoder_cache = MagicMock()
    device = torch.device("cpu")

    state = init_asecnd_model_state(
        vllm_config,
        model,
        encoder_cache,
        device,
    )

    assert state is mock_mamba_state.return_value
    mock_mamba_state.assert_called_once_with(
        vllm_config,
        model,
        encoder_cache,
        device,
    )


@patch(
    "vllm_ascend.worker.v2.model_states._has_encoder_only_layers",
    return_value=True,
)
@patch("vllm_ascend.worker.v2.model_states.hybrid_encoder.AscendHybridEncoderModelState")
def test_hybrid_encoder_model_selects_combined_model_state(mock_state, _mock_has_encoder_only):
    """A hybrid model with ENCODER_ONLY layers needs mamba + encoder metadata."""
    vllm_config = MagicMock()
    vllm_config.model_config.is_hybrid = True
    model = torch.nn.Module()
    encoder_cache = MagicMock()
    device = torch.device("cpu")

    with patch(
        "vllm_ascend.worker.v2.model_states.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A2),
    ):
        state = init_asecnd_model_state(vllm_config, model, encoder_cache, device)

    assert state is mock_state.return_value
    mock_state.assert_called_once_with(
        vllm_config,
        model,
        encoder_cache,
        device,
    )


def test_hybrid_encoder_state_merges_encoder_attn_metadata():
    """Encoder-only layers must find their own metadata next to the mamba one."""
    from vllm_ascend.worker.v2.model_states.hybrid_encoder import (
        AscendHybridEncoderModelState,
    )
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import (
        AscendMambaHybridModelState,
    )

    state = object.__new__(AscendHybridEncoderModelState)
    input_batch = SimpleNamespace()

    with (
        patch.object(
            AscendMambaHybridModelState,
            "prepare_attn",
            return_value={"language_model.model.layers.2.linear_attn": "gdn"},
        ),
        patch.object(
            AscendHybridEncoderModelState,
            "_build_encoder_attn_metadata",
            return_value={"language_model.model.layers.3.self_attn.attn": "encoder"},
        ),
    ):
        attn_metadata = AscendHybridEncoderModelState.prepare_attn(
            state,
            input_batch,
            CUDAGraphMode.PIECEWISE,
            (),
            None,
            [],
            MagicMock(),
        )

    assert attn_metadata == {
        "language_model.model.layers.2.linear_attn": "gdn",
        "language_model.model.layers.3.self_attn.attn": "encoder",
    }


@patch(
    "vllm_ascend.worker.v2.model_states._has_encoder_only_layers",
    return_value=True,
)
def test_prompt_embeds_rejected_for_encoder_only_state(_mock_has_encoder_only):
    """``init_asecnd_model_state`` replaces upstream ``init_model_state``, so it
    has to repeat the ``--enable-prompt-embeds`` guard."""
    vllm_config = MagicMock()
    vllm_config.model_config.is_hybrid = False
    vllm_config.model_config.enable_prompt_embeds = True

    with (
        patch(
            "vllm_ascend.worker.v2.model_states.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A2),
        ),
        pytest.raises(ValueError, match="--enable-prompt-embeds not supported with AscendEncoderOnlyModelState"),
    ):
        init_asecnd_model_state(vllm_config, torch.nn.Module(), None, torch.device("cpu"))


def test_init_model_state_uses_override_then_default():
    vllm_config = MagicMock()
    vllm_config.model_config.is_hybrid = False
    encoder_cache = MagicMock()
    device = torch.device("cpu")
    custom_cls = MagicMock()
    model = MagicMock()
    model.get_model_state_cls.return_value = custom_cls

    assert init_asecnd_model_state(vllm_config, model, encoder_cache, device) is custom_cls.return_value

    with (
        patch(
            "vllm_ascend.worker.v2.model_states.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A2),
        ),
        patch("vllm_ascend.worker.v2.model_states.default.AscendModelState") as default_cls,
    ):
        state = init_asecnd_model_state(
            vllm_config,
            MagicMock(spec=["forward", "modules"]),
            encoder_cache,
            device,
        )
    assert state is default_cls.return_value


@patch("vllm_ascend.worker.v2.model_states.mamba_hybrid.build_attn_metadata")
def test_prepare_attn_uses_promised_varlen_capture_bound(mock_build_attn_metadata):
    """A 16x1 dummy capture must allow a real 9-token verification query."""
    state = _MetadataState(
        vllm_config=SimpleNamespace(
            num_speculative_tokens=8, num_spec_tokens_for_verification=8, parallel_config=SimpleNamespace()
        ),
        max_model_len=32768,
        _align_mode=False,
        prefix_caching=False,
    )
    input_batch = SimpleNamespace(
        num_reqs=16,
        num_reqs_after_padding=16,
        mamba_prefill_checkpoints=None,
        num_tokens=16,
        num_tokens_after_padding=16,
        is_prefilling_np=np.zeros(16, dtype=bool),
        prefill_runs_as_decode_np=None,
        num_scheduled_tokens=np.ones(16, dtype=np.int32),
        max_query_len=9,
        query_start_loc=torch.arange(17, dtype=torch.int32),
        query_start_loc_np=np.arange(17, dtype=np.int32),
        seq_lens=torch.ones(16, dtype=torch.int32),
        dcp_local_seq_lens=None,
        seq_lens_np=np.ones(16, dtype=np.int32),
        positions=None,
        attn_state=None,
    )

    AscendMambaHybridModelState._build_attn_metadata_for_batch(
        state,
        input_batch=input_batch,
        cudagraph_mode=CUDAGraphMode.FULL,
        block_tables=(),
        slot_mappings=torch.empty(0, dtype=torch.int64),
        attn_groups=[],
        kv_cache_config=MagicMock(),
        for_capture=True,
        use_pcp_padding=False,
    )

    assert mock_build_attn_metadata.call_args.kwargs["max_query_len"] == 9


@pytest.mark.parametrize("drafts", [None, [0, 3, 0, 2]])
@pytest.mark.parametrize("for_capture", [False, True])
def test_prepare_attn_zero_drafts_and_align_groups(monkeypatch, drafts, for_capture):
    build = MagicMock(return_value={})
    monkeypatch.setattr(mamba_hybrid_module, "build_attn_metadata", build)
    indices = torch.arange(24 * 6 * 4, dtype=torch.int32).view(24, 6, 4)
    gather = MagicMock(return_value=indices)
    builders = [SimpleNamespace(mamba_aligned_state_indices=None) for _ in range(24)]
    groups = [[SimpleNamespace(get_metadata_builder=lambda _, b=b: b)] for b in builders]
    state = _MetadataState(
        vllm_config=SimpleNamespace(num_speculative_tokens=3, num_spec_tokens_for_verification=3, parallel_config=None),
        num_accepted_tokens_gpu=torch.tensor([1, 4, 2, 3], dtype=torch.int32),
        max_model_len=1024,
        recoverssm=None,
        _align_mode=True,
        prefix_caching=True,
        _get_mamba_group_info=MagicMock(return_value=(list(range(24)), None)),
        _ensure_align_ctx=MagicMock(return_value=SimpleNamespace(compute_aligned_state_indices=gather)),
    )
    batch = SimpleNamespace(
        num_reqs=4,
        num_reqs_after_padding=6,
        mamba_prefill_checkpoints=None,
        num_tokens=9,
        num_tokens_after_padding=12,
        is_prefilling_np=np.array([False, True, True, False]),
        prefill_runs_as_decode_np=np.array([False, False, True, False]),
        idx_mapping=torch.tensor([3, 1, 2, 0]),
        num_draft_tokens_per_req=None if drafts is None else np.array(drafts, dtype=np.int32),
        num_scheduled_tokens=np.array([1, 7, 1, 0], dtype=np.int32),
        query_start_loc=torch.tensor([0, 1, 8, 9, 9, 9, 9], dtype=torch.int32),
        query_start_loc_np=np.array([0, 1, 8, 9, 9, 9, 9], dtype=np.int32),
        seq_lens=torch.tensor([32, 7, 16, 0, 0, 0], dtype=torch.int32),
        dcp_local_seq_lens=None,
        seq_lens_np=np.array([32, 7, 16, 0, 0, 0], dtype=np.int32),
        positions=None,
        attn_state=None,
    )
    tables = tuple(torch.zeros(6, 32, dtype=torch.int32) for _ in builders)
    AscendMambaHybridModelState.prepare_attn(
        state, batch, CUDAGraphMode.FULL, tables, torch.empty(0), groups, MagicMock(), for_capture=for_capture
    )
    gather.assert_called_once_with(batch.seq_lens, 6)
    for group_idx, builder in enumerate(builders):
        torch.testing.assert_close(builder.mamba_aligned_state_indices, indices[group_idx])
    model_metadata = build.call_args.kwargs["model_specific_attn_metadata"]
    assert model_metadata.is_prefilling.tolist() == [False, True, False, False, False, False]
    if for_capture:
        assert model_metadata.num_decode_draft_tokens_cpu is None
        assert model_metadata.num_accepted_tokens is None
    else:
        assert model_metadata.num_decode_draft_tokens_cpu.tolist() == [0, -1, 0, -1, -1, -1]
        assert model_metadata.num_accepted_tokens.tolist() == [3, 4, 2, 1, 1, 1]


@pytest.fixture(params=["none", "align"])
def kda_cache_mode(request, monkeypatch):
    # Exercise the portable APC path on CPU. The fused builder needs an NPU.
    if request.param == "align":
        monkeypatch.setattr(
            AscendGDNHostMetadataBuilder,
            "_build_fused_metadata",
            AscendGDNAttentionMetadataBuilder._build_fused_metadata,
        )
    return request.param


@pytest.mark.parametrize("hisparse", [False, True], ids=["paired-sfa", "hisparse"])
def test_kimi_kda_graph_reuses_request_metadata_and_refreshes_group_states(kda_cache_mode, hisparse):
    """Check request sharing and per-group state updates in both Kimi KDA layouts."""
    rows = 8
    config = _make_vllm_config(
        max_num_seqs=rows,
        max_num_batched_tokens=rows,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        mamba_cache_mode=kda_cache_mode,
    )
    if hisparse:
        cache_groups = [KVCacheGroupSpec([f"kda.{i}"], _mamba_spec()) for i in range(69)]
    else:
        config.attention_config = AttentionConfig(hisparse_config=None)
        config.scheduler_config.disable_hybrid_kv_cache_manager = False
        specs = make_paired_sfa_specs()
        for name, layer_spec in specs.items():
            if isinstance(layer_spec, MambaSpec):
                specs[name] = replace(layer_spec, mamba_cache_mode=kda_cache_mode)
        # Only the KDA groups consume GDN metadata. The first group owns MLA and Indexer.
        _, *cache_groups = paired_sfa_cache_groups(config, specs)
        assert [len(group.layer_names) for group in cache_groups] == [23, 23, 23]

    num_groups = len(cache_groups)
    spec = cache_groups[0].kv_cache_spec
    max_len = 4 * spec.block_size
    apc = kda_cache_mode == "align"
    state = _MetadataState(vllm_config=config, max_model_len=max_len, prefix_caching=apc, _align_mode=apc)
    if apc:
        # Stand in for the runner's single all-group gather on the NPU.
        def gather(seq_lens, num_reqs):
            columns = ((seq_lens[:num_reqs] - 1) // spec.block_size).clamp(min=0)
            return tables[:, torch.arange(num_reqs), columns].unsqueeze(-1).contiguous()

        ctx = SimpleNamespace(compute_aligned_state_indices=MagicMock(side_effect=gather))
        state._get_mamba_group_info = lambda _: (list(range(num_groups)), spec)
        state._ensure_align_ctx = lambda *_: ctx
    config.compilation_config.static_forward_context = {
        name: SimpleNamespace(use_contiguous_conv_indices=True) for group in cache_groups for name in group.layer_names
    }
    builders = [
        KimiKDAHostMetadataBuilder(group.kv_cache_spec, group.layer_names, config, torch.device("cpu"))
        for group in cache_groups
    ]
    groups = [
        [
            attn_utils.AttentionGroup(
                KimiKDAHostMetadataBackend, group.layer_names, group.kv_cache_spec, i, metadata_builders=[builder]
            )
        ]
        for i, (group, builder) in enumerate(zip(cache_groups, builders))
    ]
    reference = KimiKDAHostMetadataBuilder(spec, cache_groups[0].layer_names, config, torch.device("cpu"))
    kv_config = SimpleNamespace(kv_cache_groups=cache_groups)
    slots = torch.zeros(num_groups, rows, dtype=torch.int64)
    common = create_common_attn_metadata(BatchSpec([max_len] * rows, [1] * rows), spec.block_size, torch.device("cpu"))
    batch = SimpleNamespace(
        num_reqs_after_padding=rows,
        num_tokens_after_padding=rows,
        mamba_prefill_checkpoints=None,
        max_query_len=1,
        is_prefilling_np=common.is_prefilling.numpy(),
        prefill_runs_as_decode_np=None,
        query_start_loc=common.query_start_loc,
        query_start_loc_np=common.query_start_loc_cpu.numpy(),
        seq_lens=common.seq_lens,
        seq_lens_np=common.seq_lens.numpy(),
        dcp_local_seq_lens=None,
        positions=None,
        attn_state=None,
    )

    def prepare(mode, tables, capture=False):
        return AscendMambaHybridModelState._build_attn_metadata_for_batch(
            state, batch, mode, tables, slots, groups, kv_config, capture, use_pcp_padding=False
        )

    pages = 4 if apc else 1
    physical = torch.arange(1, num_groups * rows * pages + 1, dtype=torch.int32).view(num_groups, rows, pages)
    b = spec.block_size
    lengths = torch.tensor([b - 1, b, b + 1, 2 * b - 1, 2 * b, 2 * b + 1, 3 * b - 1, 3 * b], dtype=torch.int32)
    for step, order in enumerate([range(rows), [7, 0, 3], [], range(rows)]):
        count = len(order)
        batch.num_reqs = batch.num_tokens = count
        tables = torch.full_like(physical, -99)
        tables[:, :count] = physical[:, list(order)] + step * 1000
        batch.seq_lens.zero_()
        batch.seq_lens[:count] = lengths[list(order)] + step
        capture = step == 0
        mode = CUDAGraphMode.NONE if capture else CUDAGraphMode.FULL
        updater = builders[0].graph_state_updater
        with (
            patch.object(gdn_attn_builder, "_split_gdn_batch", wraps=gdn_attn_builder._split_gdn_batch) as split,
            patch.object(updater, "apply", wraps=updater.apply) as apply,
        ):
            result = prepare(mode, tables.unbind(), capture)
        assert split.call_count == 1
        apply.assert_called_once()
        writes = apply.call_args.args[0]
        assert len(writes) == num_groups - 1 and not any(callable(item) for item in writes)
        if capture:
            captured = result
        if apc:
            assert ctx.compute_aligned_state_indices.call_count == step + 1
        expected = torch.full((num_groups, rows), NULL_BLOCK_ID, dtype=torch.int32)
        columns = (batch.seq_lens[:count] - 1) // spec.block_size if apc else 0
        expected[:, :count] = tables[:, torch.arange(count), columns]
        shared_query = captured[cache_groups[0].layer_names[0]].non_spec_query_start_loc
        assert shared_query.tolist() == [min(i, count) for i in range(rows + 1)]
        for i, group in enumerate(cache_groups):
            name = group.layer_names[0]
            current = result[name]
            assert all(result[layer] is current for layer in group.layer_names)
            inputs = common.replace(block_table_tensor=tables[i], slot_mapping=slots[i], num_actual_tokens=count)
            independent = (
                reference.build_for_cudagraph_capture(inputs)
                if capture
                else reference.build(0, inputs, num_actual_reqs=count)
            )
            _assert_reused_gdn_metadata_matches(current, independent)
            indices = current.non_spec_state_indices_tensor
            assert torch.equal(indices, expected[i])
            assert indices.data_ptr() == captured[name].non_spec_state_indices_tensor.data_ptr()
            assert current.non_spec_query_start_loc.data_ptr() == shared_query.data_ptr()
            for metadata in (captured[name], current):
                decode = metadata.non_spec_decode_metadata
                if decode is not None:
                    assert decode.causal_conv1d.cache_indices.data_ptr() == indices.data_ptr()
                    assert decode.causal_conv1d.query_start_loc.data_ptr() == shared_query.data_ptr()

    # Both eager decode and first-token prefill share the request split.
    for prefill in (False, True):
        batch.is_prefilling_np[:] = prefill
        batch.seq_lens.fill_(1 if prefill else max_len)
        with patch.object(gdn_attn_builder, "_split_gdn_batch", wraps=gdn_attn_builder._split_gdn_batch) as split:
            result = prepare(CUDAGraphMode.NONE, tables.unbind())
        split.assert_called_once()
        assert all(m.num_prefills == (rows if prefill else 0) for m in result.values())


@pytest.mark.parametrize(
    "seq_lens, query_lens, drafts, graph_mode",
    [
        pytest.param([17, 34], [1, 1], None, CUDAGraphMode.NONE, id="eager"),
        pytest.param([1, 12], [1, 12], None, CUDAGraphMode.NONE, id="prefill"),
        pytest.param([17, 12], [1, 4], None, CUDAGraphMode.NONE, id="decode-prefill"),
        pytest.param([17, 34], [3, 3], [2, 2], CUDAGraphMode.FULL_DECODE_ONLY, id="spec-graph"),
        pytest.param([17, 34], [1, 5], [0, -1], CUDAGraphMode.NONE, id="zero-draft-prefill"),
        pytest.param([17, 34], [5, 3], [-1, 2], CUDAGraphMode.NONE, id="prefill-spec"),
    ],
)
def test_kimi_kda_rebind_matches_independent_build(kda_cache_mode, seq_lens, query_lens, drafts, graph_mode):
    num_spec = 2 if drafts is not None else 0
    config = _make_vllm_config(
        num_speculative_tokens=num_spec, cudagraph_mode=graph_mode, mamba_cache_mode=kda_cache_mode
    )
    config.compilation_config.static_forward_context = {"kda": SimpleNamespace(use_contiguous_conv_indices=True)}
    spec = LegacyMambaSpec(
        block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32, torch.float32), num_speculative_blocks=num_spec
    )
    device = torch.device("cpu")
    owner, follower, reference = (KimiKDAHostMetadataBuilder(spec, ["kda"], config, device) for _ in range(3))
    common = create_common_attn_metadata(BatchSpec(seq_lens, query_lens), spec.block_size, device)
    common.is_prefilling |= torch.tensor(seq_lens) == torch.tensor(query_lens)
    pages = (max(seq_lens) - 1) // spec.block_size + 1 if kda_cache_mode == "align" else 1
    table = torch.arange(len(seq_lens) * (pages + num_spec), dtype=torch.int32).view(len(seq_lens), -1) + 1
    accepted = torch.tensor([2, 1], dtype=torch.int32) if drafts is not None else None
    draft_counts = torch.tensor(drafts, dtype=torch.int32) if drafts is not None else None

    def build(builder, blocks):
        inputs = common.replace(block_table_tensor=blocks)
        return builder.build(0, inputs, accepted, draft_counts, num_actual_reqs=len(seq_lens))

    leader = build(owner, table)
    updates = []
    actual = follower.update_block_table(leader, table + 100, graph_state_updates=updates)
    owner.graph_state_updater.apply(updates)
    expected = build(reference, table + 100)
    _assert_reused_gdn_metadata_matches(actual, expected)
    if leader.num_prefills:
        assert actual.non_spec_prefill_metadata.chunk is leader.non_spec_prefill_metadata.chunk
    if leader.num_spec_decodes:
        assert actual.spec_query_start_loc is leader.spec_query_start_loc
        assert torch.equal(
            actual.spec_decode_metadata.spec_causal_conv1d.cache_indices, actual.spec_state_indices_tensor[:, 0]
        )
    else:
        assert actual.non_spec_query_start_loc is leader.non_spec_query_start_loc


def test_gdn_group_reuse_respects_builder_spec_and_step_hooks():
    spec = _mamba_spec()

    def group(name, cls, cache_spec):
        builder = object.__new__(cls)
        builder.supports_update_block_table = True
        builder.graph_state_updater = object()
        return SimpleNamespace(layer_names=[name], kv_cache_spec=cache_spec, get_metadata_builder=lambda _: builder)

    owner = group("owner", AscendGDNAttentionMetadataBuilder, spec)
    follower = group("follower", AscendGDNAttentionMetadataBuilder, spec)
    other_spec = group("other_spec", AscendGDNAttentionMetadataBuilder, replace(spec, block_size=spec.block_size * 2))
    host = group("host", AscendGDNHostMetadataBuilder, spec)
    groups = [[owner], [other_spec, follower], [host]]
    built, followers = mamba_hybrid_module._partition_gdn_groups(groups)
    assert built == [[owner], [other_spec], [host]]
    assert [(gid, g, parent[0]) for gid, g, _, parent in followers] == [(1, follower, "owner")]

    # A group with its own hook must still get a full build.
    follower.get_metadata_builder(0).prepare_step_metadata = lambda *args: None
    assert mamba_hybrid_module._partition_gdn_groups(groups) == (groups, [])


def test_reshape_hybrid_dense_and_step5_summary_characterization(monkeypatch):
    """Pin current allocate + reshape for matching hybrid dense K/V and Step5 summary caches."""
    num_blocks = 4
    full = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=2, head_size_v=2, dtype=torch.float16)
    sliding = SlidingWindowSpec(
        block_size=128, num_kv_heads=1, head_size=1, head_size_v=1, dtype=torch.float16, sliding_window=4096
    )
    mamba = MambaSpec(
        block_size=128,
        shapes=((32,), (full.real_page_size_bytes // 8,)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=full.real_page_size_bytes,
    )
    specs = {
        "target.full": full,
        "draft.sliding": replace(sliding, block_size=256),
        "target.gdn": mamba,
    }
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        attention_config=AttentionConfig(indexer_kv_dtype="int8"),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        model_config=SimpleNamespace(
            dtype=torch.float16, hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace()
        ),
        kv_transfer_config=None,
        additional_config={},
    )
    backend = SimpleNamespace(get_kv_cache_shape=lambda n, b, h, d, _dtype: (2, n, b, h, d))
    layers = {name: SimpleNamespace(get_attn_backend=lambda: _FakeAttentionBackend) for name in specs}
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_args: layers)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda _config: False)
    monkeypatch.setattr(attn_utils, "enable_fa_quant", lambda _config: False)

    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            _make_kv_cache_tensor(
                num_blocks * spec.page_size_bytes,
                [name],
                spec.page_size_bytes,
                layer_stride=num_blocks * spec.page_size_bytes,
            )
            for name, spec in specs.items()
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec) for name, spec in specs.items()],
    )
    groups = [
        SimpleNamespace(
            kernel_block_size=None, kv_cache_group_id=i, kv_cache_spec=spec, layer_names=[name], backend=backend
        )
        for i, (name, spec) in enumerate(specs.items())
    ]
    raw_caches = _allocate_kv_cache(kv_cache_config, {}, torch.device("cpu"))
    caches = _reshape_kv_cache_v2(groups, raw_caches, "auto", [128] * len(groups), {}, kv_cache_config)
    k_full, v_full = caches["target.full"]
    k_sw, v_sw = caches["draft.sliding"]
    assert k_full.shape == (4, 128, 1, 2)
    assert v_full.shape == (4, 128, 1, 2)
    assert k_sw.shape == (8, 128, 1, 1)
    assert v_sw.shape == (8, 128, 1, 1)

    # Step5 summary auxiliary cache takes its own tensor-view path without K/V split validation.
    summary = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=16, dtype=torch.float8_e4m3fn)
    step_config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        attention_config=AttentionConfig(indexer_kv_dtype="int8"),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace(model_type="step5")
        ),
        kv_transfer_config=None,
        additional_config={},
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: step_config)
    step_specs = {"model.layers.0.self_attn": full, "model.layers.0.self_attn.sparse_summary_cache": summary}
    step_cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            _make_kv_cache_tensor(
                num_blocks * full.page_size_bytes,
                ["model.layers.0.self_attn"],
                full.page_size_bytes,
                layer_stride=num_blocks * full.page_size_bytes,
            ),
            _make_kv_cache_tensor(
                num_blocks * summary.page_size_bytes,
                ["model.layers.0.self_attn.sparse_summary_cache"],
                summary.page_size_bytes,
                layer_stride=num_blocks * summary.page_size_bytes,
            ),
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec) for name, spec in step_specs.items()],
    )
    step_groups = [
        SimpleNamespace(
            kernel_block_size=None, kv_cache_group_id=i, kv_cache_spec=spec, layer_names=[name], backend=backend
        )
        for i, (name, spec) in enumerate(step_specs.items())
    ]
    step_raw = _allocate_kv_cache(step_cfg, {}, torch.device("cpu"))
    step_caches = _reshape_kv_cache_v2(step_groups, step_raw, "auto", [128, 128], {}, step_cfg)
    assert isinstance(step_caches["model.layers.0.self_attn.sparse_summary_cache"], torch.Tensor)


@pytest.mark.parametrize("for_capture", [False, True])
@pytest.mark.parametrize("update_kind", ["writes", "finalizers", "empty"])
def test_gdn_followers_are_materialized_before_qsa_step_hook(for_capture, update_kind):
    spec = _mamba_spec()
    updater = MagicMock(wraps=GDNGraphStateUpdater())
    expected = {"gdn.0": 0, "gdn.1": 1, "gdn.2": 2, "qsa": 3}
    follower_states = torch.full((2, 1), -1, dtype=torch.int32)

    def build(_prefix, common, **kwargs):
        return int(common.block_table_tensor[0, 0])

    def update(leader, table, _slots, *, graph_state_updates):
        assert leader == 0
        state_id = int(table[0, 0])
        destination = follower_states[state_id - 1 : state_id]
        if update_kind == "writes":
            graph_state_updates.append((table, destination, 1, 1, -1, None))
        elif update_kind == "finalizers":
            graph_state_updates.append(lambda: destination.copy_(table))
        return state_id

    def prepare_step(metadata, layer_names, rows, prepared_metadata_ids):
        assert metadata == expected
        assert layer_names == ["qsa"]
        assert rows == 1
        assert not prepared_metadata_ids
        if update_kind == "empty":
            updater.apply.assert_not_called()
        else:
            updater.apply.assert_called_once()
            assert follower_states[:, 0].tolist() == [1, 2]

    def make_group(group_id, name, builder):
        builder.build = MagicMock(side_effect=build)
        builder.build_for_cudagraph_capture = MagicMock(side_effect=lambda common: builder.build(0, common))
        return attn_utils.AttentionGroup(
            backend=_FakeAttentionBackend,
            layer_names=[name],
            kv_cache_spec=spec,
            kv_cache_group_id=group_id,
            metadata_builders=[builder],
        )

    gdn_builders = [object.__new__(AscendGDNAttentionMetadataBuilder) for _ in range(3)]
    groups = []
    for group_id, builder in enumerate(gdn_builders):
        builder.supports_update_block_table = True
        builder.graph_state_updater = updater
        builder.update_block_table = MagicMock(side_effect=update)
        groups.append([make_group(group_id, f"gdn.{group_id}", builder)])
    qsa = SimpleNamespace(prepare_step_metadata=MagicMock(side_effect=prepare_step))
    groups.append([make_group(3, "qsa", qsa)])

    state = _MetadataState(
        vllm_config=SimpleNamespace(num_speculative_tokens=0, num_spec_tokens_for_verification=0, parallel_config=None),
        max_model_len=16,
        _align_mode=False,
        prefix_caching=False,
    )
    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=1,
        mamba_prefill_checkpoints=None,
        num_tokens=1,
        num_tokens_after_padding=1,
        is_prefilling_np=np.array([False]),
        prefill_runs_as_decode_np=None,
        max_query_len=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc_np=np.array([0, 1], dtype=np.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        seq_lens_np=np.array([2], dtype=np.int32),
        dcp_local_seq_lens=None,
        positions=torch.tensor([1], dtype=torch.int64),
        attn_state=None,
    )

    metadata = AscendMambaHybridModelState._build_attn_metadata_for_batch(
        state,
        batch,
        CUDAGraphMode.FULL if for_capture else CUDAGraphMode.NONE,
        tuple(torch.full((1, 1), i, dtype=torch.int32) for i in range(4)),
        torch.zeros(4, 1, dtype=torch.int64),
        groups,
        SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec) for _ in groups]),
        for_capture=for_capture,
        use_pcp_padding=False,
    )

    assert metadata == expected
    assert [builder.build.call_count for builder in gdn_builders] == [1, 0, 0]
    assert [builder.update_block_table.call_count for builder in gdn_builders] == [0, 1, 1]
    qsa.prepare_step_metadata.assert_called_once()
