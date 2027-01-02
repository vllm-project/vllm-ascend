# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU routing tests for PROLOG_V3 on strided MLA caches."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch_npu
from torch import nn
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.offloader.base import NoopOffloader
from vllm.model_executor.offloader.prefetch import PrefetchOffloader
from vllm.v1.worker.workspace import WorkspaceManager

import vllm_ascend.attention.mla_v1 as mla_v1
from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPImpl
from vllm_ascend.attention.mla_v1 import AscendMLAImpl
from vllm_ascend.attention.utils import supports_strided_mla_cache
from vllm_ascend.model_executor.offloader.prefetch import AscendPrefetchOffloader
from vllm_ascend.quantization.methods import (
    AscendW8A8DynamicLinearMethod,
    AscendW8A8FP8DynamicLinearMethod,
    AscendW8A8LinearMethod,
)
from vllm_ascend.utils import enable_sfa

NOPE_DIM = 512
ROPE_DIM = 64
FUSED_DIM = NOPE_DIM + ROPE_DIM
BLOCK_SIZE = 128


@pytest.mark.parametrize(
    "actual,decode,prolog_rows",
    [(3, 3, 4), (0, 0, 4), (3, 1, 1), (3, 0, 0), (0, 0, 0), (BLOCK_SIZE + 1, 1, 1)],
)
@pytest.mark.parametrize("reuse_scratch", [False, True])
def test_pcp_decode_and_prompt_rows_share_one_history_publication(
    monkeypatch, actual, decode, prolog_rows, reuse_scratch
):
    impl = _make_impl()
    rows = max(4, actual)
    values = torch.arange(1.0, rows + 1)
    hidden = values[:, None]
    active_pages = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    # At 129 rows even one spare NoPE page is too small for the packed send.
    spare_pages = active_pages if reuse_scratch else active_pages - 1
    dims = (NOPE_DIM, ROPE_DIM)
    scratch = tuple(torch.empty(active_pages + spare_pages, BLOCK_SIZE, 1, dim) for dim in dims)
    workspace = scratch[0], scratch[1], torch.arange(rows)
    history = tuple(torch.empty(2 * active_pages, BLOCK_SIZE, 1, dim) for dim in dims)
    slots = torch.arange(2 * rows)
    slots[1::4] = -1
    metadata = SimpleNamespace(
        num_actual_tokens=actual,
        num_decode_tokens=decode,
        pcp_prolog_decode_rows=prolog_rows,
        slot_mapping=slots,
        pcp_cos=hidden,
        pcp_sin=hidden,
    )

    def write(cache, indices, data):
        for component, offset in zip(cache, (0, NOPE_DIM)):
            assert component.is_contiguous()
            component.flatten(0, 1)[indices] = data.view(-1, 1, 1) + torch.arange(component.shape[-1]) + offset

    def prolog(tokens, cos, sin, cache, indices, **kwargs):
        torch.testing.assert_close(tokens, hidden[:prolog_rows])
        write(cache, indices, tokens + 10)
        return tuple(torch.zeros(len(tokens), impl.num_heads, dim) for dim in (NOPE_DIM, ROPE_DIM))

    def native(kv, cos, sin, cache, indices):
        torch.testing.assert_close(kv, hidden[prolog_rows:])
        write(cache, indices, kv + 20)

    impl._run_prolog_v3 = MagicMock(side_effect=prolog)
    impl.fused_qkv_a_proj = MagicMock(side_effect=lambda tokens: (tokens,))
    impl._split_fused_qkv_lora = lambda qkv: (qkv, qkv, None)
    impl.exec_kv_decode = MagicMock(side_effect=native)
    impl.q_a_layernorm = lambda q: q
    impl.mla_preprocess_prefill = MagicMock(return_value="prefill")
    group = SimpleNamespace(world_size=2, all_gather=MagicMock(side_effect=lambda t, dim: torch.cat((t, t + 30), dim)))
    monkeypatch.setattr(mla_v1, "get_pcp_group", lambda: group)
    monkeypatch.setattr(mla_v1, "wait_for_kv_layer_from_connector", MagicMock())
    monkeypatch.setattr(mla_v1, "notify_kv_cache_written", MagicMock())
    scatter = MagicMock()
    monkeypatch.setattr(mla_v1.DeviceOperator, "reshape_and_cache", scatter)

    decoded, prefilled = impl._pcp_preprocess_prolog(impl.layer_name, hidden, history, metadata, workspace)
    assert impl._run_prolog_v3.call_count == int(prolog_rows > 0)
    assert impl.exec_kv_decode.call_count == int(prolog_rows < rows)
    assert (decoded is not None) == (decode > 0)
    if decoded is not None:
        assert decoded.ql_nope.shape == (decode, impl.num_heads, NOPE_DIM)
    if actual > decode:
        assert prefilled == "prefill"
        assert impl.mla_preprocess_prefill.call_args.kwargs["row_offset"] == decode
    else:
        assert prefilled is None
    group.all_gather.assert_called_once()
    scatter.assert_called_once()
    local_kv = values + torch.tensor([10 if i < prolog_rows else 20 for i in range(rows)])
    expected = local_kv[:, None, None] + torch.arange(FUSED_DIM)
    packed = group.all_gather.call_args.args[0]
    torch.testing.assert_close(packed, expected)
    assert packed.is_contiguous()
    assert (packed.untyped_storage().data_ptr() == scratch[0].untyped_storage().data_ptr()) == reuse_scratch
    if reuse_scratch:
        assert packed.data_ptr() >= scratch[0][active_pages].data_ptr()
    kwargs = scatter.call_args.kwargs
    gathered = torch.cat((expected, expected + 30))
    torch.testing.assert_close(kwargs["key"], gathered[..., :NOPE_DIM])
    torch.testing.assert_close(kwargs["value"], gathered[..., NOPE_DIM:])
    assert kwargs["slot_mapping"] is metadata.slot_mapping


def _make_impl(layer_index=0) -> AscendMLAImpl:
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.layer_name = f"model.layers.{layer_index}.self_attn.attn"
    impl.use_flashmla = False
    impl.use_quant_flashmla = False
    impl._is_k3_dspark_draft = False
    impl.dcp_q_replicate_enabled = False
    impl.use_mla_rope = True
    impl.qk_rope_head_dim = ROPE_DIM
    impl.dtype = torch.bfloat16
    impl.fa_quant_layer = False
    impl.support_fp8_attention = False
    impl.num_kv_heads = 1
    impl.num_heads = 8
    impl.mlapo_num_heads = 8
    impl.kv_lora_rank = NOPE_DIM
    impl.qk_nope_head_dim = 128
    impl.qk_head_dim = impl.qk_nope_head_dim + ROPE_DIM
    impl.v_head_dim = 128
    impl.q_lora_rank = 128
    impl.fused_qkv_a_proj = SimpleNamespace(weight=MagicMock(), input_size=7168)
    impl.q_proj = SimpleNamespace(weight=MagicMock(), _chunk_size=0)
    impl.q_a_layernorm = SimpleNamespace(
        weight=SimpleNamespace(data=torch.ones(128)),
        variance_epsilon=1e-6,
    )
    impl.kv_a_layernorm = SimpleNamespace(
        weight=SimpleNamespace(data=torch.ones(NOPE_DIM)),
        variance_epsilon=1e-6,
    )
    impl.mlapo_W_UK_T = torch.empty(8, 128, NOPE_DIM)
    impl.kv_b_proj = MagicMock()
    impl.layerwise_kv_cache_hook = None
    impl._prolog_v3_weights = {
        "quant_type": None,
        "weight_dq": torch.empty(128, 128),
        "weight_uq_qr": torch.empty(128, 8 * 192),
        "weight_dkv_kr": torch.empty(128, FUSED_DIM),
        "weight_uk": torch.empty(8, 128, NOPE_DIM),
        "num_heads": 8,
    }
    return impl


def _construct_impl(pcp_size: int, dcp_size: int) -> AscendMLAImpl:
    """Construct the production MLA implementation without weight processing."""
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            runner_type="generate", dtype=torch.float16, hf_config=SimpleNamespace(model_type="deepseek_v3")
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            pcp_shard_decode_requests=pcp_size > 1 and dcp_size == 1,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        speculative_config=None,
    )
    with (
        patch.object(mla_v1, "get_current_vllm_config", return_value=config),
        patch.object(
            mla_v1,
            "get_current_hardware_profile",
            return_value=SimpleNamespace(supports=lambda _capability: False),
        ),
        patch.object(mla_v1, "enabling_mlapo", return_value=False),
        patch.object(mla_v1, "enable_fa_quant", return_value=False),
    ):
        return AscendMLAImpl(
            num_heads=8,
            head_size=FUSED_DIM,
            scale=1.0,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            logits_soft_cap=None,
            attn_type="decoded_attention",
            kv_sharing_target_layer_name=None,
            q_lora_rank=128,
            kv_lora_rank=NOPE_DIM,
            qk_nope_head_dim=128,
            qk_rope_head_dim=ROPE_DIM,
            qk_head_dim=128 + ROPE_DIM,
            v_head_dim=128,
            rotary_emb=None,
            fused_qkv_a_proj=MagicMock(),
            q_b_proj=MagicMock(),
            kv_b_proj=MagicMock(),
            o_proj=None,
            use_mla_rope=True,
        )


def _make_post_load_impl(monkeypatch, impl_type=AscendMLAImpl, *, layer_index=0):
    """Run the actual weight hook with small, already loaded projections."""
    impl = impl_type.__new__(impl_type)
    impl.__dict__.update(_make_impl(layer_index).__dict__)
    impl.num_heads = impl.num_heads_padded = 2
    impl.head_padding = 0
    impl.mlapo_num_heads = 2
    impl.q_lora_rank = impl.kv_lora_rank = 4
    impl.qk_nope_head_dim = impl.qk_rope_head_dim = 2
    impl.qk_head_dim = 4
    impl.v_head_dim = 2
    impl.enable_mlapo = False
    impl.use_pcp = False
    impl.use_dcp = impl_type is AscendMlaDCPImpl
    impl.is_pcp_decode_sharded = False
    impl.is_draft_model = False
    impl._pcp_decode_workspace = None
    impl.speculative_config = None
    impl._prolog_v3_weights = None
    impl._dcp_current_kv_buffers = None
    impl._dcp_prefill_current_kv_buffers = None
    impl.q_a_layernorm = SimpleNamespace(weight=torch.ones(4), variance_epsilon=1e-6)
    impl.kv_a_layernorm = SimpleNamespace(weight=torch.ones(4), variance_epsilon=1e-6)
    quant_method = object.__new__(AscendW8A8LinearMethod)
    impl.fused_qkv_a_proj = SimpleNamespace(
        weight=torch.ones(4, 10),
        input_size=7168,
        weight_scale=torch.ones(10),
        quant_method=SimpleNamespace(quant_method=quant_method),
    )
    impl.q_proj = SimpleNamespace(
        weight=torch.ones(4, 8),
        weight_scale=torch.ones(8),
        quant_method=SimpleNamespace(quant_method=quant_method),
        _chunk_size=0,
    )
    impl.kv_b_proj = SimpleNamespace(
        weight=torch.ones(8, 4),
        quant_method=UnquantizedLinearMethod(),
    )
    impl.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace()
        ),
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE, cache_dtype="auto"),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=4),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=2),
        speculative_config=None,
        kv_transfer_config=None,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    owner = MLAAttention.__new__(MLAAttention)
    nn.Module.__init__(owner)
    owner.attn_backend = mla_v1.AscendMLABackend
    owner.impl = impl
    owner.indexer = None
    owner.kv_cache_dtype = "auto"
    owner.head_size = impl.kv_lora_rank + impl.qk_rope_head_dim
    # vLLM main's ``MLAAttention.get_kv_cache_spec`` reads this instance
    # attribute set by ``__init__``; this stub bypasses ``__init__``.
    owner.topk_buffer_width = None
    owner.sliding_window = None
    owner.non_causal_multi_token_decode = False
    impl.vllm_config.compilation_config.static_forward_context[impl.layer_name] = owner
    monkeypatch.setattr(mla_v1, "maybe_trans_nz", lambda tensor: tensor)
    monkeypatch.setattr(torch_npu, "npu_format_cast", lambda tensor, _format: tensor)
    monkeypatch.setattr(mla_v1, "get_offloader", lambda: NoopOffloader())
    monkeypatch.setattr(mla_v1, "is_dcp_enabled", lambda: impl.use_dcp)
    monkeypatch.setattr(
        mla_v1,
        "get_ascend_config",
        lambda: SimpleNamespace(
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
            mlapo_keep_prefill_weights=True,
        ),
    )
    monkeypatch.setattr(
        mla_v1,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda _capability: False),
    )
    return impl


@pytest.mark.parametrize("native_weights", [False, True])
def test_post_load_prepares_private_prolog_weights(monkeypatch, native_weights):
    impl = _make_post_load_impl(monkeypatch)
    if native_weights:
        for projection in (impl.fused_qkv_a_proj, impl.q_proj):
            projection.weight = projection.weight.T.contiguous()
            projection.quant_method = UnquantizedLinearMethod()

    impl.process_weights_after_loading(torch.bfloat16)

    prepared = impl._prolog_v3_weights
    assert prepared is not None
    assert prepared["weight_dq"].shape == (4, 4)
    assert prepared["weight_dkv_kr"].shape == (4, 6)
    assert prepared["weight_uq_qr"].shape == (4, 8)
    assert prepared["weight_uk"] is impl.mlapo_W_UK_T


def test_post_load_prepares_sliding_window_prolog_weights(monkeypatch):
    impl = _make_post_load_impl(monkeypatch)
    config = impl.vllm_config
    owner = config.compilation_config.static_forward_context[impl.layer_name]
    owner.sliding_window = BLOCK_SIZE
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    assert owner.get_kv_cache_config(config).manager_cls is SlidingWindowManager

    impl.process_weights_after_loading(torch.bfloat16)

    assert impl._prolog_v3_weights is not None


@pytest.fixture
def make_pcp_layer(monkeypatch):
    manager = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(mla_v1, "current_workspace_manager", lambda: manager)

    def make_layer(layer_index):
        impl = _make_post_load_impl(monkeypatch, layer_index=layer_index)
        impl.use_pcp = impl.is_pcp_decode_sharded = True
        impl.vllm_config.compilation_config.cudagraph_capture_sizes = [8]
        impl.vllm_config.parallel_config.prefill_context_parallel_size = 2
        impl.vllm_config.parallel_config.decode_context_parallel_size = 1
        return impl

    return make_layer


@pytest.mark.parametrize("support_fp8_attention", [False, True])
@pytest.mark.parametrize("is_draft_model", [False, True], ids=["target", "draft"])
def test_pcp_static_w8a8_prepares_decode_writer_for_target_only(make_pcp_layer, support_fp8_attention, is_draft_model):
    impl = make_pcp_layer(0)
    impl.support_fp8_attention = support_fp8_attention
    impl.is_draft_model = is_draft_model

    impl.process_weights_after_loading(torch.bfloat16)

    if is_draft_model:
        assert impl._prolog_v3_weights is None
        assert impl._pcp_decode_workspace is None
    else:
        assert impl._prolog_v3_weights["quant_type"] is AscendW8A8LinearMethod
        assert impl._pcp_decode_workspace is not None


def test_pcp_layers_share_workspace_by_capacity(make_pcp_layer):
    first, second, larger = (make_pcp_layer(i) for i in range(3))
    larger.vllm_config.compilation_config.cudagraph_capture_sizes = [32]
    first.process_weights_after_loading(torch.bfloat16)
    larger.process_weights_after_loading(torch.bfloat16)
    workspace = first._pcp_decode_workspace
    assert workspace[2].numel() == 16
    assert larger._pcp_decode_workspace[2].numel() == 32
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(workspace, larger._pcp_decode_workspace))

    mla_v1.current_workspace_manager().lock()
    second.process_weights_after_loading(torch.bfloat16)
    first.process_weights_after_loading(torch.bfloat16)
    assert second._pcp_decode_workspace is first._pcp_decode_workspace is workspace


@pytest.mark.parametrize("free_source_weights", [False, True])
def test_post_load_reuses_mlapo_projection_storage(monkeypatch, free_source_weights):
    impl = _make_post_load_impl(monkeypatch)
    impl.enable_mlapo = True
    if free_source_weights:
        impl.vllm_config.kv_transfer_config = SimpleNamespace(kv_connector="MooncakeConnectorV2", is_kv_consumer=True)
        monkeypatch.setattr(
            mla_v1,
            "get_ascend_config",
            lambda: SimpleNamespace(
                sparse_kv_offload_config=SimpleNamespace(enabled=False), mlapo_keep_prefill_weights=False
            ),
        )

    impl.process_weights_after_loading(torch.bfloat16)

    prepared = impl._prolog_v3_weights
    assert prepared is not None
    for name in ("weight_dq", "weight_dkv_kr", "weight_uq_qr", "dequant_scale_w_dq"):
        assert prepared[name] is getattr(impl, name)
    assert prepared["weight_uk"] is impl.mlapo_W_UK_T
    if free_source_weights:
        assert impl.fused_qkv_a_proj.weight is None
        assert impl.q_proj.weight is None


def test_post_load_refreshes_private_prolog_weights_in_place(monkeypatch):
    impl = _make_post_load_impl(monkeypatch)
    impl.process_weights_after_loading(torch.bfloat16)
    prepared = impl._prolog_v3_weights
    assert prepared is not None
    pointers = {name: value.data_ptr() for name, value in prepared.items() if isinstance(value, torch.Tensor)}
    impl.fused_qkv_a_proj.weight = torch.full((4, 10), 2.0)
    impl.q_proj.weight = torch.full((4, 8), 3.0)
    impl.fused_qkv_a_proj.weight_scale = torch.full((10,), 4.0)
    impl.q_proj.weight_scale = torch.full((8,), 5.0)

    impl.process_weights_after_loading(torch.bfloat16)

    assert impl._prolog_v3_weights is prepared
    for name, pointer in pointers.items():
        assert prepared[name].data_ptr() == pointer
    torch.testing.assert_close(prepared["weight_dq"], torch.full((4, 4), 2.0))
    torch.testing.assert_close(prepared["weight_dkv_kr"], torch.full((4, 6), 2.0))
    torch.testing.assert_close(prepared["weight_uq_qr"], torch.full((4, 8), 3.0))
    torch.testing.assert_close(prepared["dequant_scale_w_dq"], torch.full((1, 4), 4.0))
    torch.testing.assert_close(prepared["dequant_scale_w_uq_qr"], torch.full((1, 8), 5.0))


@pytest.mark.parametrize("offloader_type", [PrefetchOffloader, AscendPrefetchOffloader])
def test_post_load_offloader_keeps_prolog_weights_lazy(monkeypatch, offloader_type):
    impl = _make_post_load_impl(monkeypatch)
    offloader = offloader_type.__new__(offloader_type)
    monkeypatch.setattr(mla_v1, "get_offloader", lambda: offloader)

    impl.process_weights_after_loading(torch.bfloat16)

    assert impl._prolog_v3_weights is None


@pytest.mark.parametrize(
    "excluded_path",
    [
        "fp16",
        "no_rope",
        "pcp",
        "indexer",
        "sparse_offload",
        "compress",
        "fa_quant",
        "unsupported_quant",
        "model_version",
        "block_stride",
        "unsupported_pd",
    ],
)
def test_post_load_skips_unused_prolog_weights(monkeypatch, excluded_path):
    impl = _make_post_load_impl(monkeypatch)
    config = impl.vllm_config
    owner = config.compilation_config.static_forward_context[impl.layer_name]
    if excluded_path == "fp16":
        impl.dtype = torch.float16
    elif excluded_path == "no_rope":
        impl.use_mla_rope = False
    elif excluded_path == "pcp":
        impl.use_pcp = True
    elif excluded_path == "indexer":
        owner.indexer = nn.Identity()
    elif excluded_path == "sparse_offload":
        monkeypatch.setattr(
            mla_v1,
            "get_ascend_config",
            lambda: SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=True)),
        )
    elif excluded_path == "compress":
        config.model_config.hf_config.compress_ratios = [1]
    elif excluded_path == "fa_quant":
        impl.fa_quant_layer = True
        impl._mlapo_uses_native_weights = False
        owner.quant_kscale = torch.ones(1)
        owner.fak_descale_float = torch.ones(1)
        owner.fak_descale_reciprocal = torch.ones(1)
    elif excluded_path == "unsupported_quant":
        for projection in (impl.fused_qkv_a_proj, impl.q_proj):
            projection.quant_method.quant_method = object.__new__(AscendW8A8FP8DynamicLinearMethod)
    elif excluded_path == "model_version":
        owner.model_version = "glm5_next"
    elif excluded_path == "block_stride":
        owner.indexes_kv_by_block_stride = True
    else:
        config.kv_transfer_config = SimpleNamespace(kv_connector="UnsupportedConnector")

    impl.process_weights_after_loading(torch.bfloat16)

    # V2 no longer keeps these global cache modes on the legacy writer layout,
    # so the sparse-offload/compress paths prepare the private weights.
    if excluded_path in ("sparse_offload", "compress"):
        assert impl._prolog_v3_weights is not None
    else:
        assert impl._prolog_v3_weights is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("tokens_per_state", 2),
        ("model_version", "deepseek_v4"),
        ("indexes_kv_by_block_stride", True),
        ("cache_sparse_sfa_c8", True),
    ],
)
def test_post_load_generic_spec_uses_same_layout_exclusions(monkeypatch, field, value):
    impl = _make_post_load_impl(monkeypatch)
    config = impl.vllm_config
    owner = config.compilation_config.static_forward_context[impl.layer_name]
    cache_spec = owner.get_kv_cache_config(config).spec
    assert supports_strided_mla_cache(config, owner, cache_spec)
    object.__setattr__(cache_spec, field, value)

    assert not supports_strided_mla_cache(config, owner, cache_spec)


def test_dcp_post_load_prepares_prolog_weights_after_current_kv_buffers(monkeypatch):
    impl = _make_post_load_impl(monkeypatch, AscendMlaDCPImpl)
    prepare = impl._prepare_prolog_v3_weights

    def prepare_after_buffers():
        assert impl._dcp_current_kv_buffers_are_sufficient()
        return prepare()

    impl._prepare_prolog_v3_weights = MagicMock(side_effect=prepare_after_buffers)

    impl.process_weights_after_loading(torch.bfloat16)

    impl._prepare_prolog_v3_weights.assert_called_once()
    assert impl._prolog_v3_weights is not None
    assert impl._dcp_current_kv_buffers is not None
    assert impl._dcp_prefill_current_kv_buffers is not None


@pytest.mark.parametrize(
    ("pcp_size", "dcp_size", "expected_pcp", "expected_dcp"),
    [
        (1, 1, False, False),
        (1, 2, False, True),
        (2, 1, True, False),
        (2, 2, True, True),
    ],
)
def test_constructor_initializes_parallel_routing_flags(
    pcp_size,
    dcp_size,
    expected_pcp,
    expected_dcp,
):
    impl = _construct_impl(pcp_size, dcp_size)

    assert impl.use_pcp is expected_pcp
    assert impl.use_dcp is expected_dcp
    assert impl.is_pcp_decode_sharded is (expected_pcp and dcp_size == 1)


def _component_major_cache(blocks: int = 4):
    page = BLOCK_SIZE * FUSED_DIM
    raw = torch.arange(blocks * 2 * page, dtype=torch.float32).reshape(blocks * 2, page)
    nope = raw.as_strided(
        (blocks, BLOCK_SIZE, 1, NOPE_DIM),
        (2 * page, NOPE_DIM, NOPE_DIM, 1),
        0,
    )
    rope = raw.as_strided(
        (blocks, BLOCK_SIZE, 1, ROPE_DIM),
        (2 * page, ROPE_DIM, ROPE_DIM, 1),
        BLOCK_SIZE * NOPE_DIM,
    )
    return nope, rope


def _token_fused_cache(blocks: int = 4):
    fused = torch.arange(blocks * BLOCK_SIZE * FUSED_DIM, dtype=torch.float32).reshape(blocks, BLOCK_SIZE, 1, FUSED_DIM)
    nope = fused[..., :NOPE_DIM]
    rope = fused[..., NOPE_DIM:]
    return nope, rope


@pytest.mark.parametrize(
    "extensible, quantized, expected", [(True, False, True), (False, False, False), (True, True, False)]
)
def test_flashmla_extensible_writer_avoids_copying_unmapped_tail(extensible, quantized, expected):
    impl = _make_impl()
    impl.use_flashmla = True
    impl.use_quant_flashmla = quantized
    impl.is_draft_model = False
    impl.W_UV = torch.empty(1)
    impl.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(is_hybrid=False),
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE, enable_extensible_kv_cache=extensible),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[8]),
    )
    impl._flashmla_strided_kv_writer = impl._enable_flashmla_strided_kv_writer()
    assert impl._flashmla_strided_kv_writer is expected
    impl._prepare_strided_kv_workspace()
    fused = torch.empty((4, BLOCK_SIZE, 1, FUSED_DIM), dtype=impl.dtype)
    views = fused.split((NOPE_DIM, ROPE_DIM), dim=-1)
    slots = torch.arange(8)
    for allow_flashmla in (False, True):
        assert impl._should_use_strided_kv_writer(views, slots, 8, allow_flashmla=allow_flashmla) is expected


def _load_cache_rows_on_cpu(cache_k, cache_v, slots):
    packed = cache_k.new_zeros((slots.numel(), cache_k.shape[-1] + cache_v.shape[-1]))
    for row, slot in enumerate(slots.reshape(-1).tolist()):
        if slot >= 0:
            block, offset = divmod(slot, cache_k.shape[1])
            packed[row, : cache_k.shape[-1]] = cache_k[block, offset, 0]
            packed[row, cache_k.shape[-1] :] = cache_v[block, offset, 0]
    return packed


@pytest.mark.parametrize("cache_factory", [_component_major_cache, _token_fused_cache])
@pytest.mark.parametrize("slots", [[], [0], [129, -1, 0, 129, 3]])
def test_current_kv_gather_materializes_only_selected_rows(cache_factory, slots):
    cache_k, cache_v = cache_factory()
    slot_tensor = torch.tensor(slots, dtype=torch.int64)
    packed = _load_cache_rows_on_cpu(cache_k, cache_v, slot_tensor)

    class CacheReadGuard(torch.Tensor):
        def __getitem__(self, index):
            raise AssertionError("Do not index the entire strided cache.")

        def contiguous(self, *args, **kwargs):
            raise AssertionError("Do not materialize the entire strided cache.")

    guarded_cache = (cache_k.as_subclass(CacheReadGuard), cache_v.as_subclass(CacheReadGuard))
    with patch.object(mla_v1, "load_mla_cache_rows_by_slots", return_value=packed) as mock_reader:
        nope, rope = AscendMLAImpl._gather_current_kv_from_cache(guarded_cache, slot_tensor)

    mock_reader.assert_called_once_with(*guarded_cache, slot_tensor)
    assert nope.shape == (len(slots), 1, NOPE_DIM)
    assert rope.shape == (len(slots), 1, ROPE_DIM)
    assert nope.is_contiguous() and rope.is_contiguous()
    torch.testing.assert_close(nope[:, 0], packed[:, :NOPE_DIM])
    torch.testing.assert_close(rope[:, 0], packed[:, NOPE_DIM:])
    # Patching Tensor.__getitem__ leaves CPython sequence slots changed even
    # after restoration, breaking scalar-tensor construction in later EPLB UTs.
    torch.testing.assert_close(
        torch.tensor([torch.tensor(3), torch.tensor(7)], dtype=torch.int32),
        torch.tensor([3, 7], dtype=torch.int32),
    )


@pytest.mark.parametrize("cache_factory", [_component_major_cache, _token_fused_cache])
def test_strided_mla_caches_require_prolog_v3(cache_factory):
    impl = _make_impl()
    nope, rope = cache_factory()
    assert impl._cache_requires_prolog_v3_writer((nope, rope))


def test_contiguous_mla_cache_does_not_force_prolog_v3():
    impl = _make_impl()
    nope, rope = _component_major_cache()
    assert not impl._cache_requires_prolog_v3_writer((nope.contiguous(), rope.contiguous()))


def test_prolog_v3_weights_pad_native_query_heads(monkeypatch):
    impl = _make_impl()
    impl._prolog_v3_weights = None
    impl.num_heads = 3
    impl.num_heads_padded = 4
    impl.head_padding = 1
    impl.qk_head_dim = impl.qk_nope_head_dim + ROPE_DIM
    impl.mlapo_W_UK_T = torch.arange(3 * impl.qk_nope_head_dim * NOPE_DIM, dtype=torch.float32).reshape(
        3, impl.qk_nope_head_dim, NOPE_DIM
    )
    impl.fused_qkv_a_proj = SimpleNamespace(
        weight=SimpleNamespace(data=torch.randn(128 + FUSED_DIM, 128)),
        quant_method=SimpleNamespace(quant_method=None),
    )
    impl.q_proj = SimpleNamespace(
        weight=SimpleNamespace(data=torch.randn(3 * impl.qk_head_dim, 128)),
        _chunk_size=0,
    )
    monkeypatch.setattr("vllm_ascend.attention.mla_v1.torch_npu.npu_format_cast", lambda tensor, _: tensor)

    prepared = impl._prepare_prolog_v3_weights()

    assert prepared["num_heads"] == 4
    assert prepared["weight_uq_qr"].shape == (128, 4 * impl.qk_head_dim)
    assert prepared["weight_uk"].shape == (4, impl.qk_nope_head_dim, NOPE_DIM)


def test_prolog_v3_weights_reuse_prepared_weights_after_source_free():
    impl = _make_impl()
    impl._prolog_v3_weights = None
    quant_method = object.__new__(AscendW8A8LinearMethod)
    impl._get_context_prolog_quant_method = lambda _layer: quant_method

    weight_dq = torch.empty(1)
    weight_dkv_kr = torch.empty(2)
    weight_uq_qr = torch.empty(3)
    impl.weight_dq = weight_dq
    impl.weight_dkv_kr = weight_dkv_kr
    impl.weight_uq_qr = weight_uq_qr
    impl.dequant_scale_w_dq = torch.empty(4)
    impl.dequant_scale_w_dkv_kr = torch.empty(5)
    impl.dequant_scale_w_uq_qr = torch.empty(6)
    impl.fused_qkv_a_proj.weight = None
    impl.q_proj.weight = None

    prepared = impl._prepare_prolog_v3_weights()

    assert prepared["weight_dq"] is weight_dq
    assert prepared["weight_dkv_kr"] is weight_dkv_kr
    assert prepared["weight_uq_qr"] is weight_uq_qr
    assert prepared["dequant_scale_w_dq"] is impl.dequant_scale_w_dq


def test_prolog_v3_weights_accept_static_w8a8(monkeypatch):
    impl = _make_impl()
    impl._prolog_v3_weights = None
    quant_method = object.__new__(AscendW8A8LinearMethod)
    impl._get_context_prolog_quant_method = lambda _layer: quant_method
    fused_output_dim = impl.q_lora_rank + FUSED_DIM
    q_output_dim = impl.num_heads * (impl.qk_nope_head_dim + ROPE_DIM)
    impl.fused_qkv_a_proj = SimpleNamespace(
        weight=SimpleNamespace(data=torch.zeros(impl.q_lora_rank, fused_output_dim)),
        weight_scale=torch.ones(fused_output_dim),
        quant_method=SimpleNamespace(quant_method=quant_method),
    )
    impl.q_proj = SimpleNamespace(
        weight=SimpleNamespace(data=torch.zeros(impl.q_lora_rank, q_output_dim)),
        weight_scale=torch.ones(q_output_dim),
        _chunk_size=0,
    )
    monkeypatch.setattr("vllm_ascend.attention.mla_v1.torch_npu.npu_format_cast", lambda tensor, _: tensor)

    prepared = impl._prepare_prolog_v3_weights()

    assert prepared["quant_type"] is AscendW8A8LinearMethod
    assert prepared["weight_dq"].shape == (impl.q_lora_rank, impl.q_lora_rank)
    assert prepared["weight_dkv_kr"].shape == (impl.q_lora_rank, FUSED_DIM)
    assert prepared["weight_uq_qr"].shape == (impl.q_lora_rank, q_output_dim)
    assert prepared["dequant_scale_w_dq"].shape == (1, impl.q_lora_rank)
    assert prepared["dequant_scale_w_dkv_kr"].shape == (1, FUSED_DIM)
    assert prepared["dequant_scale_w_uq_qr"].shape == (1, q_output_dim)


def test_prolog_v3_weights_keep_int8_dynamic_scale_layout_on_a5(monkeypatch):
    impl = _make_impl()
    impl._prolog_v3_weights = None
    impl.support_fp8_attention = True
    quant_method = object.__new__(AscendW8A8DynamicLinearMethod)
    impl._get_context_prolog_quant_method = lambda _layer: quant_method
    fused_output_dim = impl.q_lora_rank + FUSED_DIM
    q_output_dim = impl.num_heads * (impl.qk_nope_head_dim + ROPE_DIM)
    impl.fused_qkv_a_proj = SimpleNamespace(
        weight=SimpleNamespace(data=torch.zeros(impl.q_lora_rank, fused_output_dim)),
        weight_scale=torch.ones(fused_output_dim),
        quant_method=SimpleNamespace(quant_method=quant_method),
    )
    impl.q_proj = SimpleNamespace(
        weight=SimpleNamespace(data=torch.zeros(impl.q_lora_rank, q_output_dim)),
        weight_scale=torch.ones(q_output_dim),
        _chunk_size=0,
    )
    monkeypatch.setattr("vllm_ascend.attention.mla_v1.torch_npu.npu_format_cast", lambda tensor, _: tensor)

    prepared = impl._prepare_prolog_v3_weights()

    assert prepared["dequant_scale_w_dq"].shape == (1, impl.q_lora_rank)
    assert prepared["dequant_scale_w_dkv_kr"].shape == (1, FUSED_DIM)
    assert prepared["dequant_scale_w_uq_qr"].shape == (1, q_output_dim)


@pytest.mark.parametrize(
    "fused_method,q_method",
    [
        (object.__new__(AscendW8A8FP8DynamicLinearMethod), object.__new__(AscendW8A8FP8DynamicLinearMethod)),
        (object.__new__(AscendW8A8DynamicLinearMethod), None),
        (None, object.__new__(AscendW8A8DynamicLinearMethod)),
    ],
)
def test_unsupported_or_mixed_prolog_quantization_keeps_legacy_path(fused_method, q_method):
    impl = _make_impl()
    impl.fused_qkv_a_proj = SimpleNamespace(quant_method=SimpleNamespace(quant_method=fused_method))
    impl.q_proj = SimpleNamespace(quant_method=SimpleNamespace(quant_method=q_method), _chunk_size=0)
    nope, rope = _component_major_cache()

    assert not impl.supports_prolog_v3_quantization()
    assert not impl._cache_requires_prolog_v3_writer((nope, rope))


def test_mla_without_q_lora_keeps_legacy_writer():
    impl = _make_impl()
    impl.q_lora_rank = None
    impl.fused_qkv_a_proj = None
    impl.q_a_layernorm = None
    nope, rope = _component_major_cache()

    assert not impl.supports_prolog_v3_projection()
    assert not impl._cache_requires_prolog_v3_writer((nope, rope))


def test_prolog_v3_writer_requires_rope_and_operator(monkeypatch):
    impl = _make_writer_impl(is_hybrid=True)
    nope, rope = _component_major_cache()

    impl._prepare_strided_kv_workspace()
    assert impl._strided_kv_workspace is None
    assert impl.supports_prolog_v3_writer()
    assert impl._cache_requires_prolog_v3_writer((nope, rope))

    impl.use_mla_rope = False
    assert not impl.supports_prolog_v3_writer()
    assert not impl._cache_requires_prolog_v3_writer((nope, rope))
    impl.use_mla_rope = True

    monkeypatch.delattr(torch_npu, "npu_mla_prolog_v3")
    assert not impl.supports_prolog_v3_writer()
    assert not impl._cache_requires_prolog_v3_writer((nope, rope))
    impl._prepare_strided_kv_workspace()
    assert impl.supports_strided_mla_writer()


def test_prolog_v3_writer_excludes_native_fp16():
    impl = _make_impl()
    nope, rope = _component_major_cache()
    impl.dtype = torch.float16

    assert not impl.supports_prolog_v3_dtype()
    assert not impl.supports_prolog_v3_writer()
    assert not impl._cache_requires_prolog_v3_writer((nope, rope))


def test_dcp_current_kv_capacity_uses_decode_query_len():
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=16384),
    )
    impl.speculative_config = SimpleNamespace(num_speculative_tokens=3)

    assert impl._required_dcp_current_kv_capacity() == 128

    impl.vllm_config.scheduler_config.max_num_batched_tokens = 96
    assert impl._required_dcp_current_kv_capacity() == 96


def test_dcp_prefill_current_kv_capacity_uses_batched_tokens():
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=4096),
    )

    assert impl._required_dcp_prefill_current_kv_capacity() == 4096


@pytest.mark.parametrize(
    ("use_dcp", "use_pcp", "decode_sharded", "use_rope", "expected_buffers"),
    [
        (False, False, False, True, "none"),
        (True, False, False, True, "both"),
        (True, True, False, True, "none"),
        (True, False, True, True, "none"),
        (False, False, False, False, "none"),
        (True, False, False, False, "decode"),
        (True, True, False, False, "decode"),
    ],
)
def test_dcp_post_load_allocates_only_consumed_workspaces(use_dcp, use_pcp, decode_sharded, use_rope, expected_buffers):
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192, max_num_seqs=32),
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE),
    )
    impl.speculative_config = SimpleNamespace(num_speculative_tokens=7)
    impl.use_dcp = use_dcp
    impl.use_pcp = use_pcp
    impl.is_pcp_decode_sharded = decode_sharded
    impl.enable_mlapo = True
    impl.fa_quant_layer = False
    impl.use_mla_rope = use_rope
    impl.num_kv_heads = 1
    impl.kv_lora_rank = NOPE_DIM
    impl.qk_rope_head_dim = ROPE_DIM
    impl.dtype = torch.bfloat16
    impl.fused_qkv_a_proj = SimpleNamespace(weight=torch.empty(1))
    impl._dcp_current_kv_buffers = None
    impl._dcp_prefill_current_kv_buffers = None
    impl.supports_prolog_v3_writer = lambda: use_rope

    with (
        patch.object(AscendMLAImpl, "process_weights_after_loading"),
        patch.object(AscendMLAImpl, "_prepare_prolog_v3_weights_after_loading"),
    ):
        impl.process_weights_after_loading(torch.bfloat16)

    assert (impl._dcp_current_kv_buffers is not None) is (expected_buffers != "none")
    assert (impl._dcp_prefill_current_kv_buffers is not None) is (expected_buffers == "both")
    if expected_buffers != "none":
        assert impl._dcp_current_kv_buffers is not None
        assert impl._dcp_current_kv_buffers[2].numel() == 256
    if expected_buffers == "both":
        assert impl._dcp_prefill_current_kv_buffers is not None
        assert impl._dcp_prefill_current_kv_buffers[2].numel() == 8192


@pytest.mark.parametrize("block_size", [128, 1536])
def test_dcp_current_kv_buffers_survive_reloads(block_size):
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=256, max_num_seqs=256),
        cache_config=SimpleNamespace(block_size=block_size),
    )
    impl.speculative_config = None
    impl.num_kv_heads = 1
    impl.kv_lora_rank = NOPE_DIM
    impl.qk_rope_head_dim = ROPE_DIM
    impl.dtype = torch.float32
    impl.fused_qkv_a_proj = SimpleNamespace(weight=torch.empty(1))
    impl._dcp_current_kv_buffers = None
    impl._dcp_prefill_current_kv_buffers = None
    impl.supports_prolog_v3_writer = lambda: False

    impl._prepare_dcp_current_kv_buffers()
    first_buffers = impl._dcp_current_kv_buffers
    assert first_buffers is not None
    assert first_buffers[0].shape == (2, 128, 1, NOPE_DIM)
    assert first_buffers[1].shape == (2, 128, 1, ROPE_DIM)
    assert first_buffers[2].tolist() == list(range(256))

    impl._prepare_dcp_current_kv_buffers()
    assert impl._dcp_current_kv_buffers is first_buffers
    assert all(
        first.data_ptr() == second.data_ptr()
        for first, second in zip(first_buffers, impl._dcp_current_kv_buffers, strict=True)
    )


@pytest.mark.parametrize("block_size", [128, 1536])
def test_dcp_prolog_buffers_survive_reloads_and_use_disjoint_workspaces(block_size):
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096, max_num_seqs=32),
        cache_config=SimpleNamespace(block_size=block_size),
    )
    impl.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    impl.num_kv_heads = 1
    impl.kv_lora_rank = NOPE_DIM
    impl.qk_rope_head_dim = ROPE_DIM
    impl.dtype = torch.float32
    impl.fused_qkv_a_proj = SimpleNamespace(weight=torch.empty(1))
    impl._dcp_current_kv_buffers = None
    impl._dcp_prefill_current_kv_buffers = None
    impl.supports_prolog_v3_writer = lambda: True

    impl._prepare_dcp_current_kv_buffers()
    first_decode_buffers = impl._dcp_current_kv_buffers
    first_prefill_buffers = impl._dcp_prefill_current_kv_buffers
    assert first_decode_buffers is not None
    assert first_prefill_buffers is not None
    assert first_decode_buffers[0].shape == (1, 128, 1, NOPE_DIM)
    assert first_prefill_buffers[0].shape == (32, 128, 1, NOPE_DIM)
    assert first_decode_buffers[0].untyped_storage() is not first_prefill_buffers[0].untyped_storage()
    assert impl._dcp_current_kv_buffers_are_sufficient()

    impl._prepare_dcp_current_kv_buffers()
    assert impl._dcp_current_kv_buffers is first_decode_buffers
    assert impl._dcp_prefill_current_kv_buffers is first_prefill_buffers


@pytest.mark.parametrize(
    "num_decode,padding,layerwise",
    [(0, 0, False), (0, 3, False), (2, 0, False), (2, 3, False), (2, 0, True)],
)
def test_mla_preprocess_prolog_v3_replaces_rmsnorm_rope_cache_writer(num_decode, padding, layerwise):
    impl = _make_impl()
    order = []
    if layerwise:
        impl.layerwise_kv_cache_hook = SimpleNamespace(
            layerwise=True, wait_for_layer=lambda name: order.append(("broadcast", name))
        )
    num_prefill = 3
    total_tokens = num_decode + num_prefill + padding
    qkv_lora = torch.zeros(total_tokens, impl.q_lora_rank + FUSED_DIM)
    impl.fused_qkv_a_proj = MagicMock(return_value=(qkv_lora,))
    impl.q_a_layernorm = MagicMock(side_effect=lambda tensor: tensor)
    impl.q_proj = MagicMock(
        side_effect=lambda tensor: (torch.zeros(tensor.shape[0], impl.num_heads * (impl.qk_nope_head_dim + ROPE_DIM)),)
    )
    impl.rope_single = MagicMock(side_effect=lambda tensor, _cos, _sin: tensor)
    nope, rope = _component_major_cache()
    nope.fill_(1.0)
    rope.fill_(2.0)

    hidden = torch.randn(total_tokens, 128)
    decode_cos = torch.randn(num_decode, ROPE_DIM)
    decode_sin = torch.randn(num_decode, ROPE_DIM)
    prefill_cos = torch.randn(num_prefill + padding, 1, 1, ROPE_DIM)
    prefill_sin = torch.randn(num_prefill + padding, 1, 1, ROPE_DIM)
    original_cos, original_sin = prefill_cos.clone(), prefill_sin.clone()
    metadata = SimpleNamespace(
        external_flashmla=None,
        num_decode_tokens=num_decode,
        num_actual_tokens=num_decode + num_prefill,
        slot_mapping=torch.tensor([0, 1][:num_decode] + [129, 130, 131] + [-1] * padding),
        decode=SimpleNamespace(cos=decode_cos, sin=decode_sin),
        prefill=SimpleNamespace(cos=prefill_cos, sin=prefill_sin),
    )

    def fake_prolog(**kwargs):
        if layerwise:
            order.append(("prolog", impl.layer_name))
        tokens = kwargs["token_x"].shape[0]
        return (
            torch.zeros(tokens, impl.num_heads * NOPE_DIM),
            torch.zeros(tokens, impl.num_heads * ROPE_DIM),
            None,
            None,
            None,
        )

    projected = torch.zeros(num_prefill, impl.num_heads * (impl.qk_nope_head_dim + impl.v_head_dim))
    impl.kv_b_proj.return_value = (projected,)
    impl._prepare_prolog_v3_weights = lambda: impl._prolog_v3_weights

    with (
        patch("torch_npu.npu_mla_prolog_v3", side_effect=fake_prolog) as mock_prolog,
        patch("torch_npu.npu_kv_rmsnorm_rope_cache") as mock_legacy,
        patch.object(mla_v1, "load_mla_cache_rows_by_slots", side_effect=_load_cache_rows_on_cpu),
        patch.object(
            mla_v1, "wait_for_kv_layer_from_connector", side_effect=lambda name: order.append(("load", name))
        ) as wait_load,
    ):
        decode, prefill = impl.mla_preprocess_prolog_v3(hidden, (nope, rope), metadata)

    wait_load.assert_called_once_with(impl.layer_name)
    if layerwise:
        assert order == [("load", impl.layer_name), ("broadcast", impl.layer_name)] + [("prolog", impl.layer_name)] * (
            1 + bool(num_decode)
        )
    assert mock_prolog.call_count == 1 + bool(num_decode)
    mock_legacy.assert_not_called()
    assert (decode is not None) == bool(num_decode)
    assert prefill is not None
    assert prefill.q_nope.shape == (num_prefill, impl.num_heads, impl.qk_nope_head_dim)
    assert prefill.q_pe.shape == (num_prefill, impl.num_heads, ROPE_DIM)
    assert prefill.k_pe.shape == (num_prefill, impl.num_heads, ROPE_DIM)
    assert torch.all(prefill.k_pe == 2.0)
    impl.rope_single.assert_called_once()
    rope_input, rope_cos, rope_sin = impl.rope_single.call_args.args
    assert rope_input.shape[0] == num_prefill
    torch.testing.assert_close(rope_cos, original_cos[:num_prefill])
    torch.testing.assert_close(rope_sin, original_sin[:num_prefill])
    prefill_kwargs = mock_prolog.call_args_list[-1].kwargs
    assert prefill_kwargs["token_x"].shape[0] == num_prefill
    torch.testing.assert_close(prefill_kwargs["rope_cos"], original_cos[:num_prefill].reshape(num_prefill, ROPE_DIM))
    torch.testing.assert_close(prefill_kwargs["rope_sin"], original_sin[:num_prefill].reshape(num_prefill, ROPE_DIM))
    assert metadata.prefill.cos is prefill_cos and metadata.prefill.sin is prefill_sin
    torch.testing.assert_close(metadata.prefill.cos, original_cos)
    torch.testing.assert_close(metadata.prefill.sin, original_sin)


@pytest.mark.parametrize(
    (
        "use_dcp",
        "has_dcp_buffers",
        "use_pcp",
        "is_pcp_decode_sharded",
        "requires_current_kv",
        "expects_prolog",
    ),
    [
        (False, False, False, False, False, True),
        (True, True, False, False, False, True),
        (True, True, False, False, True, True),
        (True, False, False, False, False, False),
        (False, False, False, False, True, False),
        (False, False, True, False, False, False),
        (False, False, False, True, False, False),
    ],
)
def test_forward_routes_strided_cache_with_runtime_exclusions(
    use_dcp,
    has_dcp_buffers,
    use_pcp,
    is_pcp_decode_sharded,
    requires_current_kv,
    expects_prolog,
):
    impl = _make_impl()
    impl.use_output_gate = False
    impl.enable_mlapo = False
    impl.use_dcp = use_dcp
    if has_dcp_buffers:
        impl._dcp_current_kv_buffers = (
            torch.empty(1, BLOCK_SIZE, 1, NOPE_DIM),
            torch.empty(1, BLOCK_SIZE, 1, ROPE_DIM),
            torch.arange(BLOCK_SIZE),
        )
    impl.use_pcp = use_pcp
    impl.is_pcp_decode_sharded = is_pcp_decode_sharded
    impl._decode_requires_current_kv = MagicMock(return_value=requires_current_kv)
    impl._cache_requires_prolog_v3_writer = MagicMock(return_value=True)
    impl.mla_preprocess_prolog_v3 = MagicMock(return_value=(None, None))
    impl._mla_preprocess = MagicMock(return_value=(None, None, None))
    impl.o_proj = MagicMock(side_effect=lambda tensor, **_kwargs: (tensor,))

    hidden = torch.zeros(3, 128)
    output = torch.empty(3, impl.num_heads * impl.v_head_dim)
    cache = _component_major_cache()
    metadata = SimpleNamespace(
        external_flashmla=None,
        num_actual_tokens=3,
        num_decodes=1,
        num_prefills=2,
        num_decode_tokens=1,
    )

    with (
        patch.object(mla_v1, "_EXTRA_CTX", SimpleNamespace(num_tokens=3)),
        patch.object(mla_v1, "maybe_save_kv_layer_to_connector"),
    ):
        assert impl.forward("layer", hidden, cache, metadata, output) is output

    if use_pcp or is_pcp_decode_sharded:
        impl._cache_requires_prolog_v3_writer.assert_not_called()
    else:
        impl._cache_requires_prolog_v3_writer.assert_called_once_with(cache)
    if expects_prolog:
        impl.mla_preprocess_prolog_v3.assert_called_once_with(hidden, cache, metadata)
        impl._mla_preprocess.assert_not_called()
    else:
        impl.mla_preprocess_prolog_v3.assert_not_called()
        impl._mla_preprocess.assert_called_once()


def test_forward_falls_back_when_dcp_current_buffer_is_too_small():
    impl = _make_impl()
    impl.use_output_gate = False
    impl.enable_mlapo = False
    impl.use_dcp = True
    impl.use_pcp = False
    impl.is_pcp_decode_sharded = False
    impl._dcp_current_kv_buffers = (
        torch.empty(1, 1, 1, NOPE_DIM),
        torch.empty(1, 1, 1, ROPE_DIM),
        torch.arange(1),
    )
    impl._decode_requires_current_kv = MagicMock(return_value=True)
    impl._cache_requires_prolog_v3_writer = MagicMock(return_value=True)
    impl.mla_preprocess_prolog_v3 = MagicMock(return_value=(None, None))
    impl._mla_preprocess = MagicMock(return_value=(None, None, None))
    impl.o_proj = MagicMock(side_effect=lambda tensor, **_kwargs: (tensor,))

    hidden = torch.zeros(2, 128)
    output = torch.empty(2, impl.num_heads * impl.v_head_dim)
    metadata = SimpleNamespace(
        external_flashmla=None,
        num_actual_tokens=2,
        num_decodes=2,
        num_prefills=0,
        num_decode_tokens=2,
    )

    with (
        patch.object(mla_v1, "_EXTRA_CTX", SimpleNamespace(num_tokens=2)),
        patch.object(mla_v1, "maybe_save_kv_layer_to_connector"),
    ):
        assert impl.forward("layer", hidden, _component_major_cache(), metadata, output) is output

    impl.mla_preprocess_prolog_v3.assert_not_called()
    impl._mla_preprocess.assert_called_once()


def test_forward_falls_back_when_dcp_prefill_current_buffer_is_too_small():
    impl = _make_impl()
    impl.use_output_gate = False
    impl.enable_mlapo = False
    impl.use_dcp = True
    impl.use_pcp = False
    impl.is_pcp_decode_sharded = False
    impl._dcp_current_kv_buffers = (
        torch.empty(1, 1, 1, NOPE_DIM),
        torch.empty(1, 1, 1, ROPE_DIM),
        torch.arange(1),
    )
    impl._dcp_prefill_current_kv_buffers = (
        torch.empty(1, 1, 1, NOPE_DIM),
        torch.empty(1, 1, 1, ROPE_DIM),
        torch.arange(1),
    )
    impl._decode_requires_current_kv = MagicMock(return_value=True)
    impl._prefill_requires_current_kv = MagicMock(return_value=True)
    impl._cache_requires_prolog_v3_writer = MagicMock(return_value=True)
    impl.mla_preprocess_prolog_v3 = MagicMock(return_value=(None, None))
    impl._mla_preprocess = MagicMock(return_value=(None, None, None))
    impl.o_proj = MagicMock(side_effect=lambda tensor, **_kwargs: (tensor,))

    hidden = torch.zeros(2, 128)
    output = torch.empty(2, impl.num_heads * impl.v_head_dim)
    metadata = SimpleNamespace(
        num_actual_tokens=2,
        num_decodes=0,
        num_prefills=1,
        num_decode_tokens=0,
    )

    with (
        patch.object(mla_v1, "_EXTRA_CTX", SimpleNamespace(num_tokens=2)),
        patch.object(mla_v1, "maybe_save_kv_layer_to_connector"),
    ):
        assert impl.forward("layer", hidden, _component_major_cache(), metadata, output) is output

    impl.mla_preprocess_prolog_v3.assert_not_called()
    impl._mla_preprocess.assert_called_once()


def test_mla_preprocess_prolog_v3_preserves_dcp_prefill_current_kv():
    impl = _make_impl()
    dcp_impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    dcp_impl.__dict__.update(impl.__dict__)
    impl = dcp_impl
    impl.use_dcp = True
    impl.speculative_config = None
    num_prefill_tokens = 4
    current_nope_cache = torch.zeros(1, BLOCK_SIZE, 1, NOPE_DIM)
    current_pe_cache = torch.zeros(1, BLOCK_SIZE, 1, ROPE_DIM)
    current_indices = torch.arange(BLOCK_SIZE)
    impl._dcp_current_kv_buffers = (
        torch.empty(1, BLOCK_SIZE, 1, NOPE_DIM),
        torch.empty(1, BLOCK_SIZE, 1, ROPE_DIM),
        torch.arange(BLOCK_SIZE),
    )
    impl._dcp_prefill_current_kv_buffers = (current_nope_cache, current_pe_cache, current_indices)
    impl._prepare_prolog_v3_weights = lambda: impl._prolog_v3_weights

    qkv_lora = torch.zeros(num_prefill_tokens, impl.q_lora_rank + FUSED_DIM)
    impl.fused_qkv_a_proj = MagicMock(return_value=(qkv_lora,))
    impl.q_a_layernorm = MagicMock(side_effect=lambda tensor: tensor)
    impl.q_proj = MagicMock(
        side_effect=lambda tensor: (torch.zeros(tensor.shape[0], impl.num_heads * (impl.qk_nope_head_dim + ROPE_DIM)),)
    )
    impl.rope_single = MagicMock(side_effect=lambda tensor, _cos, _sin: tensor)
    impl.kv_b_proj = MagicMock(
        side_effect=lambda tensor: (
            torch.zeros(tensor.shape[0], impl.num_heads * (impl.qk_nope_head_dim + impl.v_head_dim)),
        )
    )

    nope, rope = _component_major_cache()
    hidden = torch.randn(num_prefill_tokens, 128)
    # Slots -1 are real current rows owned by another DCP rank, not padding.
    prefill_slots = torch.tensor([-1, BLOCK_SIZE, -1, BLOCK_SIZE + 1])
    metadata = SimpleNamespace(
        external_flashmla=None,
        causal=True,
        decode=None,
        num_decode_tokens=0,
        num_actual_tokens=num_prefill_tokens,
        slot_mapping=prefill_slots,
        prefill=SimpleNamespace(
            cos=torch.randn(num_prefill_tokens, ROPE_DIM),
            sin=torch.randn(num_prefill_tokens, ROPE_DIM),
        ),
    )

    expected_nope = torch.arange(num_prefill_tokens, dtype=torch.float32) + 3.0
    expected_pe = torch.arange(num_prefill_tokens, dtype=torch.float32) + 4.0

    def fake_prolog(**kwargs):
        kwargs["kv_cache"][0, :num_prefill_tokens, 0, 0] = expected_nope
        kwargs["kr_cache"][0, :num_prefill_tokens, 0, 0] = expected_pe
        return (
            torch.zeros(num_prefill_tokens, impl.num_heads * NOPE_DIM),
            torch.zeros(num_prefill_tokens, impl.num_heads * ROPE_DIM),
            None,
            None,
            None,
        )

    with (
        patch(
            "vllm_ascend.attention.context_parallel.mla_cp._EXTRA_CTX",
            SimpleNamespace(is_draft_model=False, is_draft_model_prefill=False),
        ),
        patch("torch_npu.npu_mla_prolog_v3", side_effect=fake_prolog) as mock_prolog,
        patch("torch_npu.npu_kv_rmsnorm_rope_cache") as mock_legacy,
        patch.object(mla_v1.DeviceOperator, "reshape_and_cache") as mock_scatter,
    ):
        decode, prefill = impl.mla_preprocess_prolog_v3(hidden, (nope, rope), metadata)

    assert decode is None
    assert prefill is not None
    mock_legacy.assert_not_called()

    prolog_kwargs = mock_prolog.call_args.kwargs
    assert prolog_kwargs["kv_cache"].untyped_storage() is current_nope_cache.untyped_storage()
    assert prolog_kwargs["kr_cache"].untyped_storage() is current_pe_cache.untyped_storage()
    assert torch.equal(prolog_kwargs["cache_index"], current_indices[:num_prefill_tokens])

    scatter_kwargs = mock_scatter.call_args.kwargs
    assert scatter_kwargs["key_cache"] is nope
    assert scatter_kwargs["value_cache"] is rope
    assert torch.equal(scatter_kwargs["slot_mapping"], prefill_slots)
    assert scatter_kwargs["key"].untyped_storage() is current_nope_cache.untyped_storage()
    assert scatter_kwargs["value"].untyped_storage() is current_pe_cache.untyped_storage()

    nope_passed_to_kv_b = impl.kv_b_proj.call_args.args[0]
    assert torch.equal(nope_passed_to_kv_b[:, 0], expected_nope)
    assert torch.equal(prefill.k_pe[:, 0, 0], expected_pe)


def test_mla_preprocess_prolog_v3_keeps_mixed_dcp_current_kv_disjoint():
    impl = _make_impl()
    dcp_impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    dcp_impl.__dict__.update(impl.__dict__)
    impl = dcp_impl
    impl.use_dcp = True
    impl.speculative_config = object()
    num_decode_tokens = 2
    num_prefill_tokens = 4
    decode_nope_cache = torch.zeros(1, BLOCK_SIZE, 1, NOPE_DIM)
    decode_pe_cache = torch.zeros(1, BLOCK_SIZE, 1, ROPE_DIM)
    prefill_nope_cache = torch.zeros(1, BLOCK_SIZE, 1, NOPE_DIM)
    prefill_pe_cache = torch.zeros(1, BLOCK_SIZE, 1, ROPE_DIM)
    current_indices = torch.arange(BLOCK_SIZE)
    impl._dcp_current_kv_buffers = (decode_nope_cache, decode_pe_cache, current_indices)
    impl._dcp_prefill_current_kv_buffers = (prefill_nope_cache, prefill_pe_cache, current_indices)
    impl._prepare_prolog_v3_weights = lambda: impl._prolog_v3_weights
    impl.reorg_decode_q = MagicMock(side_effect=lambda q_nope, q_pe: (q_nope, q_pe))

    total_tokens = num_decode_tokens + num_prefill_tokens
    qkv_lora = torch.zeros(total_tokens, impl.q_lora_rank + FUSED_DIM)
    impl.fused_qkv_a_proj = MagicMock(return_value=(qkv_lora,))
    impl.q_a_layernorm = MagicMock(side_effect=lambda tensor: tensor)
    impl.q_proj = MagicMock(
        side_effect=lambda tensor: (torch.zeros(tensor.shape[0], impl.num_heads * (impl.qk_nope_head_dim + ROPE_DIM)),)
    )
    impl.rope_single = MagicMock(side_effect=lambda tensor, _cos, _sin: tensor)
    impl.kv_b_proj = MagicMock(
        side_effect=lambda tensor: (
            torch.zeros(tensor.shape[0], impl.num_heads * (impl.qk_nope_head_dim + impl.v_head_dim)),
        )
    )

    nope, rope = _component_major_cache()
    hidden = torch.randn(total_tokens, 128)
    metadata = SimpleNamespace(
        external_flashmla=None,
        causal=True,
        decode=SimpleNamespace(
            cos=torch.randn(num_decode_tokens, ROPE_DIM),
            sin=torch.randn(num_decode_tokens, ROPE_DIM),
            actual_seq_lengths_q=[2, 2],
        ),
        prefill=SimpleNamespace(
            cos=torch.randn(num_prefill_tokens, ROPE_DIM),
            sin=torch.randn(num_prefill_tokens, ROPE_DIM),
        ),
        num_decode_tokens=num_decode_tokens,
        num_actual_tokens=total_tokens,
        slot_mapping=torch.tensor([10, 11, -1, BLOCK_SIZE, -1, BLOCK_SIZE + 1]),
    )

    def fake_prolog(**kwargs):
        is_decode = kwargs["kv_cache"].untyped_storage() is decode_nope_cache.untyped_storage()
        kwargs["kv_cache"].fill_(3.0 if is_decode else 5.0)
        kwargs["kr_cache"].fill_(4.0 if is_decode else 6.0)
        return (
            torch.zeros(kwargs["token_x"].shape[0], impl.num_heads * NOPE_DIM),
            torch.zeros(kwargs["token_x"].shape[0], impl.num_heads * ROPE_DIM),
            None,
            None,
            None,
        )

    with (
        patch(
            "vllm_ascend.attention.context_parallel.mla_cp._EXTRA_CTX",
            SimpleNamespace(is_draft_model=False, is_draft_model_prefill=False),
        ),
        patch.object(
            mla_v1,
            "_EXTRA_CTX",
            SimpleNamespace(is_draft_model=False, is_draft_model_prefill=False),
        ),
        patch("torch_npu.npu_mla_prolog_v3", side_effect=fake_prolog),
        patch("torch_npu.npu_kv_rmsnorm_rope_cache") as mock_legacy,
        patch.object(mla_v1.DeviceOperator, "reshape_and_cache") as mock_scatter,
    ):
        decode, prefill = impl.mla_preprocess_prolog_v3(hidden, (nope, rope), metadata)

    mock_legacy.assert_not_called()
    assert decode is not None
    assert prefill is not None
    assert decode.current_k_nope is not None
    assert decode.current_k_pe is not None
    assert torch.all(decode.current_k_nope == 3.0)
    assert torch.all(decode.current_k_pe == 4.0)
    assert torch.all(prefill.k_pe == 6.0)
    assert len(mock_scatter.call_args_list) == 2
    assert mock_scatter.call_args_list[0].kwargs["key"].untyped_storage() is decode_nope_cache.untyped_storage()
    assert mock_scatter.call_args_list[1].kwargs["key"].untyped_storage() is prefill_nope_cache.untyped_storage()


def test_mla_preprocess_prolog_v3_supports_dcp_current_kv_split(monkeypatch):
    impl = _make_impl()
    num_decode_tokens = 1
    current_nope_cache = torch.zeros(1, BLOCK_SIZE, 1, NOPE_DIM)
    current_pe_cache = torch.zeros(1, BLOCK_SIZE, 1, ROPE_DIM)
    current_indices = torch.arange(BLOCK_SIZE)
    impl._dcp_current_kv_buffers = (current_nope_cache, current_pe_cache, current_indices)
    impl._decode_requires_current_kv = MagicMock(return_value=True)
    impl._prepare_prolog_v3_weights = lambda: impl._prolog_v3_weights
    impl.reorg_decode_q = MagicMock(side_effect=lambda q_nope, q_pe: (q_nope, q_pe))

    nope, rope = _component_major_cache()
    hidden = torch.randn(num_decode_tokens, 128)
    metadata = SimpleNamespace(
        external_flashmla=None,
        num_decode_tokens=num_decode_tokens,
        num_actual_tokens=num_decode_tokens,
        slot_mapping=torch.tensor([10]),
        decode=SimpleNamespace(
            cos=torch.randn(num_decode_tokens, ROPE_DIM),
            sin=torch.randn(num_decode_tokens, ROPE_DIM),
        ),
    )

    def fake_prolog(**kwargs):
        kwargs["kv_cache"].fill_(3.0)
        kwargs["kr_cache"].fill_(4.0)
        return (
            torch.zeros(num_decode_tokens, impl.num_heads * NOPE_DIM),
            torch.zeros(num_decode_tokens, impl.num_heads * ROPE_DIM),
            None,
            None,
            None,
        )

    with (
        patch("torch_npu.npu_mla_prolog_v3", side_effect=fake_prolog) as mock_prolog,
        patch("torch_npu.npu_kv_rmsnorm_rope_cache") as mock_legacy,
        patch.object(mla_v1.DeviceOperator, "reshape_and_cache") as mock_scatter,
    ):
        decode, prefill = impl.mla_preprocess_prolog_v3(hidden, (nope, rope), metadata)

    assert prefill is None
    prolog_kwargs = mock_prolog.call_args.kwargs
    assert prolog_kwargs["kv_cache"].untyped_storage() is current_nope_cache.untyped_storage()
    assert prolog_kwargs["kr_cache"].untyped_storage() is current_pe_cache.untyped_storage()
    assert torch.equal(prolog_kwargs["cache_index"], current_indices[:num_decode_tokens])
    mock_legacy.assert_not_called()
    impl.reorg_decode_q.assert_called_once()

    assert decode is not None
    assert decode.current_k_nope is not None
    assert decode.current_k_pe is not None
    assert torch.all(decode.current_k_nope == 3.0)
    assert torch.all(decode.current_k_pe == 4.0)
    assert mock_scatter.call_args.kwargs["key_cache"] is nope
    assert mock_scatter.call_args.kwargs["value_cache"] is rope
    assert torch.equal(mock_scatter.call_args.kwargs["slot_mapping"], torch.tensor([10]))


def test_mla_preprocess_prolog_v3_keeps_prefill_query_unquantized_for_fa_quant():
    impl = _make_impl()
    total_tokens = 3
    qkv_lora = torch.zeros(total_tokens, impl.q_lora_rank + FUSED_DIM)
    impl.fused_qkv_a_proj = MagicMock(return_value=(qkv_lora,))
    impl.q_a_layernorm = MagicMock(side_effect=lambda tensor: tensor)
    impl.q_proj = MagicMock(
        side_effect=lambda tensor: (torch.zeros(tensor.shape[0], impl.num_heads * (impl.qk_nope_head_dim + ROPE_DIM)),)
    )
    impl.rope_single = MagicMock(side_effect=lambda tensor, _cos, _sin: tensor)
    impl.fa_quant_layer = True
    impl.support_fp8_attention = True
    impl.quant_kscale = torch.tensor([[2.0]])
    impl.fak_descale_reciprocal = torch.tensor(4.0)
    impl.fak_descale_float = torch.tensor(0.25)
    nope, rope = _token_fused_cache()

    num_decode = 1
    num_prefill = 2
    hidden = torch.randn(num_decode + num_prefill, 128)
    metadata = SimpleNamespace(
        external_flashmla=None,
        num_decode_tokens=num_decode,
        num_actual_tokens=num_decode + num_prefill,
        slot_mapping=torch.tensor([0, 128, 129]),
        decode=SimpleNamespace(
            cos=torch.randn(num_decode, ROPE_DIM),
            sin=torch.randn(num_decode, ROPE_DIM),
        ),
        prefill=SimpleNamespace(
            cos=torch.randn(num_prefill, ROPE_DIM),
            sin=torch.randn(num_prefill, ROPE_DIM),
        ),
    )
    impl.kv_b_proj.return_value = (
        torch.zeros(num_prefill, impl.num_heads * (impl.qk_nope_head_dim + impl.v_head_dim)),
    )
    impl._prepare_prolog_v3_weights = lambda: impl._prolog_v3_weights

    def fake_prolog(**kwargs):
        tokens = kwargs["token_x"].shape[0]
        return (
            torch.zeros(tokens, impl.num_heads * NOPE_DIM),
            torch.zeros(tokens, impl.num_heads * ROPE_DIM),
            torch.ones(tokens, impl.num_heads),
            None,
            None,
        )

    with (
        patch("torch_npu.npu_mla_prolog_v3", side_effect=fake_prolog) as mock_prolog,
        patch.object(mla_v1, "load_mla_cache_rows_by_slots", side_effect=_load_cache_rows_on_cpu),
    ):
        impl.mla_preprocess_prolog_v3(hidden, (nope, rope), metadata)

    assert mock_prolog.call_count == 2
    decode_kwargs = mock_prolog.call_args_list[0].kwargs
    prefill_kwargs = mock_prolog.call_args_list[1].kwargs
    assert decode_kwargs["query_quant_mode"] == 1
    assert prefill_kwargs["query_quant_mode"] == 0
    assert decode_kwargs["kv_cache_quant_mode"] == prefill_kwargs["kv_cache_quant_mode"] == 1
    assert decode_kwargs["cache_mode"] == prefill_kwargs["cache_mode"] == "PA_BSND"
    assert decode_kwargs["tile_size"] == prefill_kwargs["tile_size"] == BLOCK_SIZE
    kv_b_proj_input = impl.kv_b_proj.call_args.args[0]
    assert kv_b_proj_input.dtype == nope.dtype
    assert torch.equal(decode_kwargs["quant_scale_ckv"], impl.fak_descale_reciprocal)


def _make_writer_impl(*, is_hybrid=False):
    impl = _make_impl()
    impl.is_draft_model = False
    impl.use_pcp = False
    impl.use_dcp = False
    impl.is_pcp_decode_sharded = False
    impl.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(is_hybrid=is_hybrid),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=257),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[128, 384]),
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE, enable_extensible_kv_cache=False),
    )
    impl.kv_a_layernorm = SimpleNamespace(weight=torch.ones(NOPE_DIM), variance_epsilon=1e-6)
    impl._strided_kv_workspace = None
    return impl


def _make_wide_draft_impl():
    impl = _make_writer_impl()
    impl.fused_qkv_a_proj = SimpleNamespace(input_size=14336, weight=torch.empty(1))
    impl.support_fp8_attention = impl.is_draft_model = True
    return impl


def _make_direct_q_impl(*, is_hybrid=True):
    # Ling 3.0 projects Q and KV separately.
    impl = _make_writer_impl(is_hybrid=is_hybrid)
    impl.q_lora_rank = impl.fused_qkv_a_proj = impl.q_a_layernorm = None
    return impl


@pytest.mark.parametrize(
    "attribute,value",
    [("is_hybrid", False), ("use_pcp", True), ("use_dcp", True), ("dtype", torch.float16), ("use_mla_rope", False)],
)
def test_hybrid_workspace_exclusions(attribute, value):
    impl = _make_direct_q_impl()
    target = impl.vllm_config.model_config if attribute == "is_hybrid" else impl
    setattr(target, attribute, value)
    impl._prepare_strided_kv_workspace()
    assert impl._strided_kv_workspace is None


def test_mistral_dspark_workspace_preserves_flashmla_writer_checks():
    impl = _make_direct_q_impl(is_hybrid=False)
    impl._flashmla_strided_kv_writer = True
    impl.W_UV = torch.empty(1, dtype=impl.dtype)
    impl._prepare_strided_kv_workspace()
    assert not impl.supports_strided_mla_writer()
    cache = torch.empty(2, BLOCK_SIZE, 1, FUSED_DIM, dtype=impl.dtype).split([NOPE_DIM, ROPE_DIM], dim=-1)
    slots = torch.arange(2)
    assert impl._should_use_strided_kv_writer(cache, slots, 2)
    assert not impl._should_use_strided_kv_writer(cache, slots, 2, allow_flashmla=False)


@pytest.mark.parametrize("input_size", [7168, 8192, 14336, None])
def test_prolog_writer_checks_projection_input_instead_of_model_hidden_size(input_size):
    impl = _make_wide_draft_impl()
    impl.fused_qkv_a_proj.input_size = input_size
    assert impl.supports_prolog_v3_writer() is (input_size in (7168, 8192))


@pytest.mark.parametrize("excluded", ["use_pcp", "use_dcp", "fa_quant_layer"])
def test_wide_draft_adapter_preserves_existing_exclusions(excluded):
    impl = _make_wide_draft_impl()
    setattr(impl, excluded, True)
    impl._prepare_strided_kv_workspace()
    assert not impl.supports_strided_mla_writer()
    assert impl._strided_kv_workspace is None


@pytest.mark.parametrize(
    "attribute,value", [("support_fp8_attention", False), ("is_draft_model", False), ("dtype", torch.float16)]
)
def test_wide_draft_adapter_does_not_expand_hardware_or_dtype_support(attribute, value):
    impl = _make_wide_draft_impl()
    setattr(impl, attribute, value)
    impl._prepare_strided_kv_workspace()
    assert not impl.supports_strided_mla_writer()
    assert impl._strided_kv_workspace is None


def test_wide_draft_workspace_is_bounded_prepared_and_stable_across_reload():
    impl = _make_wide_draft_impl()
    assert not impl.supports_strided_mla_writer()
    impl._prepare_strided_kv_workspace()
    assert impl.supports_strided_mla_writer()
    workspace = impl._strided_kv_workspace
    assert workspace is not None
    assert workspace[0].shape == (3, BLOCK_SIZE, 1, NOPE_DIM)
    assert workspace[1].shape == (3, BLOCK_SIZE, 1, ROPE_DIM)
    assert torch.equal(workspace[2], torch.arange(384))
    assert sum(t.numel() * t.element_size() for t in workspace) == 384 * (FUSED_DIM * 2 + 8)
    impl._prepare_strided_kv_workspace()
    assert impl._strided_kv_workspace is workspace


@pytest.mark.parametrize("make_impl", [_make_wide_draft_impl, _make_direct_q_impl])
def test_weight_loading_prepares_workspace_without_prolog_weights(make_impl):
    impl = make_impl()
    impl.enable_mlapo = False
    impl._prolog_v3_weights = None
    impl.kv_b_proj = SimpleNamespace(
        quant_method=mla_v1.UnquantizedLinearMethod(),
        weight=torch.empty(impl.num_heads * (impl.qk_nope_head_dim + impl.v_head_dim), NOPE_DIM),
    )
    with (
        patch("torch_npu.npu_format_cast", side_effect=lambda tensor, _format: tensor),
        patch.object(mla_v1, "maybe_trans_nz", side_effect=lambda tensor: tensor),
        patch.object(impl, "_prepare_prolog_v3_weights") as prepare_prolog,
    ):
        impl.process_weights_after_loading(torch.bfloat16)
        assert impl.supports_strided_mla_writer()
        workspace = impl._strided_kv_workspace
        impl.process_weights_after_loading(torch.bfloat16)
        assert impl._strided_kv_workspace is workspace
        prepare_prolog.assert_not_called()
    assert impl._prolog_v3_weights is None


@pytest.mark.parametrize(
    "make_impl,cache_factory",
    [
        (_make_wide_draft_impl, _component_major_cache),
        (_make_wide_draft_impl, _token_fused_cache),
        (_make_direct_q_impl, _component_major_cache),
    ],
)
@pytest.mark.parametrize("prefill", [False, True])
def test_strided_adapter_writes_original_storage_and_skips_padding(cache_factory, prefill, make_impl):
    impl = make_impl()
    impl._prepare_strided_kv_workspace()
    cache = cache_factory()
    base = torch.empty(0, dtype=cache[0].dtype).set_(
        cache[0].untyped_storage(), 0, (cache[0].untyped_storage().nbytes() // cache[0].element_size(),), (1,)
    )
    expected = base.clone()
    slots = torch.tensor([0, BLOCK_SIZE - 1, BLOCK_SIZE, -1])
    kv = torch.randn(4, FUSED_DIM, dtype=torch.bfloat16)
    cos, sin = torch.randn(4, ROPE_DIM), torch.randn(4, ROPE_DIM)
    normalized = kv[:, :NOPE_DIM].float()
    normalized = normalized * torch.rsqrt(normalized.square().mean(-1, keepdim=True) + 1e-6)
    normalized = normalized.to(kv.dtype).unsqueeze(1)
    raw_rope = kv[:, NOPE_DIM:].float()
    rotated = torch.stack((-raw_rope[:, 1::2], raw_rope[:, ::2]), dim=-1).flatten(1)
    rotated = (raw_rope * cos + rotated * sin).to(kv.dtype).unsqueeze(1)
    for component, values in zip(cache, (normalized, rotated)):
        target = expected.as_strided(component.shape, component.stride(), component.storage_offset())
        for token, slot in enumerate(slots.tolist()):
            if slot >= 0:
                target[slot // BLOCK_SIZE, slot % BLOCK_SIZE] = values[token]

    def normalize_into_temporary(_kv, _gamma, _cos, _sin, indices, rope, nope, **kwargs):
        torch.testing.assert_close((_kv.view_as(kv), _cos, _sin), (kv, cos, sin))
        assert rope.is_contiguous() and nope.is_contiguous()
        assert rope.untyped_storage() is not cache[0].untyped_storage()
        assert nope.untyped_storage() is not cache[0].untyped_storage()
        assert torch.equal(indices, torch.arange(4))
        assert kwargs["is_output_kv"] is False
        assert kwargs["cache_mode"] == "PA"
        nope.flatten(0, 1)[:4].copy_(normalized)
        rope.flatten(0, 1)[:4].copy_(rotated)

    def scatter(**kwargs):
        assert kwargs["key_cache"] is cache[0]
        assert kwargs["value_cache"] is cache[1]
        for token, slot in enumerate(kwargs["slot_mapping"].tolist()):
            if slot >= 0:
                kwargs["key_cache"][slot // BLOCK_SIZE, slot % BLOCK_SIZE] = kwargs["key"][token]
                kwargs["value_cache"][slot // BLOCK_SIZE, slot % BLOCK_SIZE] = kwargs["value"][token]

    with (
        patch("torch_npu.npu_kv_rmsnorm_rope_cache", side_effect=normalize_into_temporary),
        patch("torch_npu.npu_mla_prolog_v3") as prolog,
        patch.object(mla_v1.DeviceOperator, "reshape_and_cache", side_effect=scatter),
    ):
        if prefill:
            rope, nope = impl.exec_kv_prefill(kv, cos, sin, cache, slots)
        else:
            history_rope, history_nope, rope, nope = impl.exec_kv_decode(
                kv, cos, sin, cache, slots, return_current_kv=True
            )
            assert history_nope is cache[0] and history_rope is cache[1]
        prolog.assert_not_called()
    torch.testing.assert_close(nope, normalized)
    torch.testing.assert_close(rope, rotated)
    torch.testing.assert_close(base, expected)


def test_wide_draft_workspace_never_grows_during_forward():
    impl = _make_wide_draft_impl()
    cache = _token_fused_cache()
    with pytest.raises(RuntimeError, match="prepared before KV cache sizing"):
        impl._exec_strided_kv_writer(torch.empty(1, FUSED_DIM), None, None, cache, torch.tensor([0]))
    impl._prepare_strided_kv_workspace()
    workspace = impl._strided_kv_workspace
    with pytest.raises(RuntimeError, match="exceeds the profiled workspace"):
        impl._exec_strided_kv_writer(torch.empty(385, FUSED_DIM), None, None, cache, torch.arange(385))
    with (
        patch("torch_npu.npu_kv_rmsnorm_rope_cache") as writer,
        patch.object(mla_v1.DeviceOperator, "reshape_and_cache") as scatter,
    ):
        rope, nope = impl._exec_strided_kv_writer(torch.empty(0, FUSED_DIM), None, None, cache, torch.empty(0))
        assert rope.shape == (0, 1, ROPE_DIM) and nope.shape == (0, 1, NOPE_DIM)
        writer.assert_not_called()
        scatter.assert_not_called()
    assert impl._strided_kv_workspace is workspace


def test_wide_draft_forward_uses_regular_projection_for_fused_cache():
    impl = _make_wide_draft_impl()
    impl._prepare_strided_kv_workspace()
    impl.use_output_gate = False
    impl.enable_mlapo = True  # The adapter must take priority even over the older decode fusion.
    impl.mla_preprocess_prolog_v3 = MagicMock(return_value=(None, None))
    impl.mla_preprocess_only_decode = MagicMock(return_value=(None, None))
    impl._mla_preprocess = MagicMock(return_value=(None, None, None))
    impl.o_proj = MagicMock(side_effect=lambda tensor, **_kwargs: (tensor,))
    hidden = torch.zeros(1, 14336)
    output = torch.empty(1, impl.num_heads * impl.v_head_dim)
    cache = torch.zeros(2, BLOCK_SIZE, 1, FUSED_DIM)
    metadata = SimpleNamespace(num_actual_tokens=1, num_decodes=1, num_prefills=0, num_decode_tokens=1)
    with (
        patch.object(mla_v1, "_EXTRA_CTX", SimpleNamespace(num_tokens=1)),
        patch.object(mla_v1, "maybe_save_kv_layer_to_connector"),
    ):
        assert impl.forward("layer", hidden, cache, metadata, output) is output
    impl._mla_preprocess.assert_called_once()
    impl.mla_preprocess_prolog_v3.assert_not_called()
    impl.mla_preprocess_only_decode.assert_not_called()


def test_dense_writer_prepares_weights_with_sparse_target(monkeypatch):
    impl = _make_post_load_impl(monkeypatch)
    impl.vllm_config.parallel_config.decode_context_parallel_size = 1
    impl.vllm_config.model_config.hf_text_config.index_topk = 2048
    impl.use_flashmla = True
    impl._flashmla_writer_buffers = None
    assert enable_sfa(impl.vllm_config)

    impl.process_weights_after_loading(torch.bfloat16)

    assert impl._prolog_v3_weights is not None


def test_fia_draft_skips_unused_prolog_weights_with_sparse_target(monkeypatch):
    impl = _make_post_load_impl(monkeypatch)
    config = impl.vllm_config
    config.model_config.hf_text_config.index_topk = 2048
    config.parallel_config.decode_context_parallel_size = 1
    assert enable_sfa(config)
    assert not impl.use_flashmla and not impl.enable_mlapo
    cache = (torch.empty(2, BLOCK_SIZE, 1, 4), torch.empty(2, BLOCK_SIZE, 1, 2))
    assert not impl._cache_requires_prolog_v3_writer(cache)

    impl.process_weights_after_loading(torch.bfloat16)

    assert impl._prolog_v3_weights is None
