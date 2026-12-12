# SPDX-License-Identifier: Apache-2.0
"""Qwen QSA owner, model-local cache routing and mixed prefill/decode on CPU."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.qwen4_exp import c8_formats, qsa, union_layout
from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan, prepare_qsa_union_batches
from vllm_ascend.models.qwen4_exp.cache_config import QSAMXFP4Spec
from vllm_ascend.models.qwen4_exp.model import AscendQwen4ExpForCausalLM, AscendQwen4ExpModel
from vllm_ascend.models.qwen4_exp.mtp import (
    AscendQwen4ExpMTP,
    AscendQwen4ExpMultiTokenPredictor,
    _remap_modelslim_mtp_layer_ids,
)
from vllm_ascend.ops.triton.qwen4_exp.union_cache import compact_current_destinations
from vllm_ascend.quantization.configs import modelslim_config
from vllm_ascend.quantization.methods.kv_cache import mxfp_c8


def _bare_module(cls):
    module = cls.__new__(cls)
    nn.Module.__init__(module)
    return module


@pytest.fixture
def c4_config(monkeypatch):
    def construct(owner, *, vllm_config, config, **kwargs):
        nn.Module.__init__(owner)
        if not vllm_config.cache_config.kv_cache_dtype_skip_layers:
            assert vllm_config.cache_config.cache_dtype == "auto"
        owner.head_dim, owner.num_kv_heads = config.head_dim, config.num_key_value_heads
        owner.kv_cache_dtype = "auto"
        owner.impl = SimpleNamespace()
        owner.indexer = _bare_module(qsa.AscendQSAIndexer)
        owner.indexer.index_head_dim = 128
        owner.indexer.raw_key_cache = SimpleNamespace()
        owner.indexer.compressed_key_cache = SimpleNamespace()

    monkeypatch.setattr(c8_formats, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(qsa, "share_topk_buffer", lambda owner: None)
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", construct)
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="mxfp4", kv_cache_dtype_skip_layers=[], block_size=128),
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_text_config=SimpleNamespace(model_type="qwen4_exp_text")),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=None,
    )


@pytest.mark.parametrize("prefix", ["model.layers.3.self_attn", "mtp.layers.48.self_attn"])
def test_c4_owner_uses_packed_indexer_and_calibrated_v_scale(monkeypatch, c4_config, prefix):
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "process_weights_after_loading", lambda owner: None)
    recipe_prefix = prefix.replace("model.layers.", "model.language_model.layers.")
    recipe = {
        f"{recipe_prefix}.quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL",
        f"{recipe_prefix}.indexer.quant_type": "QK_MXFP4_DYNAMIC",
    }
    owner = qsa.AscendQwen4ExpQSAAttention(
        vllm_config=c4_config,
        config=SimpleNamespace(head_dim=256, num_key_value_heads=2),
        quant_config=SimpleNamespace(quant_description=recipe),
        prefix=prefix,
        layer_id=48 if prefix.startswith("mtp.") else 3,
    )
    assert owner.kv_cache_dtype == owner.impl.kv_cache_dtype == c4_config.cache_config.cache_dtype == "mxfp4"
    assert owner.indexer.compressed_key_cache.dtype == torch.uint8
    assert owner.indexer.compressed_key_cache.head_size == 68
    spec = owner.get_kv_cache_spec(c4_config)
    assert isinstance(spec, QSAMXFP4Spec)
    builder = object.__new__(qsa.AscendQSAMetadataBuilder)
    builder.kv_cache_spec = spec
    builder.vllm_config = c4_config
    assert builder.uses_prefill_union()
    assert spec.state_content_bytes == 2 * (128 + 8)
    assert owner.attn.v_cache_scale.shape == (512,)
    assert (owner.attn.v_cache_scale == 255).all()  # Both target and MTP are calibrated.
    with pytest.raises(ValueError, match="fa_v.scale"):
        owner.process_weights_after_loading()


def test_a3_rejects_explicit_mxfp4_before_allocating_weights(monkeypatch):
    monkeypatch.setattr(c8_formats, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    construct = Mock()
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", construct)
    cfg = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="mxfp4", kv_cache_dtype_skip_layers=[]))
    prefix = "model.layers.3.self_attn"
    quant = SimpleNamespace(quant_description={f"{prefix}.quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL"})
    with pytest.raises(ValueError, match="Ascend 950"):
        qsa.AscendQwen4ExpQSAAttention(vllm_config=cfg, config=None, layer_id=3, prefix=prefix, quant_config=quant)
    construct.assert_not_called()


def test_mxfp4_qsa_scale_mapping_leaves_other_modelslim_models_unchanged(monkeypatch):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="mxfp4"),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="kimi_k3")),
    )
    monkeypatch.setattr(modelslim_config, "get_current_vllm_config_or_none", lambda: config)
    quant = modelslim_config.AscendModelSlimConfig({"fa_quant_type": "FAKQuant"})
    mapper = quant.get_cache_scale_mapper()
    assert mapper.map_name("layers.3.self_attn.fa_v.scale") == "layers.3.self_attn.mla_attn.mla_attn.fa_v.scale"
    assert quant.enable_fa_quant


@pytest.mark.parametrize("skipped", [["3"], ["48"]])
def test_modelslim_mxfp4_static_scale_through_target_and_draft_loaders(monkeypatch, c4_config, skipped):
    c4_config.cache_config.kv_cache_dtype_skip_layers = skipped
    monkeypatch.setattr(modelslim_config, "get_current_vllm_config_or_none", lambda: c4_config)
    monkeypatch.setattr(mxfp_c8, "get_tensor_model_parallel_rank", lambda: 5)
    monkeypatch.setattr(mxfp_c8, "get_tensor_model_parallel_world_size", lambda: 8)
    target_prefix = "model.language_model.layers.3.self_attn"
    mtp_prefix = "mtp.layers.0.self_attn"
    quant = modelslim_config.AscendModelSlimConfig(
        {
            "fa_quant_type": "FAKQuant",
            f"{target_prefix}.quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL",
            f"{mtp_prefix}.quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL",
        }
    )
    draft_quant = modelslim_config.AscendModelSlimConfig(quant.quant_description.copy())
    _remap_modelslim_mtp_layer_ids(draft_quant, 48, 1)
    # The export contains columns for both global KV heads. Rank 5/8 gets head 1.
    values = (
        torch.cat([torch.full((256, 1), byte, dtype=torch.uint8) for byte in pair]) for pair in ((121, 125), (122, 126))
    )
    checkpoint = [
        (f"{prefix}.fa_v.{suffix}", scale if suffix == "scale" else torch.zeros_like(scale))
        for prefix, scale in zip((target_prefix, mtp_prefix), values, strict=True)
        for suffix in ("scale", "offset")
    ]
    for outer, inner, local_id, runtime_id, expected in (
        (AscendQwen4ExpForCausalLM, AscendQwen4ExpModel, 3, 3, 125),
        (AscendQwen4ExpMTP, AscendQwen4ExpMultiTokenPredictor, 0, 48, 126),
    ):
        model = _bare_module(outer)
        model.vllm_config = c4_config
        model.quant_config = quant
        model.model = _bare_module(inner)
        model.model._qsa_layer_ids = frozenset([local_id])
        model.model.fused_shared_expert_layers = set()
        model.model.hyper_connection_mixer = None
        model.model.config = SimpleNamespace(num_experts=0)
        model.model.layers = nn.ModuleList(nn.Module() for _ in range(local_id + 1))
        draft = outer is AscendQwen4ExpMTP
        owner = qsa.AscendQwen4ExpQSAAttention(
            vllm_config=c4_config,
            config=SimpleNamespace(head_dim=256, num_key_value_heads=1),
            layer_id=runtime_id,
            quant_config=draft_quant if draft else quant,
            prefix=f"{'mtp' if draft else 'model'}.layers.{runtime_id}.self_attn",
        )
        model.model.layers[local_id].self_attn = owner
        loaded = model.load_weights(iter(checkpoint))
        if str(runtime_id) in skipped:
            assert not loaded
        else:
            assert loaded == {f"model.layers.{local_id}.self_attn.attn.v_cache_scale"}
            assert torch.all(owner.attn.v_cache_scale == expected)


def test_mixed_batch_keeps_decode_on_original_packed_pages(monkeypatch):
    impl = qsa.AscendQSAImpl(4, 256, 0.0625, 1, "mxfp4")
    layer = SimpleNamespace(
        topk_indices_buffer=torch.zeros(3, 515, dtype=torch.int32),
        indexer=SimpleNamespace(token_topk=2048, compress_ratio=4),
    )
    q = torch.zeros(3, 4, 256, dtype=torch.bfloat16)
    out = torch.zeros_like(q)
    src_table = torch.tensor([[2], [4]], dtype=torch.int32)
    remapped = torch.tensor([[0], [1]], dtype=torch.int32)
    plan = build_qsa_request_plan(torch.tensor([0, 2, 3]), 3, torch.tensor([True, False]))
    metadata = SimpleNamespace(
        num_actual_tokens=3, qsa_request_plan=plan, block_table=src_table, slot_mapping=torch.tensor([256, 257, 512])
    )
    cache = (torch.zeros(5, 128, 1, 128, dtype=torch.uint8),) * 2 + (
        torch.zeros(5, 128, 1, 8, dtype=torch.uint8),
        torch.zeros(5, 2, 1, 512, dtype=torch.uint8),
    )
    current = (torch.zeros(3, 1, 256, dtype=torch.bfloat16),) * 2
    page = torch.empty(2, 128, 1, 256, dtype=torch.bfloat16)
    monkeypatch.setattr(
        qsa,
        "prepare_union_layout",
        lambda *args, **kwargs: SimpleNamespace(
            block_table=remapped,
            request_plan=plan,
            pages=torch.tensor([2, 4]),
            current_destinations=torch.tensor([0, 1, 128]),
            restore_indices=torch.tensor([1]),
        ),
    )

    def restore(bundle, kv, *args, restore_indices):
        assert restore_indices.tolist() == [1]
        assert bundle is cache and kv is current
        return page, page

    monkeypatch.setattr(qsa, "materialize_prepared_pages", restore)

    def prefill(query, key, value, indices, table, reqs, positions, lengths, output, request_plan):
        assert key is page and value is page and table is remapped
        assert request_plan.decode_spans == ()
        assert request_plan.union_batches[0].query_end == 2
        output[:2].fill_(1)

    def decode(kv_format, query, bundle, indices, table, reqs, positions, lengths, output):
        assert kv_format is c8_formats.QSAKVCacheFormat.MXFP4_C4
        assert bundle is cache and table is src_table
        assert query.shape[0] == 1 and reqs.tolist() == [1]
        output.fill_(2)

    monkeypatch.setattr(qsa, "dispatch_qsa_attention", prefill)
    monkeypatch.setattr(impl, "_ordinary_gbsa", decode)
    result = impl.forward(
        layer,
        q,
        cache,
        metadata,
        out,
        token_to_req=torch.tensor([0, 0, 1]),
        logical_positions=torch.tensor([0, 1, 7]),
        seq_lens=torch.tensor([2, 8]),
        current_kv=current,
    )
    torch.testing.assert_close(result[:, 0, 0], torch.tensor([1, 1, 2], dtype=q.dtype))


@pytest.mark.parametrize("prefill_rows", [1, 16])
def test_mixed_c4_union_plans_only_prefill_pages(monkeypatch, prefill_rows):
    starts = (0, 17, 17 + prefill_rows, 34 + prefill_rows, 34 + 2 * prefill_rows)
    rows = starts[-1]
    plan = build_qsa_request_plan(torch.tensor(starts), rows, torch.tensor([False, True, False, True]))
    table = torch.tensor([[4, 5], [1, 2], [1, 6], [1, 3]], dtype=torch.int32)
    reqs = torch.repeat_interleave(torch.arange(4), torch.tensor(starts).diff())
    positions = torch.arange(rows, dtype=torch.int32)
    lengths = torch.tensor([140, 151, 160, 172], dtype=torch.int32)
    indices = positions[:, None].expand(-1, 515)
    # Slot mappings may describe global writes under PCP. Include two rows
    # outside selected pages and a row written into the shared prefix page.
    slots = torch.tensor([4 * 128, 1 * 128 + 7, 3 * 128 + 11, 6 * 128])
    plan = prepare_qsa_union_batches(plan, lengths, table, candidate_slots=indices.shape[-1] - 3)
    expected_rows = torch.cat((positions[starts[1] : starts[2]], positions[starts[3] : starts[4]]))
    pages = torch.tensor([1, 2, 3])
    page_map = torch.tensor([-1, 0, 1, 2, -1, -1, -1], dtype=torch.int32)

    def prepare(num_pages, slots_arg, indices_arg, pos_arg, lengths_arg, reqs_arg, table_arg, page_limit, **kwargs):
        assert slots_arg is slots and table_arg is table and page_limit == 0
        if prefill_rows == 1:
            # The Decode rows alone exceed the superset threshold.
            torch.testing.assert_close(pos_arg, expected_rows)
            torch.testing.assert_close(indices_arg[:, 0], expected_rows)
            assert reqs_arg.tolist() == [1, 3]
            assert lengths_arg is lengths
        else:
            assert lengths_arg.tolist() == [0, 151, 0, 172]
        return pages, compact_current_destinations(num_pages, slots_arg, page_map), page_map, None

    monkeypatch.setattr(union_layout, "prepare_union_pages", prepare)
    layout = union_layout.prepare_union_layout(
        7, slots, indices, positions, lengths, reqs, table, plan, None, superset_page_budget_ok=True, prefill_only=True
    )
    assert layout.pages.tolist() == [1, 2, 3]
    assert layout.current_destinations.tolist() == [-1, 7, 2 * 128 + 11, -1]
    assert layout.request_plan.union_batches == plan.union_batches
    assert layout.request_plan.decode_spans == plan.decode_spans
    assert [batch.block_table.tolist() for batch in layout.request_plan.prepared_union_batches] == [[[0, 1]], [[0, 2]]]


@pytest.mark.parametrize("receive", ["stateful_tail", "failed", "full_prompt", "local", "prompt_logprobs"])
def test_only_successful_remote_tail_can_reuse_decode_graph(receive):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    from tests.ut.kv_offload.utils import create_request
    from vllm_ascend.models.qwen4_exp.pd_scheduler import RecomputeScheduler

    with patch.object(Scheduler, "__init__", return_value=None):
        scheduler = RecomputeScheduler()
    scheduler.has_mamba_layers = True
    request = create_request(request_id=1, do_remote_prefill=receive != "local")
    req_id = request.request_id
    scheduler.requests = {req_id: request}
    request.num_computed_tokens = request.num_prompt_tokens - 1
    if receive != "local":
        request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        scheduler.finished_recving_kv_req_ids = {req_id}
        scheduler.failed_recving_kv_req_ids = {req_id} if receive == "failed" else set()
        if receive == "full_prompt":
            request.num_computed_tokens += 1
        if receive == "prompt_logprobs":
            request.sampling_params.prompt_logprobs = 0

        def complete(req):
            # Even a full-prompt hit is rewound by the upstream scheduler.
            scheduler.finished_recving_kv_req_ids.remove(req.request_id)
            req.num_computed_tokens = req.num_prompt_tokens - 1

        with patch.object(Scheduler, "_update_waiting_for_remote_kv", side_effect=complete):
            scheduler._update_waiting_for_remote_kv(request)

    with patch.object(Scheduler, "_update_after_schedule"):
        scheduler._update_after_schedule(scheduler.output_cls.make_empty())  # Deferred admission.
        for first in (True, False):
            output = scheduler.output_cls.make_empty()
            output.scheduled_new_reqs.append(SimpleNamespace(req_id=req_id))
            output.num_scheduled_tokens[req_id] = 4
            output.scheduled_spec_decode_tokens[req_id] = [-1] * 3
            scheduler._update_after_schedule(output)
            assert output.pd_remote_prompt_tail_req_ids == ({req_id} if first and receive == "stateful_tail" else set())
