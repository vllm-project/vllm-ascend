# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Execution and orchestration unit tests for ``low_latency``.

Pure-Python orchestration tests run in community CI without the optional
``dsv41_kernels`` package installed. Tests that exercise real kernel wheel
layouts or ABI packers are marked individually with ``_REQUIRES_KERNELS``.
"""

from importlib.util import find_spec
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.deepseek_v41.low_latency import attention, engram, fused_layer, ops, shape, spec_decode
from vllm_ascend.models.deepseek_v41.low_latency.replay import DecodeMetadataReplay
from vllm_ascend.models.deepseek_v41.low_latency.shape import DeferredTail

_REQUIRES_KERNELS = pytest.mark.skipif(
    find_spec("dsv41_kernels") is None,
    reason="Requires optional dsv41_kernels package for native ABI/layout verification",
)


def test_failed_draft_metadata_does_not_leak_capture_state():
    builder = NS(set_draft_step_plan=lambda plan: setattr(builder, "plan", plan))
    spec = NS(attn_groups=[[NS(get_metadata_builder=lambda index: builder)]])
    controller = spec_decode.LowLatencyDSparkController(spec, NS(draft_rows=5), vector_cores=64, entropy_verify=False)
    with (
        pytest.raises(RuntimeError, match="metadata"),
        controller.markov_prep_scope(1, NS(cg_mode=spec_decode.CUDAGraphMode.FULL, num_tokens=1)),
    ):
        assert builder.plan.full_graph
        raise RuntimeError("metadata")
    assert builder.plan is None


def test_resident_deferred_fallback_materializes_final_hidden():
    residual = torch.arange(24).reshape(2, 4, 3).float()
    hidden = torch.zeros(2, 3)
    mix = torch.tensor([[1.0, 0, 0, 0], [0, 0, 0, 1.0]])
    tail = DeferredTail(hidden, residual, hidden, hidden, mix)
    spec_decode.resolve_deferred_tail(tail, hidden, lambda x: x * 3)
    torch.testing.assert_close(hidden, torch.stack([residual[0, 0], residual[1, 3]]) * 3)


def test_draft_defer_scope_and_fallback(monkeypatch):
    decoder = NS(defer_tail=False, pending_tail=None)
    owner = NS(do_not_compile=False, model=NS(tp8_draft_embedding=True, _specialized_decoder=decoder))
    hooks = NS(shape=NS(draft_rows=5, max_reqs=1), draft_owner=lambda m: owner, full_mode="full", vector_cores=64)
    monkeypatch.setattr(spec_decode, "_draft_owner", lambda model: owner)
    ctrl = spec_decode.LowLatencyDSparkController(NS(model=owner), hooks.shape, vector_cores=64, entropy_verify=False)
    monkeypatch.setattr(ctrl, "_is_single_anchor", lambda n: True)
    monkeypatch.setattr(ctrl, "_plain_markov_ok", lambda n: True)
    hidden = torch.zeros(1)
    for fail in (True, False):
        try:
            with ctrl.run_model_scope(5, spec_decode.CUDAGraphMode.FULL):
                assert owner.do_not_compile and decoder.defer_tail
                decoder.pending_tail = DeferredTail(*([torch.ones(1)] * 5))
                if fail:
                    raise ValueError
        except ValueError:
            assert fail and decoder.pending_tail is None
        assert not owner.do_not_compile and not decoder.defer_tail
    monkeypatch.setattr(ctrl, "_try_sequential", lambda *args: False)
    monkeypatch.setitem(ops.__dict__, "post_collapse_hc", lambda x, *args, **kwargs: x * 4)
    assert not ctrl.try_sample_sequential(1, hidden)
    assert decoder.pending_tail is None and hidden.item() == 4


def test_metadata_replay_key_and_dispatch_without_wheel(monkeypatch):
    replay = DecodeMetadataReplay(NS(target_rows=6, max_reqs=1), lambda jobs: False, None)
    query = torch.tensor([0, 6], dtype=torch.int32)
    pos = torch.arange(6)
    seq = torch.tensor([6], dtype=torch.int32)
    slots = torch.arange(6)
    dst = torch.zeros_like(seq)
    inputs = dict(
        replay.required,
        positions=pos,
        query_start_loc_gpu=query,
        query_start_loc_cpu=query,
        seq_lens=seq,
        block_tables=[],
        slot_mappings=slots,
        kv_cache_config=object(),
        attn_groups=[],
        max_seq_len=128,
    )
    launched = []
    fake_attn = NS(
        validate_opt41_replay_key_tensors=lambda *args: True,
        build_opt41_replay_plan=lambda s, d, *args: ((s, d), {"num_tokens": 6}, None),
        run_opt41_attn_meta=lambda src, out, **kw: (launched.append(kw), out.copy_(src)),
    )
    monkeypatch.setitem(ops.__dict__, "attention", fake_attn)
    key = replay.key_for(inputs)
    assert key is not None
    assert replay.key_for(dict(inputs, for_cudagraph_capture=True)) is None
    assert replay.key_for(dict(inputs, max_seq_len=256)) != key
    plan = replay.new_plan(key)
    metadata = {"seq": dst}
    plan.bind(metadata, [], {"batch": {"seq_lens": dst}}, [], [(None, object())], pos, query, seq)
    seq.fill_(19)
    assert plan.replay() is metadata
    assert dst.item() == 19 and launched == [{"num_tokens": 6}]


@_REQUIRES_KERNELS
def test_metadata_replay_matches_rebuild(monkeypatch):
    # Keep the real plan builder and packed-slot ABI. Replace device validation and launch only.
    shape_cfg = NS(target_rows=6, max_reqs=1)
    replay = DecodeMetadataReplay(shape_cfg, lambda jobs: False, None)
    query = torch.tensor([0, 6], dtype=torch.int32)
    pos = torch.arange(6)
    seq = torch.tensor([6], dtype=torch.int32)
    dst = torch.zeros_like(seq)
    job = NS(
        batch_key=lambda: (),
        num_tokens=6,
        num_actual_reqs=1,
        num_actual_tokens=6,
        compress_ratio=1,
        page_size=64,
        slots=torch.arange(6),
        positions=pos,
        query_start_loc=query,
        coordinates=torch.zeros(6, 2, dtype=torch.int32),
        flat_slots=torch.zeros(6, dtype=torch.int32),
        skip_update=False,
    )
    inputs = dict(
        replay.required,
        positions=pos,
        query_start_loc_gpu=query,
        query_start_loc_cpu=query,
        seq_lens=seq,
        block_tables=[],
        slot_mappings=job.slots,
        kv_cache_config=object(),
        attn_groups=[],
        max_seq_len=128,
    )
    metadata = {
        "seq": dst,
        "positions": pos,
        "query": query,
        "slots": job.flat_slots,
        "coordinates": job.coordinates,
        "max_seq_len": 128,
    }
    monkeypatch.setattr(ops.kernels.attention, "validate_opt41_replay_key_tensors", lambda *args: True)

    def launch(src, out, *args, **kw):
        assert kw["num_packed_rows"] == 1 and kw["num_tokens"] == 6
        out.copy_(src)
        job.flat_slots.copy_(job.slots)
        job.coordinates[:, 0] = job.slots // 64
        job.coordinates[:, 1] = job.slots % 64

    monkeypatch.setattr(ops.kernels.attention, "run_opt41_attn_meta", launch)
    plan = replay.new_plan(replay.key_for(inputs))
    plan.bind(metadata, [], {"batch": {"seq_lens": dst}}, [], [(None, job)], pos, query, seq)
    for offset in (0, 7, 61, 77):
        pos.copy_(torch.arange(offset, offset + 6))
        job.slots.copy_(pos + 64)
        seq.fill_(offset + 6)
        assert replay.key_for(inputs) == plan.key
        slots = torch.arange(offset + 64, offset + 70, dtype=torch.int32)
        rebuilt = dict(
            seq=torch.tensor([offset + 6], dtype=torch.int32),
            positions=torch.arange(offset, offset + 6),
            query=torch.tensor([0, 6], dtype=torch.int32),
            slots=slots,
            coordinates=torch.stack((torch.div(slots, 64, rounding_mode="floor"), torch.remainder(slots, 64)), dim=1),
            max_seq_len=128,
        )
        torch.testing.assert_close(plan.replay(), rebuilt)
    assert replay.key_for(dict(inputs, max_seq_len=256)) != plan.key
    assert replay.key_for(dict(inputs, positions=pos.clone())) != plan.key
    assert replay.key_for(dict(inputs, for_cudagraph_capture=True)) is None


def test_layer_boot_coefficients_support_group_unpack():
    tensors = tuple(torch.tensor([x]) for x in (1, 2, 3))
    mixes = fused_layer.Mixes(*tensors)
    assert tuple(mixes) == (mixes.pre, mixes.post, mixes.comb) == tensors


def test_draft_stage_rejects_oversized_batch_tokens_cleanly():
    hooks = NS(shape=NS(num_spec=5, max_reqs=1, target_rows=6))
    draft = NS(
        num_speculative_steps=5,
        max_num_reqs=1,
        max_num_tokens=4096,
        temperature=torch.zeros(1),
        seeds=torch.zeros(1, dtype=torch.int64),
        _aux_staging=torch.zeros((6, 15360)),
        draft_kv_cache_group_ids=[0],
    )
    runner = NS(speculator=draft, sampler=NS(penalties_state=NS(output_bin_counts=torch.zeros((1, 129280)))))
    assert spec_decode._build_draft_stage(hooks, runner, [torch.zeros((6, 5120))] * 3) is None


def test_try_forward_draft_group_skips_kv_save_and_preserves_state_on_failure(monkeypatch):
    layers = [
        NS(
            norm_eps=1e-6,
            hc_eps=1e-6,
            mlp=NS(tp8_decode_shard=object()),
            self_attn=NS(
                v41_layer_name=f"layer.{idx}",
                dsa_attn=NS(swa_cache_layer=NS(kv_cache=object())),
            ),
        )
        for idx in range(3)
    ]
    attn_inputs = (torch.zeros(5, 5120), fused_layer.Mixes(torch.zeros(1), torch.zeros(1), torch.zeros(1)))
    attn_qkv = (torch.zeros(1), torch.zeros(1))
    state = fused_layer.LayerState(image_token_mask=None, attention_inputs=attn_inputs, attention_qkv=attn_qkv)
    head_entry = fused_layer._GroupLayerEntry(
        w4a=object(), mla=object(), current_mhc=object(), next_mhc=object(), moe=NS(w4a8=False), front=object()
    )
    monkeypatch.setattr(
        fused_layer,
        "_prepare_draft_group_entries",
        lambda *a, **kw: (5, attn_inputs[0], 32, object(), head_entry, object()),
    )
    monkeypatch.setattr(fused_layer, "wait_for_kv_layer_from_connector", Mock())
    save_mock = Mock()
    monkeypatch.setattr(fused_layer, "maybe_save_kv_layer_to_connector", save_mock)
    monkeypatch.setattr(fused_layer, "get_tp_group", lambda: NS(cpu_group=object()))
    monkeypatch.setitem(ops.__dict__, "FrontEndKind", NS(R21_MLA=0))
    monkeypatch.setitem(ops.__dict__, "BackEndKind", NS(W4A_N1_FULL=0))
    monkeypatch.setitem(ops.__dict__, "FusedLayerSpec", lambda *a, **kw: object())
    monkeypatch.setitem(ops.__dict__, "FusedGroupSpec", lambda *a, **kw: object())
    monkeypatch.setitem(ops.__dict__, "launch_fused_decode_group", lambda *a, **kw: None)

    out = fused_layer.try_forward_draft_group(Mock(), object(), layers, torch.zeros(5, 4, 5120), state)
    assert out is None
    save_mock.assert_not_called()
    assert state.attention_inputs is attn_inputs and state.attention_qkv is attn_qkv


def test_draft_swa_inputs_reuse_builder_static_buffers(monkeypatch):
    pos = NS(device=NS(type="npu"))
    req = NS(
        num_actual_tokens=5,
        storage_block_size=128,
        positions=pos,
        query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
        seq_lens=torch.tensor([133], dtype=torch.int32),
        compress_ratio=0,
    )
    existing_idx = torch.zeros((128, 1, 256), dtype=torch.int32)
    existing_len = torch.zeros((128, 1), dtype=torch.int32)
    rope_src = [torch.zeros((16, 1, 1, 64), dtype=torch.float32) for _ in range(4)]
    rope_out = [torch.zeros((5, 1, 1, 64), dtype=torch.float32) for _ in range(4)]
    captured = {}
    caches: dict[int, dict[str, object]] = {}

    class Builder:
        _uses_a5_packed_cache = True
        _window_size = 128
        _dspark_num_query_per_req = 5
        _max_tokens = 128
        _dspark_swa_indices = existing_idx
        _dspark_swa_lengths = existing_len
        _slot_mapping_2d = torch.zeros((128, 2), dtype=torch.int32)
        _flat_slot_mapping = torch.zeros((128,), dtype=torch.int32)
        _packed_slot_replay_views = NS(get=lambda pair, rows: (pair[0][:rows], pair[1][:rows]))
        _device_metadata_enabled = False
        _a5_smla_metadata = torch.zeros((1024,), dtype=torch.int32)
        common_v41_batch_metadata = {}
        common_v41_smla_metadata = {}
        common_v41_metadata = {}

    builder = Builder()
    monkeypatch.setattr(torch, "npu", NS(is_current_stream_capturing=lambda: False), raising=False)
    monkeypatch.setitem(ops.__dict__, "cache_for", lambda obj: caches.setdefault(id(obj), {}))
    monkeypatch.setitem(
        ops.__dict__,
        "run_draft_swa_inputs_checked",
        lambda _p, _s, _q, _sl, _c, _f, idx, lens, *_a, **_kw: (captured.update(idx=idx, lens=lens) or True, None),
    )

    class FakeDevice:
        type = "npu"

        def __eq__(self, other):
            return True

    # Bypass CPU tensor device.type check cleanly using proxy object
    req.positions = NS(device=FakeDevice())
    common = NS(slot_mapping=torch.zeros((16,), dtype=torch.int32))
    plan = shape.DraftStepPlan(full_graph=True)
    ok = attention.maybe_build_draft_swa_inputs(
        lambda rows: (("cos", "sin"), rope_src, rope_out), plan, builder, common, req
    )
    assert ok
    assert captured["idx"].data_ptr() == existing_idx.data_ptr()
    assert captured["lens"].data_ptr() == existing_len.data_ptr()
    assert req.ori_sparse_indices.data_ptr() == existing_idx.data_ptr()
    assert req.ori_topk_length.data_ptr() == existing_len.data_ptr()


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_try_tp8_sample_dispatches_without_fused_bs4_stage(monkeypatch, temperature):
    seen: dict[str, object] = {}
    monkeypatch.setattr(torch, "npu", NS(is_current_stream_capturing=lambda: False), raising=False)
    monkeypatch.setattr(spec_decode, "_supports_draft_logits", lambda draft, shape_cfg: True)
    monkeypatch.setitem(ops.__dict__, "try_tp8_lmhead_projection", lambda *a, **kw: (torch.zeros(6, 16), None))
    monkeypatch.setitem(
        ops.__dict__,
        "run_tp8_verify_and_sample",
        lambda *a, **kw: (
            seen.update(stage=kw["stage"], greedy=kw["greedy"])
            or NS(
                num_drafted=None,
                num_verified=None,
                staged=False,
                sampled_token_ids=torch.zeros(1, 6, dtype=torch.int64),
                num_sampled=torch.ones(1, dtype=torch.int32),
                num_rejected=torch.zeros(1, dtype=torch.int32),
            )
        ),
    )
    sampler = NS(
        req_states=NS(prefill_len=NS(gpu=torch.zeros(1, dtype=torch.int32))),
        sampling_states=NS(
            temperature=NS(np=[temperature]),
            top_p=NS(np=[1.0]),
            top_k=NS(np=[0]),
            seeds=NS(gpu=torch.zeros(1, dtype=torch.int64)),
        ),
        needs_logits_processing=[False],
        trace_replay_state=None,
        compute_nans=False,
        return_sampling_mask=False,
        use_fp64_gumbel=False,
        get_logprobs_dims=lambda idx: None,
    )
    runner = NS(
        req_states=NS(draft_tokens=torch.zeros(1, 5, dtype=torch.int64)),
        speculator=NS(draft_logits=NS(values=torch.zeros(1, 5, 16))),
        rejection_sampler=NS(
            sampler=sampler,
            num_speculative_steps=5,
            synthetic_conditional_rates=None,
            watermark_key=None,
            use_block_verification=False,
            fly_window_size=False,
        ),
        masked_token_ids=None,
        model_state=NS(model=NS(logits_processor=object(), lm_head=NS(weight=torch.zeros(1)))),
    )
    hooks = NS(
        shape=NS(num_spec=5, target_rows=6),
        single_batch=lambda b: True,
        entropy_verify=False,
        window=lambda h: object(),
        lmhead_ok=lambda lp, lh: True,
        output=lambda **kw: kw,
    )
    batch = NS(
        idx_mapping_np=[0],
        idx_mapping=torch.zeros(1, dtype=torch.int32),
        input_ids=torch.zeros(6, dtype=torch.int32),
        positions=torch.zeros(6, dtype=torch.int64),
        logits_indices=torch.arange(6, dtype=torch.int64),
        expanded_local_pos=torch.arange(6, dtype=torch.int32),
        seq_lens=torch.ones(1, dtype=torch.int32),
        cu_num_logits=torch.tensor([0, 6], dtype=torch.int32),
        num_draft_tokens=5,
    )
    step = NS(batch=batch, slot=0, aux_hidden_states=[torch.zeros(6, 5120)] * 3, counts=None)
    monkeypatch.setattr(spec_decode, "is_uniform_dspark_decode_batch", lambda *args: True)
    monkeypatch.setattr(spec_decode, "tp8_window", hooks.window)
    monkeypatch.setattr(spec_decode, "_lmhead_ok", hooks.lmhead_ok)
    monkeypatch.setattr(spec_decode, "SamplerOutput", hooks.output)
    out = spec_decode.try_tp8_sample(hooks, runner, torch.zeros(6, 5120, dtype=torch.bfloat16), batch, None, step=step)
    assert out is not None
    assert seen == {"stage": None, "greedy": temperature == 0.0}


def test_tp8_engram_lookup_pair_uses_sharded_hash_and_lookup(monkeypatch):
    rt = object.__new__(engram.TP8DeviceEngramRuntime)
    rt.shape = shape.DecodeShape(num_spec=5)
    t0 = NS(weight=torch.zeros(1), weight_scale_inv=torch.zeros(1), vocab_start_idx=0, vocab_end_idx=4, head_start=0)
    t1 = NS(weight=torch.zeros(1), weight_scale_inv=torch.zeros(1), vocab_start_idx=0, vocab_end_idx=4, head_start=0)
    rt.tables = (t0, t1)
    model = NS(
        config=NS(image_token_id=10, image_pad_token_id=11),
        engram_hash=NS(
            ensure_cache=lambda: True,
            token_map=torch.zeros(1),
            multipliers=torch.zeros(1),
            primes=torch.zeros(1),
            offsets=torch.zeros(1),
            pad_id=0,
        ),
    )
    monkeypatch.setitem(ops.__dict__, "validate_engram_pair_storage", lambda *a, **kw: ("s0", "s1"))
    monkeypatch.setitem(ops.__dict__, "validate_six_token_hash_tensors", lambda *a, **kw: True)
    monkeypatch.setitem(ops.__dict__, "run_engram_hash", lambda *a, **kw: "hashes")
    monkeypatch.setitem(
        ops.__dict__,
        "lookup_pair",
        lambda hashes, *storage, **shard: torch.arange(12 * 768, dtype=torch.bfloat16),
    )
    lookups, mask = rt._lookup_pair(
        model,
        torch.zeros(6, dtype=torch.int32),
        torch.arange(6, dtype=torch.int64),
        torch.tensor([0, 6], dtype=torch.int32),
        torch.tensor([6], dtype=torch.int32),
        torch.zeros(6, 3, dtype=torch.int32),
    )
    assert mask.shape == (6,) and set(lookups) == {1, 14}
    assert lookups[1].shape == (6, 768) and lookups[14].shape == (6, 768)


@_REQUIRES_KERNELS
@pytest.mark.parametrize("rank", [0, 3, 7])
def test_routed_weight_slice_and_nz_layout(rank):
    shard = ops.KernelShard.for_rank("padded", rank, 0)
    weight = torch.arange(2304 * 32).to(torch.uint8).view(2304, 32)
    dst = torch.full((640, 32), 255, dtype=torch.uint8)
    shard.copy_slice(dst, weight, bank=1, channels_per_element=1, scale=False)
    assert torch.all(dst[:320] == 255)
    assert torch.equal(dst[320:608], weight[rank * 288 : (rank + 1) * 288])
    assert torch.count_nonzero(dst[608:]) == 0
    raw = dst[320:].view(1, 320, 32)
    scales = torch.arange(640).to(torch.uint8).view(1, 320, 2)
    packed, scale = ops.resident.nz(raw, scales, 32)
    assert torch.equal(packed.transpose(1, 2).reshape_as(raw), raw)
    assert torch.equal(scale.transpose(2, 3).reshape_as(scales), scales)


@_REQUIRES_KERNELS
@pytest.mark.parametrize("mode", ["W4A8_MXFP", "W4A4_MXFP4"])
def test_last_rank_weight_layout(mode):
    shard = ops.KernelShard.for_rank("padded", 7, 0, quant_mode=mode)
    assert (shard.start, shard.length, shard.width) == (2016, 288, 320)
    assert shard.pack_for_local_aot == (mode == "W4A4_MXFP4")


def test_specialized_dspark_metadata_replay_and_fallback(monkeypatch):
    from contextlib import nullcontext

    from vllm_ascend.models.deepseek_v41.low_latency.speculator import (
        AscendDSparkSpeculator,
        CUDAGraphMode,
        SpecializedDSparkSpeculator,
    )

    spec = object.__new__(SpecializedDSparkSpeculator)
    controller = spec.decode_controller = Mock()
    controller.markov_prep_scope.return_value = nullcontext()
    parent = Mock()
    monkeypatch.setattr(AscendDSparkSpeculator, "_build_attn_metadata", parent)
    desc = NS(cg_mode=CUDAGraphMode.FULL)
    args = (1, desc, object(), object(), 0)
    assert spec._build_attn_metadata(*args) is controller.try_replay_metadata.return_value
    parent.assert_not_called()
    controller.markov_prep_scope.assert_not_called()
    controller.try_replay_metadata.return_value = None
    assert spec._build_attn_metadata(*args) is parent.return_value
    controller.markov_prep_scope.assert_called_once_with(1, desc)
    parent.assert_called_once()


def test_specialized_dspark_profile_bypasses_staged_replay(monkeypatch):
    from vllm_ascend.models.deepseek_v41.low_latency.speculator import (
        AscendDSparkSpeculator,
        SpecializedDSparkSpeculator,
    )

    spec = object.__new__(SpecializedDSparkSpeculator)
    controller = spec.decode_controller = Mock()
    parent = Mock()
    monkeypatch.setattr(AscendDSparkSpeculator, "propose", parent)
    args = [object() for _ in range(11)]
    assert spec.propose(*args, is_profile=True) is parent.return_value
    controller.try_staged_replay.assert_not_called()
    assert spec.propose(*args) is controller.try_staged_replay.return_value
    controller.try_staged_replay.assert_called_once_with(args[0])
    parent.assert_called_once()


@pytest.mark.parametrize("steps", [5, 7])
@pytest.mark.parametrize("width", [768, 6144])
def test_resident_target_dispatch_and_fallback(monkeypatch, steps, width):
    from vllm_ascend.models.deepseek_v41.low_latency import executor

    rows = steps + 1
    decoder = object.__new__(executor.TargetSpecializedDecoder)
    decoder.shape = shape.DecodeShape(num_spec=steps)
    decoder.resident = Mock()
    decoder.submit_metadata = Mock()
    decoder.model = NS(
        decoder_replay_layers=None,
        _mtp_hidden_buffer=None,
        engram_rotated=False,
        aux_hidden_state_layers=(37, 38, 39),
        layers=[object()],
        shared_attention_state=Mock(),
    )
    inputs = torch.zeros(rows, 5120)
    positions = torch.arange(rows)
    lookups = dict.fromkeys((1, 14), torch.zeros(rows, width))
    metadata = NS(swa=NS(num_actual_tokens=rows))
    monkeypatch.setattr(executor, "decode_metadata", lambda layer: (None, metadata))
    monkeypatch.setattr(executor, "try_hc_boot_layer", lambda *args, **kwargs: inputs)
    assert (
        decoder.try_forward(None, positions, None, inputs_embeds=inputs, engram_lookups=lookups)
        is decoder.resident.run.return_value
    )
    decoder.submit_metadata.assert_not_called()
    metadata.swa.num_actual_tokens = rows - 1
    assert decoder.try_forward(None, positions, None, inputs_embeds=inputs, engram_lookups=lookups) is None
    decoder.submit_metadata.assert_called_once_with()
    decoder.resident.run.assert_called_once()


@pytest.mark.parametrize("valid", [True, False])
def test_tp8_packer_checks_physical_partition_from_moe_config(monkeypatch, valid):
    from vllm_ascend.models.deepseek_v41.low_latency import moe

    fake_kernel_shard = NS(
        for_rank=lambda mode, rank, layer_idx, *, quant_mode="W4A8_MXFP": NS(
            width=320, quant_mode=quant_mode, copy_slice=Mock()
        )
    )
    monkeypatch.setitem(ops.__dict__, "KernelShard", fake_kernel_shard)
    shard = moe.TP8MoEShard.for_rank("padded", 7, 0, quant_mode="W4A4_MXFP4")
    cfg = NS(tp_size=8, ep_size=1, num_local_experts=384)
    cfg.intermediate_size_per_partition = (shard.width * cfg.tp_size if valid else 2304) // cfg.tp_size
    layer = NS(moe_config=cfg, resident_verify=True, _map_global_expert_id_to_local_expert_id=lambda i: i)
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        setattr(layer, name, torch.empty(1))
    shard.bind_routed(layer, 384, resident=True)
    pack = Mock(side_effect=lambda raw, rank, group: raw)
    monkeypatch.setitem(ops.__dict__, "pack_resident", pack)
    monkeypatch.setattr(moe, "get_tp_group", lambda: NS(rank_in_group=7, cpu_group=None))
    if valid:
        layer.custom_weight_packer(layer)
        assert layer.tp8_packed_inplace
        pack.assert_called_once()
    else:
        with pytest.raises(ValueError, match="320"):
            layer.custom_weight_packer(layer)
        pack.assert_not_called()


@pytest.mark.parametrize("cached", [True, False])
def test_draft_stage_reuses_only_captured_operands(monkeypatch, cached):
    from vllm_ascend.models.deepseek_v41.low_latency import runtime

    decoder = object.__new__(runtime.LowLatencyDecodeRuntime)
    decoder.controller = object()
    decoder.sampling = spec_decode
    aux = [object() for _ in range(3)]
    decoder._stage_owner = runtime.CapturedDecodeOutputs((None, *aux), None) if cached else None
    states = NS(temperature=NS(gpu=object()), seeds=NS(gpu=object()))
    decoder.runner = NS(sampler=NS(sampling_states=states))
    step = NS(aux_hidden_states=aux, batch=NS(idx_mapping=object(), positions=object()))
    build = Mock()
    launch = Mock()
    monkeypatch.setattr(spec_decode, "_build_draft_stage", build)
    monkeypatch.setitem(ops.__dict__, "stage_draft", launch)
    for _ in range(2):
        assert decoder._stage_draft(step, object(), object(), object())
    assert build.call_count == (1 if cached else 2)
    assert build.return_value.bind_temperature.call_count == (2 if cached else 0)
    assert launch.call_count == 2
