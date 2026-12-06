# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for sliding-window draft context row trimming on DFlash/DSpark."""

from contextlib import nullcontext
from dataclasses import MISSING, fields
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as upstream_dflash
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

import vllm_ascend.worker.v2.spec_decode.dflash.aclgraph as aclgraph_mod
import vllm_ascend.worker.v2.spec_decode.dflash.context_trim as trim_mod
import vllm_ascend.worker.v2.spec_decode.dflash.speculator as ascend_dflash_mod
import vllm_ascend.worker.v2.spec_decode.dspark.speculator as ascend_dspark_mod
from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheBackend
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec, UniformTypeKVCacheSpecs
from vllm_ascend.core.kv_cache_interface import AscendSlidingWindowMLASpec
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
from vllm_ascend.worker.v2.spec_decode.lilicorr.speculator import AscendLiLiCorrSpeculator


def _swa(window: int = 16, *, bounded_replay: bool = False) -> SlidingWindowSpec:
    if bounded_replay:
        return AscendSlidingWindowMLASpec(
            block_size=16,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16,
            sliding_window=window,
            bounded_replay=True,
        )
    return SlidingWindowSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16, sliding_window=window)


def _full() -> FullAttentionSpec:
    return FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)


def _make_kv_group(spec: Any, group_idx: int) -> Any:
    from vllm.v1.kv_cache_interface import KVCacheGroup

    raw_spec = AttentionSpec(
        block_size=spec.block_size, num_kv_heads=spec.num_kv_heads, head_size=spec.head_size, dtype=spec.dtype
    )
    if isinstance(spec, SlidingWindowSpec):
        layer_cfg = SlidingWindowManager.layer_config(
            raw_spec,
            sliding_window=spec.sliding_window,
            bounded_replay=getattr(spec, "bounded_replay", False),
        )
    else:
        layer_cfg = FullAttentionManager.layer_config(raw_spec)
    return KVCacheGroup.from_layers({f"layer.{group_idx}": layer_cfg})


def _make_input_batch(
    *,
    num_reqs: int,
    num_tokens: int,
    num_scheduled_tokens: np.ndarray,
    query_start_loc: Any,
    seq_lens_cpu_upper_bound: torch.Tensor | None = None,
    is_prefilling_np: np.ndarray | None = None,
) -> InputBatch:
    seq_ub = (
        seq_lens_cpu_upper_bound
        if seq_lens_cpu_upper_bound is not None
        else torch.full((num_reqs,), num_tokens, dtype=torch.int32)
    )
    prefill_np = is_prefilling_np if is_prefilling_np is not None else np.ones(num_reqs, dtype=np.bool_)
    values: dict[str, Any] = {
        "req_ids": [f"req-{i}" for i in range(num_reqs)],
        "num_reqs": num_reqs,
        "num_reqs_after_padding": num_reqs,
        "idx_mapping": torch.arange(num_reqs, dtype=torch.int32),
        "idx_mapping_np": np.arange(num_reqs, dtype=np.int32),
        "expanded_idx_mapping": torch.arange(num_reqs, dtype=torch.int32),
        "expanded_local_pos": torch.zeros(num_reqs, dtype=torch.int32),
        "num_scheduled_tokens": num_scheduled_tokens,
        "num_tokens": num_tokens,
        "num_tokens_after_padding": num_tokens,
        "num_draft_tokens": 0,
        "num_draft_tokens_per_req": None,
        "query_start_loc": query_start_loc,
        "query_start_loc_np": np.zeros(num_reqs + 1, dtype=np.int32),
        "seq_lens": seq_ub,
        "seq_lens_cpu_upper_bound": seq_ub,
        "dcp_local_seq_lens": None,
        "num_computed_tokens_np": np.zeros(num_reqs, dtype=np.int32),
        "prefill_len_np": np.full(num_reqs, num_tokens, dtype=np.int32),
        "num_computed_prefill_tokens_np": np.zeros(num_reqs, dtype=np.int32),
        "is_prefilling_np": prefill_np,
        "has_prefill": bool(np.any(prefill_np)),
        "decode_graph_eligible": False,
        "input_ids": torch.zeros(num_tokens, dtype=torch.int32),
        "positions": torch.zeros(num_tokens, dtype=torch.int64),
        "is_padding": torch.zeros(num_tokens, dtype=torch.bool),
        "logits_indices": torch.zeros(num_reqs, dtype=torch.int64),
        "cu_num_logits": torch.arange(num_reqs + 1, dtype=torch.int32),
        "cu_num_logits_np": np.arange(num_reqs + 1, dtype=np.int32),
        "has_structured_output_reqs": False,
        "prompt_lens": None,
    }
    kwargs = {
        f.name: values.get(f.name)
        for f in fields(InputBatch)
        if f.init and (f.name in values or (f.default is MISSING and f.default_factory is MISSING))
    }
    return InputBatch(**kwargs)


def _spec(
    cls,
    spec_groups,
    *,
    steps: int = 4,
    q: int = 4,
    pc: bool = False,
    kvt: bool = False,
    pcp: bool = False,
    dcp: int = 1,
    aux_stage: bool = False,
    target_full_group: bool = False,
):
    spec = cls.__new__(cls)
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=128),
        cache_config=SimpleNamespace(enable_prefix_caching=pc),
        kv_transfer_config=object() if kvt else None,
        parallel_config=SimpleNamespace(),
    )
    spec.device, spec.max_num_reqs, spec.max_num_tokens = torch.device("cpu"), 4, 32
    spec.num_speculative_steps, spec.num_query_per_req = steps, q
    spec.pcp_manager, spec.dcp_size, spec.context_kv_only = (object() if pcp else None), dcp, False
    grouped = [g if isinstance(g, list) else [g] for g in spec_groups]
    if vllm_version_is("0.34.0"):
        spec.attn_groups = ([[]] if target_full_group else []) + [
            [SimpleNamespace(kv_cache_spec=s, kernel_block_stride=None, kernel_block_size=None) for s in g]
            for g in grouped
        ]
        spec.kv_cache_config = None
    else:
        kv_groups = []
        attn_groups: list[list[Any]] = []
        if target_full_group:
            kv_groups.append(_make_kv_group(_full(), 0))
            attn_groups.append([])
        for g in grouped:
            for s in g:
                gid = len(kv_groups)
                kv_group = _make_kv_group(s, gid)
                kv_groups.append(kv_group)
                raw_spec = kv_group.distinct_specs[0]
                attn_groups.append(
                    [SimpleNamespace(kv_cache_spec=raw_spec, kernel_block_stride=None, kernel_block_size=None)]
                )
        spec.kv_cache_config = SimpleNamespace(kv_cache_groups=kv_groups)
        spec.attn_groups = attn_groups
    spec.draft_kv_cache_group_ids = [gid for gid, g in enumerate(spec.attn_groups) if g]
    spec.draft_kv_cache_group_id = spec.draft_kv_cache_group_ids[0] if spec.draft_kv_cache_group_ids else -1
    spec._layer_group_idx = (
        list(range(len(spec.draft_kv_cache_group_ids))) if len(spec.draft_kv_cache_group_ids) > 1 else None
    )
    spec.context_positions = torch.zeros(32, dtype=torch.int64)
    spec._context_slot_mappings = torch.zeros(max(1, len(spec.draft_kv_cache_group_ids)), 32, dtype=torch.int32)
    spec.hidden_states = torch.zeros(32, 4, dtype=torch.float32)
    spec._aux_staging = torch.zeros(q * 4, 8, dtype=torch.float32) if aux_stage else None
    spec._num_rejected, spec.draft_tokens = None, torch.zeros(4, steps, dtype=torch.int64)
    spec._init_ascend_context_trim()
    return spec


@pytest.mark.parametrize(
    ("cls", "specs", "kw", "expected"),
    [
        (AscendDSparkSpeculator, [_swa(16)], {}, 20),
        (AscendDSparkSpeculator, [_swa(16)], {"target_full_group": True}, 20),
        (AscendDFlashSpeculator, [_swa(16), _swa(32)], {}, 36),
        (AscendDFlash2Speculator, [_swa(16)], {}, 20),
        (AscendDSparkSpeculator, [_swa(16, bounded_replay=True)], {"pc": True, "kvt": True}, 20),
        (AscendDSparkSpeculator, [_swa(16)], {"pc": True}, None),
        (AscendDSparkSpeculator, [_swa(16)], {"kvt": True}, None),
        (AscendDSparkSpeculator, [_swa(16), _full()], {}, None),
        (AscendDSparkSpeculator, [[_swa(16), _full()]], {}, None),
        (AscendDSparkSpeculator, [[_swa(16), _swa(32)]], {}, 36),
        (AscendDSparkSpeculator, [[_swa(16, bounded_replay=True), _swa(16)]], {"pc": True}, None),
        (AscendDSparkSpeculator, [_swa(4)], {"steps": 4}, None),
        (AscendLiLiCorrSpeculator, [_swa(16)], {}, None),
        (AscendDSparkSpeculator, [_swa(16)], {"pcp": True}, None),
        (AscendDSparkSpeculator, [_swa(16)], {"dcp": 2}, None),
    ],
)
def test_context_trim_gate_and_upstream_yield(monkeypatch, cls, specs, kw, expected):
    spec = _spec(cls, specs, **kw)
    assert spec._ascend_kept_context_len == expected
    if expected is not None and cls is AscendDSparkSpeculator and not kw:
        batch = _make_input_batch(
            num_reqs=1,
            num_tokens=32,
            num_scheduled_tokens=np.array([32], np.int32),
            query_start_loc=torch.tensor([0, 32], dtype=torch.int32),
        )
        assert spec._select_ascend_context_rows(batch, 1) == 32 and spec._ascend_kept_rows is None
        if vllm_version_is("0.34.0"):
            uniform = UniformTypeKVCacheSpecs(
                block_size=16,
                kv_cache_specs={"draft.0": _swa(16, bounded_replay=True), "draft.1": _swa(16)},
            )
            assert _spec(AscendDSparkSpeculator, [uniform], pc=True)._ascend_kept_context_len is None
        monkeypatch.setattr(DFlashSpeculator, "_select_context_rows", lambda self, b, n: b.num_tokens, raising=False)
        spec._init_ascend_context_trim()
        assert spec._ascend_kept_context_len is None
        forwarded = []
        monkeypatch.setattr(
            DFlashSpeculator,
            "_store_hidden_states",
            lambda self, *a, **k: forwarded.append(("store", k)),
        )
        monkeypatch.setattr(
            DFlashSpeculator,
            "_precompute_context_kv",
            lambda self, *a, **k: forwarded.append(("kv", k)),
        )
        h = torch.zeros(4, 4)
        spec._store_hidden_states(4, h, None, 0, future_flag="store_ok")
        spec._precompute_context_kv(0, 4, False, future_flag="kv_ok")
        assert forwarded == [("store", {"future_flag": "store_ok"}), ("kv", {"future_flag": "kv_ok"})]


def test_select_context_rows_stages_h2d_via_async_tensor_h2d(monkeypatch):
    monkeypatch.setattr(trim_mod, "MIN_TRIMMED_CONTEXT_ROWS", 4)
    h2d_calls: list[tuple[list[int], torch.device, torch.dtype]] = []
    orig_h2d = trim_mod.async_tensor_h2d

    def _spy_h2d(data, device=None, dtype=None, out=None):
        assert out is None
        h2d_calls.append((np.asarray(data).tolist(), device, dtype))
        return orig_h2d(data, device=device, dtype=dtype, out=out)

    monkeypatch.setattr(trim_mod, "async_tensor_h2d", _spy_h2d)
    spec = _spec(AscendDSparkSpeculator, [_swa(4)], steps=2, q=2)
    b1 = _make_input_batch(
        num_reqs=1,
        num_tokens=16,
        num_scheduled_tokens=np.array([16], np.int32),
        query_start_loc=torch.tensor([0, 16], dtype=torch.int32),
    )
    b2 = _make_input_batch(
        num_reqs=2,
        num_tokens=18,
        num_scheduled_tokens=np.array([14, 4], np.int32),
        query_start_loc=torch.tensor([0, 14, 18], dtype=torch.int32),
    )
    assert spec._select_ascend_context_rows(b1, 1) == 6
    assert spec._ascend_kept_rows is not None and torch.equal(spec._ascend_kept_rows, torch.arange(10, 16))
    assert spec._select_ascend_context_rows(b2, 2) == 10
    assert spec._ascend_kept_rows is not None and torch.equal(spec._ascend_kept_rows, torch.arange(8, 18))
    assert h2d_calls == [([6], spec.device, torch.int64), ([6, 4], spec.device, torch.int64)]


@pytest.mark.parametrize("use_aux", [True, False])
def test_mixed_batch_adaptive_verification_masks_borrowed_slots(monkeypatch, use_aux):
    # Req 0: decode shortened from 4 to 2 (negative clamped overflow rows at indices 0, 1).
    # Req 1: long prefill (12 tokens, window+q = 6 -> keep rows 8..13).
    # Req 2: decode shortened from 3 to 2 (cross-request borrowed row 13 at index 10).
    monkeypatch.setattr(trim_mod, "MIN_TRIMMED_CONTEXT_ROWS", 4)
    spec = _spec(AscendDSparkSpeculator, [_swa(3), _swa(4)], steps=2, q=2)
    batch = _make_input_batch(
        num_reqs=3,
        num_tokens=19,
        num_scheduled_tokens=np.array([4, 12, 3], np.int32),
        query_start_loc=torch.tensor([0, 2, 14, 16], dtype=torch.int32),
    )
    orig_pos = torch.arange(100, 119, dtype=torch.int64)
    orig_slots = torch.stack([torch.arange(200, 219, dtype=torch.int32), torch.arange(300, 319, dtype=torch.int32)])
    spec.context_positions[:19], spec._context_slot_mappings[:, :19] = orig_pos, orig_slots
    last_h = torch.arange(19 * 4, dtype=torch.float32).reshape(19, 4)
    seen_combine, seen_kv, seen_store = [], [], []
    orig_store = DFlashSpeculator._store_hidden_states

    def _spy_store(self, num_tokens, lhs, aux, *args, **kwargs):
        seen_store.append((num_tokens, lhs))
        return orig_store(self, num_tokens, lhs, aux, *args, **kwargs)

    monkeypatch.setattr(DFlashSpeculator, "_store_hidden_states", _spy_store)

    def _combine(x: torch.Tensor) -> torch.Tensor:
        seen_combine.append(x.clone())
        return x[:, :4] + x[:, 4:]

    def _store_kv(h: torch.Tensor, pos: torch.Tensor, slots: list[torch.Tensor]) -> None:
        seen_kv.append((h.clone(), pos.clone(), [s.clone() for s in slots]))

    spec.model = SimpleNamespace(combine_hidden_states=_combine, precompute_and_store_context_kv=_store_kv)
    expected_rows = torch.tensor([0, 0, 0, 1, 8, 9, 10, 11, 12, 13, 13, 14, 15], dtype=torch.int64)
    valid_mask = torch.tensor([False, False, True, True, True, True, True, True, True, True, False, True, True])
    with spec._ascend_context_trim_step(batch, 3, skip_trim=False):
        assert spec._ascend_kept_rows is not None and torch.equal(spec._ascend_kept_rows, expected_rows)
        assert spec._ascend_kept_invalid is not None and torch.equal(spec._ascend_kept_invalid, ~valid_mask)
        spec._store_hidden_states(19, last_h, [last_h, last_h * 2] if use_aux else None)
        spec._precompute_context_kv(0, 19, dummy_run=False)
    assert spec._ascend_kept_rows is None and spec._ascend_kept_invalid is None and len(seen_combine) == int(use_aux)
    assert seen_store[0][0] == expected_rows.shape[0]
    expected_gathered = last_h.index_select(0, expected_rows)
    if use_aux:
        # When aux_hidden_states is present, skip gathering unused last_hidden_states.
        assert seen_store[0][1] is last_h
        assert torch.equal(seen_combine[0], torch.cat([expected_gathered, expected_gathered * 2], dim=-1))
        expected_h_kv = expected_gathered * 3
    else:
        assert torch.equal(seen_store[0][1], expected_gathered)
        expected_h_kv = expected_gathered
    h_kv, pos_kv, slots_kv = seen_kv[0]
    assert torch.equal(h_kv, expected_h_kv)
    assert torch.equal(pos_kv, orig_pos.index_select(0, expected_rows))
    kept_live_rows = torch.tensor([0, 1, 8, 9, 10, 11, 12, 13, 14, 15], dtype=torch.int64)
    for g in (0, 1):
        # Borrowed/clamped overflow rows must be masked to PAD_SLOT_ID; live slots stay unique.
        assert (slots_kv[g][~valid_mask] == PAD_SLOT_ID).all()
        live_slots = slots_kv[g][valid_mask]
        assert len(live_slots.tolist()) == len(set(live_slots.tolist()))
        assert torch.equal(live_slots, orig_slots[g].index_select(0, kept_live_rows))


@pytest.mark.parametrize("use_aux", [True, False])
@pytest.mark.parametrize("num_graph_reqs", [1, 3])
def test_full_graph_replay_reuses_upstream_helper_and_cleans_up(monkeypatch, use_aux, num_graph_reqs):
    monkeypatch.setattr(trim_mod, "MIN_TRIMMED_CONTEXT_ROWS", 4)
    spec = _spec(AscendDFlashSpeculator, [_swa(4)], steps=2, q=2, aux_stage=use_aux)
    spec._num_rejected = torch.full((4,), -1, dtype=torch.int32)
    batch = _make_input_batch(
        num_reqs=1,
        num_tokens=16,
        num_scheduled_tokens=np.array([16], np.int32),
        query_start_loc=torch.tensor([0, 16], dtype=torch.int32),
    )
    with spec._ascend_context_trim_step(batch, 1, skip_trim=True):
        assert spec._ascend_kept_rows is None and spec._ascend_kept_invalid is None
    orig_pos, orig_slots = torch.arange(16, dtype=torch.int64), torch.arange(100, 116, dtype=torch.int32)
    spec.context_positions[:16], spec._context_slot_mappings[0, :16] = orig_pos, orig_slots
    last_h = torch.arange(64, dtype=torch.float32).reshape(16, 4)
    kv_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    spec.model = SimpleNamespace(
        combine_hidden_states=lambda x: x[:, :4],
        precompute_and_store_context_kv=lambda h, p, s: kv_calls.append((h.clone(), p.clone(), s.clone())),
    )
    upstream_num_tokens: list[int] = []
    orig_replay = DFlashSpeculator._prepare_graph_replay

    def _spy_replay(self, b, *args, **kwargs):
        upstream_num_tokens.append(b.num_tokens)
        return orig_replay(self, b, *args, **kwargs)

    monkeypatch.setattr(DFlashSpeculator, "_prepare_graph_replay", _spy_replay)
    num_kept, num_ctx = 6, spec._num_graph_context_tokens(num_graph_reqs)
    aux_inputs = [last_h, last_h + 1] if use_aux else None
    with spec._ascend_context_trim_step(batch, 1, skip_trim=False):
        spec._prepare_graph_replay(
            batch, num_graph_reqs, last_h, aux_inputs, torch.tensor([2], dtype=torch.int32), False
        )
        assert spec._ascend_kept_rows is None and spec._ascend_kept_invalid is None
    assert upstream_num_tokens == [num_kept] and batch.num_tokens == 16
    assert int(spec._num_rejected[0].item()) == 2
    tail = torch.arange(10, 16, dtype=torch.int64)
    expected_tail_h = last_h.index_select(0, tail)
    assert torch.equal(spec.context_positions[:num_kept], orig_pos.index_select(0, tail))
    assert torch.equal(spec._context_slot_mappings[0, :num_kept], orig_slots.index_select(0, tail))
    if use_aux:
        assert spec._aux_staging is not None
        staged = min(num_kept, num_ctx)
        assert torch.equal(
            spec._aux_staging[:staged],
            torch.cat([expected_tail_h[:staged], expected_tail_h[:staged] + 1], dim=-1),
        )
    else:
        assert torch.equal(spec.hidden_states[:num_kept], expected_tail_h)
    if num_kept <= num_ctx:
        assert kv_calls == [] and (spec._context_slot_mappings[0, num_kept:num_ctx] == PAD_SLOT_ID).all()
    else:
        assert len(kv_calls) == 1
        assert torch.equal(kv_calls[0][0], expected_tail_h[num_ctx:num_kept])
        assert torch.equal(kv_calls[0][1], orig_pos[10 + num_ctx : 16])
        assert torch.equal(kv_calls[0][2], orig_slots[10 + num_ctx : 16])
    with pytest.raises(RuntimeError, match="boom"), spec._ascend_context_trim_step(batch, 1, skip_trim=False):
        raise RuntimeError("boom")
    assert spec._ascend_kept_rows is None and spec._ascend_kept_invalid is None


@pytest.mark.parametrize("cls", [AscendDFlashSpeculator, AscendDSparkSpeculator])
def test_propose_num_spec_zero_preserves_query_outputs(monkeypatch, cls):
    monkeypatch.setattr(trim_mod, "MIN_TRIMMED_CONTEXT_ROWS", 4)
    monkeypatch.setattr(ascend_dflash_mod, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(ascend_dspark_mod, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(ascend_dspark_mod, "build_attn_metadata_factory", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(cls, "attn_vllm_config", property(lambda self: self.vllm_config))

    def fake_prepare(_b, q_slots, ctx_pos, ctx_slots, sample_idx, *_rest):
        ctx_pos[:16] = torch.arange(50, 66, dtype=torch.int64)
        ctx_slots[:16] = torch.arange(1000, 1016, dtype=torch.int32)
        q_slots[:4] = torch.tensor([7, 8, 9, 10], dtype=torch.int32)
        sample_idx[:2] = torch.tensor([1, 2], dtype=torch.int64)

    monkeypatch.setattr(upstream_dflash, "prepare_dflash_inputs", fake_prepare)

    def run(trim_on: bool):
        specs = [_swa(4)] if trim_on else [_full()]
        spec = _spec(cls, specs, steps=2, q=2)
        spec.parallel_drafting_token_id, spec.sample_from_anchor = 0, cls is AscendDSparkSpeculator
        spec.input_buffers = SimpleNamespace(positions=torch.zeros(32, dtype=torch.int64))
        spec.sample_indices, spec.sample_pos = torch.zeros(8, dtype=torch.int64), torch.zeros(8, dtype=torch.int64)
        spec.sample_idx_mapping = torch.full((8,), -1, dtype=torch.int64)
        spec.temperature, spec.seeds = torch.zeros(4), torch.zeros(4, dtype=torch.int64)
        spec.block_tables = SimpleNamespace(
            slot_mappings=[torch.zeros(32, dtype=torch.int32)],
            input_block_tables=[torch.zeros(4, 8, dtype=torch.int32)],
            block_sizes=[16],
            cp_rank=0,
            cp_interleave=1,
        )
        kv_calls = []
        spec.model = SimpleNamespace(
            combine_hidden_states=lambda x: x[:, :4],
            precompute_and_store_context_kv=lambda h, p, s: kv_calls.append((h.clone(), p.clone(), s.clone())),
        )
        batch = _make_input_batch(
            num_reqs=1,
            num_tokens=16,
            num_scheduled_tokens=np.array([16], np.int32),
            query_start_loc=torch.tensor([0, 16], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([16], dtype=torch.int32),
            is_prefilling_np=np.array([True], dtype=np.bool_),
        )
        last_h = torch.arange(64, dtype=torch.float32).reshape(16, 4)
        spec.propose(
            batch,
            {},
            {},
            last_h,
            [last_h, last_h * 3],
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(4, dtype=torch.int64),
            torch.zeros(4, dtype=torch.int64),
            torch.zeros(4),
            torch.zeros(4, dtype=torch.int64),
            num_speculative_tokens=0,
        )
        assert spec._ascend_kept_rows is None and spec._ascend_kept_invalid is None
        return kv_calls[0], spec.block_tables.slot_mappings[0][:4], spec.sample_indices[:2]

    (fh, fp, fs), fq, fsi = run(False)
    (th, tp, ts), tq, tsi = run(True)
    assert fh.shape[0] == 16 and th.shape[0] == 6
    assert torch.equal(th, fh[10:16]) and torch.equal(tp, fp[10:16]) and torch.equal(ts, fs[10:16])
    assert torch.equal(tq, fq) and torch.equal(tsi, fsi)


def test_edge_guards_missing_anchor_qsl_device_and_empty_kv_slice(monkeypatch):
    monkeypatch.setattr(trim_mod, "MIN_TRIMMED_CONTEXT_ROWS", 4)
    # Missing prepare_context_anchor on upstream DFlashSpeculator must not raise AttributeError.
    monkeypatch.delattr(DFlashSpeculator, "prepare_context_anchor")
    spec = _spec(AscendDSparkSpeculator, [_swa(4)], steps=2, q=2)
    assert spec._ascend_kept_context_len == 6
    assert _spec(AscendLiLiCorrSpeculator, [_swa(4)], steps=2, q=2)._ascend_kept_context_len is None

    to_kwargs: list[dict[str, object]] = []

    class _TrackedSlice:
        def __init__(self, tensor: torch.Tensor):
            self._t = tensor

        def to(self, *args, **kwargs):
            to_kwargs.append(dict(kwargs))
            return self._t.to(*args, **kwargs)

    class _TrackedQSL:
        def __init__(self, tensor: torch.Tensor):
            self._t = tensor

        def __getitem__(self, item):
            return _TrackedSlice(self._t[item])

    batch = _make_input_batch(
        num_reqs=1,
        num_tokens=16,
        num_scheduled_tokens=np.array([16], np.int32),
        query_start_loc=_TrackedQSL(torch.tensor([0, 16], dtype=torch.int32)),
    )
    kv_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
    spec.model = SimpleNamespace(
        combine_hidden_states=lambda x: x[:, :4],
        precompute_and_store_context_kv=lambda h, p, _s: kv_calls.append((h.clone(), p.clone())),
    )
    spec.context_positions[:16] = torch.arange(16, dtype=torch.int64)
    spec._context_slot_mappings[0, :16] = torch.arange(100, 116, dtype=torch.int32)
    with spec._ascend_context_trim_step(batch, 1, skip_trim=False):
        assert to_kwargs == [{"device": spec.device, "dtype": torch.int64}]
        # start >= clamped end (6) must return early without invoking precompute_and_store_context_kv.
        spec._precompute_context_kv(6, 16)
        spec._precompute_context_kv(8, 16)
        assert kv_calls == []
        spec._precompute_context_kv(4, 16)
        assert len(kv_calls) == 1 and torch.equal(kv_calls[0][1], torch.tensor([14, 15], dtype=torch.int64))


def test_dspark_full_replay_trim_preserves_v41_single_metadata_build(monkeypatch):
    monkeypatch.setattr(trim_mod, "MIN_TRIMMED_CONTEXT_ROWS", 4)
    metadata = {"draft.0": object()}
    parent_build = MagicMock(return_value=metadata)
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", parent_build)
    monkeypatch.setattr(ascend_dspark_mod, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(ascend_dspark_mod, "build_attn_metadata_factory", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    monkeypatch.setattr(aclgraph_mod, "use_updatable_graph", lambda _b: False)

    spec = _spec(
        AscendDSparkSpeculator, [_swa(4, bounded_replay=True)], steps=2, q=2, pc=True, kvt=True, aux_stage=True
    )
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager._graph_replay = MagicMock(return_value=object())
    manager.speculator = spec
    seq_lens = torch.tensor([16], dtype=torch.int32)
    batch = _make_input_batch(
        num_reqs=1,
        num_tokens=16,
        num_scheduled_tokens=np.array([16], np.int32),
        query_start_loc=torch.tensor([0, 16], dtype=torch.int32),
        seq_lens_cpu_upper_bound=seq_lens,
    )
    spec.query_cudagraph_manager = manager
    spec.attn_backends = {"draft.0": DeepseekV41CacheBackend}
    spec.attn_architecture, spec.use_dcp, spec._group_causal = None, False, False
    spec.arange_np = np.arange(5, dtype=np.int32)
    spec.input_batch = batch
    spec.input_buffers = SimpleNamespace(positions=torch.zeros(32, dtype=torch.int64))
    spec.context_positions[:16] = torch.arange(16, dtype=torch.int64)
    spec._context_slot_mappings[0, :16] = torch.arange(100, 116, dtype=torch.int32)
    last_h = torch.arange(64, dtype=torch.float32).reshape(16, 4)
    kv_calls: list[torch.Tensor] = []
    spec.model = SimpleNamespace(
        combine_hidden_states=lambda x: x[:, :4],
        precompute_and_store_context_kv=lambda _h, p, _s: kv_calls.append(p.clone()),
    )
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=2, num_reqs=1)
    with (
        ascend_dflash_mod.draft_metadata_request_count(spec, 1),
        spec._ascend_context_trim_step(batch, 1, skip_trim=False),
    ):
        spec._prepare_graph_replay(batch, 1, last_h, [last_h, last_h + 1], torch.zeros(1, dtype=torch.int32), False)
        assert spec._build_uniform_attn_metadata(desc, 1, 2, seq_lens, step=2, causal=False) is None
        assert parent_build.call_count == 0
        assert manager.run_fullgraph(desc) is manager._graph_replay.return_value
        assert parent_build.call_count == 1
    assert len(kv_calls) == 1 and torch.equal(kv_calls[0], torch.tensor([13, 14, 15], dtype=torch.int64))
