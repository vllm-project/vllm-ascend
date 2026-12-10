# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for 2D batched DeepSeek V4.1 packed-cache slot mapping."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.attention import dsa_v41
from vllm_ascend.attention.context_parallel import dsa_v41_cp
from vllm_ascend.core.kv_cache_compat import CircularBufferSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSlidingWindowMLASpec
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.models.deepseek_v41.mixed_quant_attention import MixedQuantPackedCacheOps
from vllm_ascend.ops.triton import packed_cache_slot_mapping as slot_ops
from vllm_ascend.worker.v2 import attn_utils


def _ref_packed_slot_1d(
    slots: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_tokens: int,
    num_actual_reqs: int,
    num_actual_tokens: int,
    page_size: int,
    compress_ratio: int,
    *,
    skip_update: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference matching ``_build_packed_cache_slot_mapping_kernel``."""
    active_slots = slots[:num_tokens].to(torch.int64)
    tokens = torch.arange(num_tokens, dtype=torch.int64, device=slots.device)
    valid_end = min(int(query_start_loc[num_actual_reqs].item()), num_actual_tokens)
    valid = (tokens < valid_end) & (active_slots >= 0)
    if compress_ratio == 2:
        active_pos = positions[:num_tokens].to(torch.int64)
        valid &= ((active_slots + 1) % 2) == 0
        # Match Triton's C-remainder semantics: negative odd positions yield -1 != 1.
        valid &= (active_pos > 0) & ((active_pos % 2) == 1)
        if skip_update:
            valid.zero_()
        physical = torch.div(active_slots, 2, rounding_mode="floor")
    else:
        physical = active_slots
    safe = physical.clamp_min(0)
    neg1 = torch.tensor(-1, dtype=torch.int64, device=slots.device)
    flat = torch.where(valid, physical, neg1)
    pages = torch.where(valid, torch.div(safe, page_size, rounding_mode="floor"), neg1).to(torch.int32)
    rows = torch.where(valid, safe % page_size, neg1).to(torch.int32)
    return torch.stack((pages, rows), dim=-1).contiguous(), flat


def _flat_view(t: torch.Tensor) -> torch.Tensor:
    s = t.untyped_storage()
    return torch.tensor([], dtype=t.dtype).set_(
        s, t.storage_offset(), (s.nbytes() // t.element_size() - t.storage_offset(),)
    )


class _UnifiedKernelEmulator:
    """CPU emulator for unified ``_build_packed_cache_slot_mapping_kernel[grid](...)``."""

    def __init__(self) -> None:
        self.calls_1d: list[tuple[tuple[int, ...], dict[str, Any]]] = []
        self.calls_2d: list[tuple[tuple[int, ...], dict[str, Any]]] = []

    def clear(self) -> None:
        self.calls_1d.clear()
        self.calls_2d.clear()

    def __getitem__(self, grid: tuple[int, ...]):
        def _launch(
            slots,
            row_src_group_ids,
            positions,
            query_start_loc,
            coordinates_output,
            flat_output,
            num_tokens,
            num_actual_reqs,
            num_actual_tokens,
            skip_update,
            num_src_groups,
            slots_row_stride,
            slot_stride,
            position_stride,
            query_start_stride,
            coords_row_stride,
            flat_row_stride,
            *,
            PAGE_SIZE: int,
            COMPRESS_RATIO: int,
            BLOCK_SIZE: int,
            IS_BATCHED: bool = False,
        ) -> None:
            meta = {"PAGE_SIZE": PAGE_SIZE, "COMPRESS_RATIO": COMPRESS_RATIO, "IS_BATCHED": IS_BATCHED}
            num_blocks = (num_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
            if not IS_BATCHED:
                self.calls_1d.append((grid, meta))
                assert grid == (num_blocks, 1) and slot_stride == slots.stride(0)
                c, f = _ref_packed_slot_1d(
                    slots,
                    positions,
                    query_start_loc,
                    num_tokens,
                    num_actual_reqs,
                    num_actual_tokens,
                    PAGE_SIZE,
                    COMPRESS_RATIO,
                    skip_update=bool(skip_update),
                )
                coordinates_output[:num_tokens].copy_(c)
                flat_output[:num_tokens].copy_(f)
                return

            self.calls_2d.append((grid, meta))
            num_groups = int(row_src_group_ids.shape[0])
            assert grid == (num_blocks, num_groups) and num_src_groups == slots.shape[0]
            assert (slots_row_stride, slot_stride) == (slots.stride(0), slots.stride(1))
            assert (position_stride, query_start_stride) == (positions.stride(0), query_start_loc.stride(0))
            assert (coords_row_stride, flat_row_stride) == (coordinates_output.stride(0), flat_output.stride(0))

            s_base, c_base, f_base = _flat_view(slots), _flat_view(coordinates_output), _flat_view(flat_output)
            p_base, q_base = _flat_view(positions), _flat_view(query_start_loc)
            valid_end = min(int(q_base[num_actual_reqs * query_start_stride].item()), num_actual_tokens)
            toks = torch.arange(num_tokens, dtype=torch.int64)
            pos_vals = p_base[toks * position_stride].to(torch.int64)
            neg1 = torch.tensor(-1, dtype=torch.int64)

            for row in range(num_groups):
                src = int(row_src_group_ids[row].item())
                if 0 <= src < num_src_groups:
                    r_slots = s_base[src * slots_row_stride + toks * slot_stride].to(torch.int64)
                    valid = (toks < valid_end) & (r_slots >= 0)
                else:
                    r_slots = torch.full((num_tokens,), -1, dtype=torch.int64)
                    valid = torch.zeros(num_tokens, dtype=torch.bool)
                if COMPRESS_RATIO == 2:
                    valid &= (((r_slots + 1) % 2) == 0) & (pos_vals > 0) & ((pos_vals % 2) == 1) & (skip_update == 0)
                    phys = torch.div(r_slots, 2, rounding_mode="floor")
                else:
                    phys = r_slots
                safe = phys.clamp_min(0)
                f_base[row * flat_row_stride + toks] = torch.where(valid, phys, neg1)
                c_base[row * coords_row_stride + toks * 2] = torch.where(
                    valid, torch.div(safe, PAGE_SIZE, rounding_mode="floor"), neg1
                ).to(torch.int32)
                c_base[row * coords_row_stride + toks * 2 + 1] = torch.where(valid, safe % PAGE_SIZE, neg1).to(
                    torch.int32
                )

        return _launch


class _StubGroup:
    def __init__(self, layer_names: list[str], builder: dsa_v41.AscendDSAV41MetadataBuilder):
        self.layer_names, self._builder, self.backend = layer_names, builder, None

    def get_metadata_builder(self, ubatch_idx: int = 0):
        return self._builder

    def _with_kernel_block_table(self, common):
        return common

    def build_metadata(self, common_prefix_len: int, common_attn_metadata, **kwargs):
        return self._builder.build(common_prefix_len, common_attn_metadata, **kwargs)


def _make_builder(
    kind: str, layer_name: str, *, block_size: int = 64, max_tokens: int = 32, uses_a5: bool = True, monkeypatch
) -> dsa_v41.AscendDSAV41MetadataBuilder:
    monkeypatch.setattr(
        DeviceOperator,
        "get_dsv41_packed_cache_ops",
        staticmethod(lambda: MixedQuantPackedCacheOps if uses_a5 else None),
    )
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=max_tokens),
        speculative_config=None,
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[8, 16, 32], cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
        ),
        cache_config=SimpleNamespace(block_size=block_size),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                sliding_window=4,
                num_attention_heads=2,
                head_dim=2,
                qk_rope_head_dim=2,
                index_topk=2,
                index_n_heads=2,
                index_head_dim=2,
            )
        ),
    )
    common = dict(block_size=block_size, num_kv_heads=1, head_size=2, dtype=torch.float32)
    spec_cls = {
        "swa": (AscendSlidingWindowMLASpec(**common, sliding_window=4), dsa_v41.AscendDSAV41SWAMetadataBuilder),
        "long_kv": (AscendMLAAttentionSpec(**common, tokens_per_state=2), dsa_v41.AscendDSAV41AttentionMetadataBuilder),
        "index_k": (
            AscendMLAAttentionSpec(**common, tokens_per_state=2, scale_dim=1),
            dsa_v41.AscendDSAV41IndexerMetadataBuilder,
        ),
        "index_k_folded": (
            AscendMLAAttentionSpec(
                block_size=block_size, num_kv_heads=1, head_size=544, dtype=torch.uint8, tokens_per_state=8
            ),
            dsa_v41.AscendDSAV41FoldedIndexMetadataBuilder,
        ),
        "compressor_state": (
            CircularBufferSpec(**common, tokens_per_state=2),
            dsa_v41.AscendDSAV41StateMetadataBuilder,
        ),
    }
    spec, cls = spec_cls[kind]
    b = cls(spec, [layer_name], cfg, torch.device("cpu"), build_query_metadata=False, build_compressor_metadata=False)
    # Exercise real AscendDSAV41MetadataBuilder._build_cache_slots packed-op path on CPU.
    b._supports_device_ops = uses_a5
    return b


def _install_emulator(monkeypatch) -> _UnifiedKernelEmulator:
    emul = _UnifiedKernelEmulator()
    monkeypatch.setattr(slot_ops, "_build_packed_cache_slot_mapping_kernel", emul)
    monkeypatch.setattr(dsa_v41.AscendDSAV41MetadataBuilder, "_prepare_rope", lambda self, common, req, **kw: None)
    return emul


def _run_build_attn(
    attn_groups,
    slot_mappings,
    positions,
    qsl,
    *,
    num_reqs,
    num_actual_reqs,
    num_actual_tokens,
    num_input_tokens,
    seq_lens,
    for_capture=False,
):
    n = len(attn_groups)
    return attn_utils.build_attn_metadata(
        attn_groups=attn_groups,
        num_reqs=num_reqs,
        num_actual_reqs=num_actual_reqs,
        num_tokens=num_input_tokens,
        num_actual_tokens=num_actual_tokens,
        num_input_tokens=num_input_tokens,
        query_start_loc_gpu=qsl,
        query_start_loc_cpu=qsl,
        max_query_len=max(1, num_actual_tokens),
        seq_lens=seq_lens,
        max_seq_len=num_input_tokens,
        block_tables=[torch.zeros((num_reqs, 4), dtype=torch.int32) for _ in range(n)],
        slot_mappings=slot_mappings,
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace() for _ in range(n)]),
        positions=positions,
        for_cudagraph_capture=for_capture,
        full_graph_mode=True,
    )


@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("num_tokens", [1, 7, 255, 256, 257, 520])
@pytest.mark.parametrize("skip_update", [False, True])
def test_batched_launcher_matches_1d_reference(monkeypatch, compress_ratio, page_size, num_tokens, skip_update):
    emul = _install_emulator(monkeypatch)
    gen = torch.Generator().manual_seed(1000 + num_tokens * 7 + compress_ratio * 3 + page_size)
    max_tokens = num_tokens + 13
    slots = torch.randint(-3, 512, (7, max_tokens), dtype=torch.int64, generator=gen)
    positions = torch.randint(0, 64, (max_tokens,), dtype=torch.int64, generator=gen)
    qsl_end = max(0, num_tokens - 2)
    qsl = torch.tensor([0, qsl_end // 3, (2 * qsl_end) // 3, qsl_end, qsl_end], dtype=torch.int32)
    num_actual = max(0, num_tokens - 1)
    src = torch.tensor([1, 3, 5, 6], dtype=torch.int32)

    coords_pool = torch.full((4, max_tokens, 2), -1, dtype=torch.int32)
    flat_pool = torch.full((4, max_tokens), -1, dtype=torch.int64)
    coords_pool[:, :num_tokens].fill_(999)
    flat_pool[:, :num_tokens].fill_(999)

    c_out, f_out = slot_ops.build_packed_cache_slot_mapping_batched(
        slots,
        src,
        positions,
        qsl,
        num_tokens,
        3,
        num_actual,
        page_size,
        compress_ratio,
        skip_update=skip_update,
        coordinates_output=coords_pool[:, :num_tokens],
        flat_output=flat_pool[:, :num_tokens],
    )
    assert len(emul.calls_2d) == 1 and not emul.calls_1d
    assert c_out.data_ptr() == coords_pool.data_ptr() and f_out.data_ptr() == flat_pool.data_ptr()
    for row_idx, g in enumerate(src.tolist()):
        ref_c, ref_f = _ref_packed_slot_1d(
            slots[g], positions, qsl, num_tokens, 3, num_actual, page_size, compress_ratio, skip_update=skip_update
        )
        torch.testing.assert_close(coords_pool[row_idx, :num_tokens], ref_c)
        torch.testing.assert_close(flat_pool[row_idx, :num_tokens], ref_f)
        assert torch.all(coords_pool[row_idx, num_tokens:] == -1) and torch.all(flat_pool[row_idx, num_tokens:] == -1)


@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize("qsl_tighter", [True, False])
def test_non_contiguous_slot_strides_and_stale_padding_masked(monkeypatch, compress_ratio, qsl_tighter):
    _install_emulator(monkeypatch)
    slots = torch.arange(6 * 40, dtype=torch.int64).reshape(6, 40)[:, ::2]
    assert slots.stride() == (40, 2)
    slots[:, 6:] = 333

    num_tokens = 12
    positions = torch.arange(num_tokens, dtype=torch.int64) * 2 + 1
    qsl = torch.tensor([0, 3, 5, 5] if qsl_tighter else [0, 5, 10, 10], dtype=torch.int32)
    num_actual, valid_end = (9, 5) if qsl_tighter else (6, 6)
    src = torch.tensor([0, 2, 5], dtype=torch.int32)
    coords_pool = torch.full((3, 16, 2), -1, dtype=torch.int32)
    flat_pool = torch.full((3, 16), -1, dtype=torch.int64)
    coords_pool[:, :num_tokens].fill_(77)
    flat_pool[:, :num_tokens].fill_(77)

    slot_ops.build_packed_cache_slot_mapping_batched(
        slots,
        src,
        positions,
        qsl,
        num_tokens,
        2,
        num_actual,
        16,
        compress_ratio,
        coordinates_output=coords_pool[:, :num_tokens],
        flat_output=flat_pool[:, :num_tokens],
    )
    for row_idx, g in enumerate(src.tolist()):
        ref_c, ref_f = _ref_packed_slot_1d(slots[g], positions, qsl, num_tokens, 2, num_actual, 16, compress_ratio)
        torch.testing.assert_close(coords_pool[row_idx, :num_tokens], ref_c)
        torch.testing.assert_close(flat_pool[row_idx, :num_tokens], ref_f)
        assert torch.all(coords_pool[row_idx, valid_end:] == -1) and torch.all(flat_pool[row_idx, valid_end:] == -1)


def test_negative_positions_masked_for_ratio2_only(monkeypatch):
    _install_emulator(monkeypatch)
    slots = torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15], [17, 19, 21, 23, 25, 27, 29, 31]], dtype=torch.int64)
    positions = torch.tensor([-3, -2, -1, 0, 1, 2, 3, 4], dtype=torch.int64)
    qsl, src = torch.tensor([0, 8], dtype=torch.int32), torch.tensor([0, 1], dtype=torch.int32)

    coords_c2, flat_c2 = torch.full((2, 8, 2), -1, dtype=torch.int32), torch.full((2, 8), -1, dtype=torch.int64)
    slot_ops.build_packed_cache_slot_mapping_batched(
        slots, src, positions, qsl, 8, 1, 8, 16, 2, coordinates_output=coords_c2, flat_output=flat_c2
    )
    for r in range(2):
        ref_c, ref_f = _ref_packed_slot_1d(slots[r], positions, qsl, 8, 1, 8, 16, 2)
        torch.testing.assert_close(coords_c2[r], ref_c)
        torch.testing.assert_close(flat_c2[r], ref_f)
        assert torch.all(flat_c2[r, :4] == -1) and flat_c2[r, 4].item() >= 0 and flat_c2[r, 6].item() >= 0

    coords_c1, flat_c1 = torch.full((2, 8, 2), -1, dtype=torch.int32), torch.full((2, 8), -1, dtype=torch.int64)
    slot_ops.build_packed_cache_slot_mapping_batched(
        slots, src, positions, qsl, 8, 1, 8, 16, 1, coordinates_output=coords_c1, flat_output=flat_c1
    )
    for r in range(2):
        torch.testing.assert_close(flat_c1[r], slots[r])


def test_empty_batch_and_single_group_fallback(monkeypatch):
    emul = _install_emulator(monkeypatch)
    slots = torch.tensor([[1, 3, 5, 7], [9, 11, 13, 15]], dtype=torch.int64)
    pos, qsl = torch.tensor([1, 3, 5, 7], dtype=torch.int64), torch.tensor([0, 4], dtype=torch.int32)

    slot_ops.build_packed_cache_slot_mapping_batched(
        slots,
        torch.tensor([0, 1], dtype=torch.int32),
        pos,
        qsl,
        0,
        1,
        0,
        64,
        2,
        coordinates_output=torch.full((2, 0, 2), -1, dtype=torch.int32),
        flat_output=torch.full((2, 0), -1, dtype=torch.int64),
    )
    slot_ops.build_packed_cache_slot_mapping_batched(
        slots,
        torch.empty((0,), dtype=torch.int32),
        pos,
        qsl,
        4,
        1,
        4,
        64,
        1,
        coordinates_output=torch.full((0, 4, 2), -1, dtype=torch.int32),
        flat_output=torch.full((0, 4), -1, dtype=torch.int64),
    )
    assert not emul.calls_1d and not emul.calls_2d

    # CPU num_groups == 1 delegates to 1D kernel (and masks OOB single row to -1).
    c1, f1 = torch.full((1, 4, 2), -1, dtype=torch.int32), torch.full((1, 4), -1, dtype=torch.int64)
    slot_ops.build_packed_cache_slot_mapping_batched(
        slots, torch.tensor([1], dtype=torch.int32), pos, qsl, 4, 1, 4, 16, 2, coordinates_output=c1, flat_output=f1
    )
    assert len(emul.calls_1d) == 1 and not emul.calls_2d
    ref_c, ref_f = _ref_packed_slot_1d(slots[1], pos, qsl, 4, 1, 4, 16, 2)
    torch.testing.assert_close(c1[0], ref_c)
    torch.testing.assert_close(f1[0], ref_f)

    c1.fill_(5)
    f1.fill_(5)
    slot_ops.build_packed_cache_slot_mapping_batched(
        slots, torch.tensor([99], dtype=torch.int32), pos, qsl, 4, 1, 4, 16, 1, coordinates_output=c1, flat_output=f1
    )
    assert torch.all(c1 == -1) and torch.all(f1 == -1)

    # Non-CPU num_groups == 1 stays on 2D kernel with zero .item() D2H sync.
    recorded: list[tuple[tuple[int, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        slot_ops,
        "_build_packed_cache_slot_mapping_kernel",
        type("_Rec", (), {"__getitem__": lambda self, g: lambda *a, **kw: recorded.append((g, kw))})(),
    )
    called_1d = Mock(side_effect=AssertionError("1D fallback forbidden for non-CPU num_groups==1"))
    monkeypatch.setattr(slot_ops, "build_packed_cache_slot_mapping", called_1d)

    class _NoItemMeta:
        def __init__(self, t: torch.Tensor, *, forbid_item: bool = False):
            self._t, self._forbid = t, forbid_item
            self.device, self.dtype, self.ndim, self.shape = t.device, t.dtype, t.ndim, t.shape

        def stride(self, dim: int | None = None):
            return self._t.stride() if dim is None else self._t.stride(dim)

        def is_contiguous(self) -> bool:
            return self._t.is_contiguous()

        def item(self):
            if self._forbid:
                raise AssertionError("D2H .item() sync forbidden")
            return self._t.item()

    slot_ops.build_packed_cache_slot_mapping_batched(
        _NoItemMeta(torch.empty((2, 4), dtype=torch.int64, device="meta")),  # type: ignore[arg-type]
        _NoItemMeta(torch.empty((1,), dtype=torch.int32, device="meta"), forbid_item=True),  # type: ignore[arg-type]
        _NoItemMeta(torch.empty((4,), dtype=torch.int64, device="meta")),  # type: ignore[arg-type]
        _NoItemMeta(torch.empty((2,), dtype=torch.int32, device="meta")),  # type: ignore[arg-type]
        4,
        1,
        4,
        16,
        2,
        coordinates_output=_NoItemMeta(torch.empty((1, 4, 2), dtype=torch.int32, device="meta")),  # type: ignore[arg-type]
        flat_output=_NoItemMeta(torch.empty((1, 4), dtype=torch.int64, device="meta")),  # type: ignore[arg-type]
    )
    called_1d.assert_not_called()
    assert len(recorded) == 1 and recorded[0][0] == (1, 1) and recorded[0][1]["IS_BATCHED"] is True


def test_int32_overflow_layout_and_oob_guards(monkeypatch):
    emul = _install_emulator(monkeypatch)
    slots = torch.tensor([[1, 3, 5, 7], [9, 11, 13, 15]], dtype=torch.int64)
    src, pos, qsl = (
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([1, 3, 5, 7], dtype=torch.int64),
        torch.tensor([0, 4], dtype=torch.int32),
    )
    coords, flat = torch.full((2, 4, 2), -1, dtype=torch.int32), torch.full((2, 4), -1, dtype=torch.int64)

    for override in (
        dict(compress_ratio=4),
        dict(page_size=0),
        dict(num_tokens=-1),
        dict(num_actual_reqs=2),
        dict(coordinates_output=torch.full((2, 4, 2), -1, dtype=torch.int64)),
        dict(flat_output=torch.full((2, 4), -1, dtype=torch.int32)),
        dict(coordinates_output=torch.empty((2, 4, 4), dtype=torch.int32)[:, :, ::2]),
        dict(coordinates_output=coords[0:1].expand(2, 4, 2)),
        dict(flat_output=flat[0:1].expand(2, 4)),
    ):
        kw: dict[str, Any] = dict(
            slots=slots,
            row_src_group_ids=src,
            positions=pos,
            query_start_loc=qsl,
            num_tokens=4,
            num_actual_reqs=1,
            num_actual_tokens=4,
            page_size=16,
            compress_ratio=1,
            coordinates_output=coords,
            flat_output=flat,
        )
        kw.update(override)
        with pytest.raises(ValueError):
            slot_ops.build_packed_cache_slot_mapping_batched(**kw)

    m_src = torch.empty((2,), dtype=torch.int32, device="meta")
    m_pos, m_qsl = (
        torch.empty((4,), dtype=torch.int64, device="meta"),
        torch.empty((2,), dtype=torch.int32, device="meta"),
    )
    m_s = torch.empty((2, 4), dtype=torch.int64, device="meta")
    m_c, m_f = (
        torch.empty((2, 4, 2), dtype=torch.int32, device="meta"),
        torch.empty((2, 4), dtype=torch.int64, device="meta"),
    )
    for s_t, c_t, f_t in (
        (torch.empty((2, 1 << 30), dtype=torch.int64, device="meta"), m_c, m_f),
        (m_s, torch.empty((2, 1 << 29, 2), dtype=torch.int32, device="meta"), m_f),
        (m_s, m_c, torch.empty((2, 1 << 30), dtype=torch.int64, device="meta")),
    ):
        with pytest.raises(ValueError, match="2\\^31"):
            slot_ops.build_packed_cache_slot_mapping_batched(
                s_t, m_src, m_pos, m_qsl, 4, 1, 4, 16, 1, coordinates_output=c_t, flat_output=f_t
            )
    assert not emul.calls_2d

    oob_c, oob_f = torch.full((2, 4, 2), 99, dtype=torch.int32), torch.full((2, 4), 99, dtype=torch.int64)
    slot_ops.build_packed_cache_slot_mapping_batched(
        slots,
        torch.tensor([99, -1], dtype=torch.int32),
        pos,
        qsl,
        4,
        1,
        4,
        16,
        1,
        coordinates_output=oob_c,
        flat_output=oob_f,
    )
    assert torch.all(oob_c == -1) and torch.all(oob_f == -1)


def test_lazy_latch_single_launch_dedup_and_exclusions(monkeypatch):
    """Exercise REAL build_attn_metadata -> REAL _build_cache_slots across mixed groups."""
    emul = _install_emulator(monkeypatch)
    swa = [_make_builder("swa", f"swa.{i}", monkeypatch=monkeypatch) for i in range(3)]
    c2 = [
        (
            _make_builder("long_kv", f"c2.{i}.long", monkeypatch=monkeypatch),
            _make_builder("index_k", f"c2.{i}.idx", monkeypatch=monkeypatch),
            _make_builder("index_k_folded", f"c2.{i}.folded", monkeypatch=monkeypatch),
        )
        for i in range(3)
    ]
    state_b = _make_builder("compressor_state", "state.0", monkeypatch=monkeypatch)
    solo_b = _make_builder("swa", "solo.swa", block_size=128, monkeypatch=monkeypatch)
    mix_swa = _make_builder("swa", "mix.swa", monkeypatch=monkeypatch)
    mix_c2 = _make_builder("long_kv", "mix.c2", monkeypatch=monkeypatch)
    draft_b = _make_builder("swa", "draft.swa", monkeypatch=monkeypatch)
    object.__setattr__(draft_b.kv_cache_spec, "is_draft", True)
    pcp_b = _make_builder("swa", "pcp.swa", monkeypatch=monkeypatch)
    pcp_b.supports_batched_slot_mapping = False  # type: ignore[misc]
    assert dsa_v41_cp._ReplicatedCacheMetadataBuilder.supports_batched_slot_mapping is False

    # Non-A5/A2 builders produce zero batches.
    a2 = [_make_builder("swa", f"a2.{i}", uses_a5=False, monkeypatch=monkeypatch) for i in range(2)]
    assert (
        dsa_v41.AscendDSAV41MetadataBuilder.init_packed_slot_batches(
            [[_StubGroup([b.layer_names[0]], b)] for b in a2], "cpu"
        )
        == ()
    )

    excl_ptrs = {b.layer_names[0]: b._slot_mapping_2d.data_ptr() for b in (solo_b, mix_swa, mix_c2, draft_b, pcp_b)}
    attn_groups = [
        *([_StubGroup(b.layer_names, b)] for b in swa),
        *([_StubGroup(b.layer_names, b) for b in triple] for triple in c2),
        [_StubGroup(state_b.layer_names, state_b)],
        [_StubGroup(solo_b.layer_names, solo_b)],
        [_StubGroup(mix_swa.layer_names, mix_swa), _StubGroup(mix_c2.layer_names, mix_c2)],
        [_StubGroup(draft_b.layer_names, draft_b)],
        [_StubGroup(pcp_b.layer_names, pcp_b)],
    ]
    batches = dsa_v41.AscendDSAV41MetadataBuilder.init_packed_slot_batches(attn_groups, "cpu")
    assert len(batches) == 2
    by_ratio = {b.compress_ratio: b for b in batches}
    assert by_ratio[1].group_indices == (0, 1, 2) and by_ratio[2].group_indices == (3, 4, 5)
    for r, (long_b, idx_b, _) in enumerate(c2):
        assert (
            long_b._slot_mapping_2d.data_ptr()
            == idx_b._slot_mapping_2d.data_ptr()
            == by_ratio[2].coords_pool[r].data_ptr()
        )
    for b in (solo_b, mix_swa, mix_c2, draft_b, pcp_b):
        assert b._slot_mapping_2d.data_ptr() == excl_ptrs[b.layer_names[0]]

    gen = torch.Generator().manual_seed(42)
    slots = torch.randint(-2, 400, (len(attn_groups), 32), dtype=torch.int64, generator=gen)
    slots[:, 11:] = 555
    pos = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19], dtype=torch.int64)
    qsl, seq_lens = torch.tensor([0, 6, 11, 11], dtype=torch.int32), torch.tensor([6, 5, 0], dtype=torch.int32)
    meta = _run_build_attn(
        attn_groups,
        slots,
        pos,
        qsl,
        num_reqs=3,
        num_actual_reqs=2,
        num_actual_tokens=11,
        num_input_tokens=16,
        seq_lens=seq_lens,
    )
    assert len(emul.calls_2d) == 2 and len(emul.calls_1d) == 5

    saved_c = {k: v.slot_mapping.clone() for k, v in meta.items()}
    saved_f = {k: (None if v.flat_slot_mapping is None else v.flat_slot_mapping.clone()) for k, v in meta.items()}
    for b in [*swa, *(x for t in c2 for x in t[:2])]:
        b._packed_slot_batch = None
    emul.clear()
    ref = _run_build_attn(
        attn_groups,
        slots,
        pos,
        qsl,
        num_reqs=3,
        num_actual_reqs=2,
        num_actual_tokens=11,
        num_input_tokens=16,
        seq_lens=seq_lens,
    )
    assert not emul.calls_2d and len(emul.calls_1d) == 11
    for k, v in ref.items():
        torch.testing.assert_close(saved_c[k], v.slot_mapping)
        if v.flat_slot_mapping is None:
            assert saved_f[k] is None
        else:
            torch.testing.assert_close(saved_f[k], v.flat_slot_mapping)


def test_full_aclgraph_address_stability_across_init_batched_and_1d_fallback(monkeypatch):
    """Buffer addresses stay fixed across init, capture, replay, and decoder-replay 1D fallback."""
    emul = _install_emulator(monkeypatch)
    b0 = _make_builder("long_kv", "g0.long", block_size=32, max_tokens=24, monkeypatch=monkeypatch)
    b0_idx = _make_builder("index_k", "g0.idx", block_size=32, max_tokens=24, monkeypatch=monkeypatch)
    b1 = _make_builder("long_kv", "g1.long", block_size=32, max_tokens=24, monkeypatch=monkeypatch)
    b1_idx = _make_builder("index_k", "g1.idx", block_size=32, max_tokens=24, monkeypatch=monkeypatch)
    attn_groups = [
        [_StubGroup(["g0.long"], b0), _StubGroup(["g0.idx"], b0_idx)],
        [_StubGroup(["g1.long"], b1), _StubGroup(["g1.idx"], b1_idx)],
    ]
    batches = dsa_v41.AscendDSAV41MetadataBuilder.init_packed_slot_batches(attn_groups, "cpu")
    assert len(batches) == 1
    batch = batches[0]
    init_ptrs = {
        b.layer_names[0]: (b._slot_mapping_2d.data_ptr(), b._flat_slot_mapping.data_ptr())
        for b in (b0, b0_idx, b1, b1_idx)
    }
    assert (
        init_ptrs["g0.long"] == init_ptrs["g0.idx"] == (batch.coords_pool[0].data_ptr(), batch.flat_pool[0].data_ptr())
    )
    assert (
        init_ptrs["g1.long"] == init_ptrs["g1.idx"] == (batch.coords_pool[1].data_ptr(), batch.flat_pool[1].data_ptr())
    )

    pos = torch.arange(16, dtype=torch.int64) * 2 + 1
    slots = torch.arange(32, dtype=torch.int64).reshape(2, 16) * 2 + 1
    meta_cap = _run_build_attn(
        attn_groups,
        slots,
        pos,
        torch.tensor([0, 6, 12], dtype=torch.int32),
        num_reqs=2,
        num_actual_reqs=2,
        num_actual_tokens=12,
        num_input_tokens=16,
        seq_lens=torch.tensor([6, 6], dtype=torch.int32),
        for_capture=True,
    )
    meta_rep = _run_build_attn(
        attn_groups,
        slots,
        pos,
        torch.tensor([0, 4, 4], dtype=torch.int32),
        num_reqs=2,
        num_actual_reqs=1,
        num_actual_tokens=4,
        num_input_tokens=16,
        seq_lens=torch.tensor([4, 0], dtype=torch.int32),
    )
    assert len(emul.calls_2d) == 2 and not emul.calls_1d
    for name in init_ptrs:
        assert torch.all(meta_rep[name].slot_mapping[4:] == -1) and torch.all(
            meta_rep[name].flat_slot_mapping[4:] == -1
        )

    # Decoder-replay / direct builder.build() without packed_slot_state -> 1D fallback into SAME row ptr!
    qsl_fb = torch.tensor([0, 6, 6], dtype=torch.int32)
    direct = SimpleNamespace(
        query_start_loc=qsl_fb,
        query_start_loc_cpu=qsl_fb,
        seq_lens=torch.tensor([6, 0], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([6, 0], dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=6,
        num_input_tokens=16,
        max_query_len=6,
        max_seq_len=16,
        block_table_tensor=torch.zeros((2, 4), dtype=torch.int32),
        slot_mapping=slots[0],
        positions=pos,
    )
    fb = b0.build(0, direct, num_actual_reqs=1, common_v41_metadata={}, common_v41_batch_metadata={})
    assert len(emul.calls_2d) == 2 and len(emul.calls_1d) == 1
    assert (fb.slot_mapping.data_ptr(), fb.flat_slot_mapping.data_ptr()) == init_ptrs["g0.long"]
    for meta in (meta_cap, meta_rep):
        for name, ptrs in init_ptrs.items():
            assert (meta[name].slot_mapping.data_ptr(), meta[name].flat_slot_mapping.data_ptr()) == ptrs
    for b in (b0, b0_idx, b1, b1_idx):
        assert torch.all(b._slot_mapping_2d[16:] == -1) and torch.all(b._flat_slot_mapping[16:] == -1)


def test_big_then_small_then_big_batch_active_slice_and_tail_correctness(monkeypatch):
    """Shrinking T=20 -> T=16 -> re-growing T=20 keeps active slices exact and tail -1."""
    emul = _install_emulator(monkeypatch)
    builders = [
        _make_builder("swa", "swa0", block_size=16, max_tokens=24, monkeypatch=monkeypatch),
        _make_builder("swa", "swa1", block_size=16, max_tokens=24, monkeypatch=monkeypatch),
        _make_builder("long_kv", "c2_0", block_size=16, max_tokens=24, monkeypatch=monkeypatch),
        _make_builder("long_kv", "c2_1", block_size=16, max_tokens=24, monkeypatch=monkeypatch),
    ]
    attn_groups = [[_StubGroup(b.layer_names, b)] for b in builders]
    assert len(dsa_v41.AscendDSAV41MetadataBuilder.init_packed_slot_batches(attn_groups, "cpu")) == 2
    init_ptrs = {b.layer_names[0]: (b._slot_mapping_2d.data_ptr(), b._flat_slot_mapping.data_ptr()) for b in builders}

    for step_idx, (num_input, num_actual, qsl_vals, num_actual_reqs) in enumerate(
        ((20, 18, [0, 9, 18], 2), (16, 10, [0, 10, 10], 1), (20, 8, [0, 8, 8], 1))
    ):
        slots = (torch.arange(4 * num_input, dtype=torch.int64).reshape(4, num_input) + step_idx * 10) * 2 + 1
        pos = torch.arange(num_input, dtype=torch.int64) * 2 + 1
        qsl = torch.tensor(qsl_vals, dtype=torch.int32)
        emul.clear()
        meta = _run_build_attn(
            attn_groups,
            slots,
            pos,
            qsl,
            num_reqs=2,
            num_actual_reqs=num_actual_reqs,
            num_actual_tokens=num_actual,
            num_input_tokens=num_input,
            seq_lens=torch.tensor([num_actual, 0], dtype=torch.int32),
        )
        assert len(emul.calls_2d) == 2 and not emul.calls_1d
        for g_idx, b in enumerate(builders):
            name, ratio = b.layer_names[0], (2 if b._cache_kind == "long_kv" else 1)
            assert (meta[name].slot_mapping.data_ptr(), meta[name].flat_slot_mapping.data_ptr()) == init_ptrs[name]
            ref_c, ref_f = _ref_packed_slot_1d(
                slots[g_idx], pos, qsl, num_input, num_actual_reqs, num_actual, b._storage_block_size, ratio
            )
            torch.testing.assert_close(meta[name].slot_mapping, ref_c)
            torch.testing.assert_close(meta[name].flat_slot_mapping, ref_f)
            assert torch.all(meta[name].slot_mapping[num_actual:] == -1)
    for b in builders:
        assert torch.all(b._slot_mapping_2d[20:] == -1) and torch.all(b._flat_slot_mapping[20:] == -1)


def test_group_count_and_effective_ratio_guards(monkeypatch):
    """Mismatched kv_cache_groups length skips batching; can_run enforces compress_ratio."""
    builders = [
        _make_builder("swa", "swa0", block_size=16, max_tokens=16, monkeypatch=monkeypatch),
        _make_builder("swa", "swa1", block_size=16, max_tokens=16, monkeypatch=monkeypatch),
    ]
    attn_groups = [[_StubGroup(b.layer_names, b)] for b in builders]
    assert (
        dsa_v41.AscendDSAV41MetadataBuilder.init_packed_slot_batches(
            attn_groups, "cpu", num_kv_cache_groups=len(attn_groups) + 1
        )
        == ()
    )
    assert all(b._packed_slot_batch is None for b in builders)

    batches = dsa_v41.AscendDSAV41MetadataBuilder.init_packed_slot_batches(
        attn_groups, "cpu", num_kv_cache_groups=len(attn_groups)
    )
    assert len(batches) == 1
    slots = torch.arange(16, dtype=torch.int64).reshape(2, 8)
    pos = torch.arange(8, dtype=torch.int64)
    common = SimpleNamespace(slot_mapping=slots[0], query_start_loc=torch.tensor([0, 8], dtype=torch.int32))
    req = SimpleNamespace(num_input_tokens=8, positions=pos)
    assert batches[0].can_run(slots, common, req, group_idx=0, effective_ratio=1)
    assert not batches[0].can_run(slots, common, req, group_idx=0, effective_ratio=2)


def test_default_model_state_post_kv_init_hook_is_noop_and_allocates_nothing(monkeypatch):
    """Non-V4.1 model states inherit the no-op post-KV hook and allocate no packed-slot buffers."""
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    builders = [
        _make_builder("swa", "swa0", block_size=16, max_tokens=16, monkeypatch=monkeypatch),
        _make_builder("swa", "swa1", block_size=16, max_tokens=16, monkeypatch=monkeypatch),
    ]
    attn_groups = [[_StubGroup(b.layer_names, b)] for b in builders]
    orig_ptrs = [(b._slot_mapping_2d.data_ptr(), b._flat_slot_mapping.data_ptr()) for b in builders]

    def _forbid(*args, **kwargs):
        raise AssertionError("default post-KV hook must not allocate buffers or touch V4.1 setup")

    monkeypatch.setattr(dsa_v41.AscendDSAV41MetadataBuilder, "init_packed_slot_batches", classmethod(_forbid))
    monkeypatch.setattr(torch, "empty", _forbid)
    monkeypatch.setattr(torch, "full", _forbid)

    state = AscendModelState.__new__(AscendModelState)
    state.initialize_post_kv_cache(attn_groups, device="cpu", draft_layer_names=set(), num_kv_cache_groups=2)

    assert all(b._packed_slot_batch is None for b in builders)
    assert [(b._slot_mapping_2d.data_ptr(), b._flat_slot_mapping.data_ptr()) for b in builders] == orig_ptrs


def test_engram_model_state_post_kv_init_owns_pcp_and_batched_slot_setup(monkeypatch):
    """EngramModelState skips packed-slot setup under PCP and binds single-launch ACLGraph-stable pools otherwise."""
    from vllm_ascend.models.deepseek_v41.engram.model_state import EngramModelState

    emul = _install_emulator(monkeypatch)
    builders = [
        _make_builder("swa", "swa0", block_size=16, max_tokens=16, monkeypatch=monkeypatch),
        _make_builder("swa", "swa1", block_size=16, max_tokens=16, monkeypatch=monkeypatch),
        _make_builder("swa", "draft_swa", block_size=16, max_tokens=16, monkeypatch=monkeypatch),
    ]
    attn_groups = [[_StubGroup(b.layer_names, b)] for b in builders]
    orig_ptrs = [(b._slot_mapping_2d.data_ptr(), b._flat_slot_mapping.data_ptr()) for b in builders]

    # PCP enabled: EngramModelState skips setup completely without allocating any pool.
    pcp_state = EngramModelState.__new__(EngramModelState)
    pcp_state.pcp_manager = object()
    pcp_state.initialize_post_kv_cache(
        attn_groups, device="cpu", draft_layer_names={"draft_swa"}, num_kv_cache_groups=len(attn_groups)
    )
    assert all(b._packed_slot_batch is None for b in builders)
    assert [(b._slot_mapping_2d.data_ptr(), b._flat_slot_mapping.data_ptr()) for b in builders] == orig_ptrs

    # Non-PCP: EngramModelState binds target SWA builders (excluding draft_swa),
    # launches 2D once per step, and keeps bound ACLGraph buffer addresses stable.
    state = EngramModelState.__new__(EngramModelState)
    state.pcp_manager = None
    state.initialize_post_kv_cache(
        attn_groups, device="cpu", draft_layer_names={"draft_swa"}, num_kv_cache_groups=len(attn_groups)
    )
    assert builders[0]._packed_slot_batch is not None
    assert builders[0]._packed_slot_batch is builders[1]._packed_slot_batch
    assert builders[2]._packed_slot_batch is None
    bound_ptrs = {
        b.layer_names[0]: (b._slot_mapping_2d.data_ptr(), b._flat_slot_mapping.data_ptr()) for b in builders[:2]
    }

    target_groups = attn_groups[:2]
    for step in range(2):
        slots = torch.arange(16, dtype=torch.int64).reshape(2, 8) + step * 32
        pos = torch.arange(8, dtype=torch.int64)
        qsl = torch.tensor([0, 8], dtype=torch.int32)
        emul.clear()
        meta = _run_build_attn(
            target_groups,
            slots,
            pos,
            qsl,
            num_reqs=1,
            num_actual_reqs=1,
            num_actual_tokens=8,
            num_input_tokens=8,
            seq_lens=torch.tensor([8], dtype=torch.int32),
        )
        assert len(emul.calls_2d) == 1 and not emul.calls_1d
        for b in builders[:2]:
            name = b.layer_names[0]
            assert (meta[name].slot_mapping.data_ptr(), meta[name].flat_slot_mapping.data_ptr()) == bound_ptrs[name]


class _FakeTritonPtr:
    def __init__(self, buf: torch.Tensor, off: torch.Tensor | int = 0) -> None:
        self.buf = buf
        self.off = off

    def __add__(self, delta: torch.Tensor | int) -> _FakeTritonPtr:
        return _FakeTritonPtr(self.buf, self.off + delta)


def _install_real_kernel_cpu_runner(monkeypatch) -> None:
    """Run the actual Python body of ``_build_packed_cache_slot_mapping_kernel`` with real dtype casts."""
    kernel_fn = getattr(
        slot_ops._build_packed_cache_slot_mapping_kernel,
        "fn",
        slot_ops._build_packed_cache_slot_mapping_kernel,
    )
    pids = [0, 0]

    def _where(cond: Any, x: Any, y: Any) -> torch.Tensor:
        c = torch.as_tensor(cond, dtype=torch.bool)
        if isinstance(x, torch.Tensor) and not isinstance(y, torch.Tensor):
            y = torch.tensor(y, dtype=x.dtype)
        elif isinstance(y, torch.Tensor) and not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=y.dtype)
        else:
            x, y = torch.as_tensor(x), torch.as_tensor(y)
        return torch.where(c, x, y)

    def _load(ptr: _FakeTritonPtr, mask: Any = None, other: Any = 0) -> torch.Tensor:
        off = torch.as_tensor(ptr.off, dtype=torch.int64)
        if mask is None:
            assert int(off.min().item()) >= 0 and int(off.max().item()) < ptr.buf.numel()
            return ptr.buf[off]
        m = torch.as_tensor(mask, dtype=torch.bool)
        if bool(m.any().item()):
            active = off[m]
            assert int(active.min().item()) >= 0 and int(active.max().item()) < ptr.buf.numel()
        vals = ptr.buf[torch.where(m, off, 0)]
        return torch.where(m, vals, torch.tensor(other, dtype=vals.dtype))

    def _store(ptr: _FakeTritonPtr, value: Any, mask: Any = None) -> None:
        off = torch.as_tensor(ptr.off, dtype=torch.int64)
        val = torch.as_tensor(value, dtype=ptr.buf.dtype)
        if mask is None:
            ptr.buf[off] = val
            return
        m = torch.as_tensor(mask, dtype=torch.bool)
        if bool(m.any().item()):
            ptr.buf[off[m]] = val[m]

    fake_tl = SimpleNamespace(
        int32=torch.int32,
        int64=torch.int64,
        program_id=lambda axis: torch.tensor(pids[axis], dtype=torch.int32),
        arange=lambda start, end: torch.arange(start, end, dtype=torch.int32),
        cast=lambda x, dtype: torch.as_tensor(x).to(dtype),
        load=_load,
        store=_store,
        where=_where,
        minimum=lambda a, b: torch.minimum(torch.as_tensor(a), torch.as_tensor(b)),
        maximum=lambda a, b: torch.maximum(torch.as_tensor(a), torch.as_tensor(b)),
    )

    def _wrap_arg(arg: Any) -> Any:
        if isinstance(arg, torch.Tensor):
            return _FakeTritonPtr(_flat_view(arg))
        if isinstance(arg, int):
            dtype = torch.int32 if -(1 << 31) <= arg < (1 << 31) else torch.int64
            return torch.tensor(arg, dtype=dtype)
        return arg

    class _Runner:
        def __getitem__(self, grid: tuple[int, int]):
            def _launch(*args: Any, **kwargs: Any) -> None:
                wrapped = [_wrap_arg(a) for a in args]
                for pid0 in range(grid[0]):
                    for pid1 in range(grid[1]):
                        pids[0], pids[1] = pid0, pid1
                        kernel_fn(*wrapped, **kwargs)

            return _launch

    monkeypatch.setattr(slot_ops, "tl", fake_tl)
    monkeypatch.setattr(slot_ops, "_build_packed_cache_slot_mapping_kernel", _Runner())


@pytest.mark.parametrize("compress_ratio", [1, 2])
def test_kernel_validates_int64_row_src_group_ids_in_full_width(monkeypatch, compress_ratio):
    """Wide int64 out-of-range group IDs must not truncate to valid int32 indices."""
    _install_real_kernel_cpu_runner(monkeypatch)
    slots = torch.tensor(
        [
            [1, 3, 5, 7],
            [17, 19, 21, 23],
            [33, 35, 37, 39],
        ],
        dtype=torch.int64,
    )
    num_src_groups, num_tokens, max_tokens, page_size = slots.shape[0], 4, 6, 16
    positions = torch.tensor([1, 3, 5, 7], dtype=torch.int64)
    qsl = torch.tensor([0, num_tokens], dtype=torch.int32)

    # Includes values whose lower 32 bits alias valid group IDs 0 or 1.
    wide_group_ids = [
        0,
        1 << 32,
        -(1 << 32),
        (1 << 32) + 1,
        1,
        -1,
        num_src_groups,
        -(1 << 31),
        1 << 31,
        (1 << 63) - 1,
        -(1 << 63),
        2,
    ]
    src_i64 = torch.tensor(wide_group_ids, dtype=torch.int64)
    coords_pool = torch.full((len(wide_group_ids), max_tokens, 2), -2, dtype=torch.int32)
    flat_pool = torch.full((len(wide_group_ids), max_tokens), -2, dtype=torch.int64)
    coords_pool[:, :num_tokens].fill_(99)
    flat_pool[:, :num_tokens].fill_(99)

    slot_ops.build_packed_cache_slot_mapping_batched(
        slots,
        src_i64,
        positions,
        qsl,
        num_tokens,
        1,
        num_tokens,
        page_size,
        compress_ratio,
        coordinates_output=coords_pool[:, :num_tokens],
        flat_output=flat_pool[:, :num_tokens],
    )

    for row_idx, gid in enumerate(wide_group_ids):
        # Single-group CPU path preserves the full Python integer width.
        single_c = torch.full((1, num_tokens, 2), 99, dtype=torch.int32)
        single_f = torch.full((1, num_tokens), 99, dtype=torch.int64)
        slot_ops.build_packed_cache_slot_mapping_batched(
            slots,
            torch.tensor([gid], dtype=torch.int64),
            positions,
            qsl,
            num_tokens,
            1,
            num_tokens,
            page_size,
            compress_ratio,
            coordinates_output=single_c,
            flat_output=single_f,
        )
        assert torch.equal(coords_pool[row_idx, :num_tokens], single_c[0])
        assert torch.equal(flat_pool[row_idx, :num_tokens], single_f[0])
        if 0 <= gid < num_src_groups:
            ref_c, ref_f = _ref_packed_slot_1d(
                slots[gid], positions, qsl, num_tokens, 1, num_tokens, page_size, compress_ratio
            )
            assert torch.equal(coords_pool[row_idx, :num_tokens], ref_c)
            assert torch.equal(flat_pool[row_idx, :num_tokens], ref_f)
        else:
            assert torch.all(coords_pool[row_idx, :num_tokens] == -1)
            assert torch.all(flat_pool[row_idx, :num_tokens] == -1)
        assert torch.all(coords_pool[row_idx, num_tokens:] == -2)
        assert torch.all(flat_pool[row_idx, num_tokens:] == -2)

    # int32 group IDs must also preserve signed bounds when widened to int64.
    i32_group_ids = [0, -1, num_src_groups, -(1 << 31), (1 << 31) - 1, 2]
    src_i32 = torch.tensor(i32_group_ids, dtype=torch.int32)
    c32 = torch.full((len(i32_group_ids), num_tokens, 2), 99, dtype=torch.int32)
    f32 = torch.full((len(i32_group_ids), num_tokens), 99, dtype=torch.int64)
    slot_ops.build_packed_cache_slot_mapping_batched(
        slots,
        src_i32,
        positions,
        qsl,
        num_tokens,
        1,
        num_tokens,
        page_size,
        compress_ratio,
        coordinates_output=c32,
        flat_output=f32,
    )
    for row_idx, gid in enumerate(i32_group_ids):
        if 0 <= gid < num_src_groups:
            ref_c, ref_f = _ref_packed_slot_1d(
                slots[gid], positions, qsl, num_tokens, 1, num_tokens, page_size, compress_ratio
            )
            assert torch.equal(c32[row_idx], ref_c)
            assert torch.equal(f32[row_idx], ref_f)
        else:
            assert torch.all(c32[row_idx] == -1)
            assert torch.all(f32[row_idx] == -1)


def test_fallback_ordering_never_clobbers_peer_group_row(monkeypatch):
    """Per-group 1D fallback must stay correct regardless of 2D/1D execution order."""
    emul = _install_emulator(monkeypatch)
    b0 = _make_builder("swa", "g0.swa", block_size=16, max_tokens=16, monkeypatch=monkeypatch)
    b1 = _make_builder("swa", "g1.swa", block_size=16, max_tokens=16, monkeypatch=monkeypatch)
    attn_groups = [[_StubGroup(b0.layer_names, b0)], [_StubGroup(b1.layer_names, b1)]]
    batches = dsa_v41.AscendDSAV41MetadataBuilder.init_packed_slot_batches(attn_groups, "cpu")
    assert len(batches) == 1

    all_slots = torch.tensor([[3, 5, 7, 11], [13, 17, 19, 23]], dtype=torch.int64)
    alt_slots = torch.tensor([9, 15, 21, 25], dtype=torch.int64)
    pos = torch.arange(4, dtype=torch.int64)
    qsl = torch.tensor([0, 4, 4], dtype=torch.int32)

    def _make_common(slot_mapping: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
            seq_lens=torch.tensor([4, 0], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([4, 0], dtype=torch.int32),
            num_reqs=2,
            num_actual_tokens=4,
            num_input_tokens=4,
            max_query_len=4,
            max_seq_len=4,
            block_table_tensor=torch.zeros((2, 4), dtype=torch.int32),
            slot_mapping=slot_mapping,
            positions=pos,
        )

    # Order A: Group 0 launches 2D first, then Group 1 fails can_run (non-aliasing slot_mapping)
    # and falls back to 1D -> overwrites only Group 1's disjoint row; Group 0 stays intact.
    emul.clear()
    state_a: dict[object, object] = {}
    m0_a = b0.build(
        0,
        _make_common(all_slots[0]),
        num_actual_reqs=1,
        common_v41_metadata={},
        common_v41_batch_metadata={},
        all_slot_mappings=all_slots,
        packed_slot_state=state_a,
    )
    m1_a = b1.build(
        0,
        _make_common(alt_slots),
        num_actual_reqs=1,
        common_v41_metadata={},
        common_v41_batch_metadata={},
        all_slot_mappings=all_slots,
        packed_slot_state=state_a,
    )
    assert len(emul.calls_2d) == 1 and len(emul.calls_1d) == 1
    assert torch.equal(m0_a.flat_slot_mapping, all_slots[0])
    assert torch.equal(m1_a.flat_slot_mapping, alt_slots)

    # Order B: Group 0 fails can_run FIRST (1D fallback latches _PACKED_SLOT_FALLBACK),
    # then Group 1 passes can_run -> Group 1 must NOT trigger a full-bucket 2D write
    # that would clobber Group 0's already-published row back to all_slots[0].
    emul.clear()
    state_b: dict[object, object] = {}
    m0_b = b0.build(
        0,
        _make_common(alt_slots),
        num_actual_reqs=1,
        common_v41_metadata={},
        common_v41_batch_metadata={},
        all_slot_mappings=all_slots,
        packed_slot_state=state_b,
    )
    m1_b = b1.build(
        0,
        _make_common(all_slots[1]),
        num_actual_reqs=1,
        common_v41_metadata={},
        common_v41_batch_metadata={},
        all_slot_mappings=all_slots,
        packed_slot_state=state_b,
    )
    assert len(emul.calls_2d) == 0 and len(emul.calls_1d) == 2
    assert torch.equal(m0_b.flat_slot_mapping, alt_slots)
    assert torch.equal(m1_b.flat_slot_mapping, all_slots[1])
