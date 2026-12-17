# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_ascend import utils as asc_utils
from vllm_ascend.models.deepseek_v41 import model as dsv41_model
from vllm_ascend.ops.fused_moe import dsv41_guards as guards_mod
from vllm_ascend.ops.fused_moe import fused_moe as fm_mod
from vllm_ascend.ops.fused_moe import prepare_finalize as pf_mod
from vllm_ascend.ops.fused_moe import shared_experts as se_mod
from vllm_ascend.ops.fused_moe import symm_comm as symm_mod
from vllm_ascend.ops.fused_moe import token_dispatcher as td_mod
from vllm_ascend.ops.fused_moe import tp_megamoe as tp_mod
from vllm_ascend.ops.fused_moe.moe_comm_method import MoECommType
from vllm_ascend.ops.fused_moe.prepare_finalize import (
    PrepareAndFinalizeWithAllGather,
    _uneven_dp_all_gather,
)
from vllm_ascend.ops.fused_moe.router.fused_topk_router import (
    DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID,
    AscendFusedTopKRouter,
    deepseek_v4_image_token_mask,
)
from vllm_ascend.ops.fused_moe.token_dispatcher import (
    MoEAllGatherCombineMetadata,
    TokenDispatcherWithAllGather,
)
from vllm_ascend.ops.triton import moe_init_routing_triton as tri_mod
from vllm_ascend.quantization.quant_type import QuantType


def _make_pf(dp_size=8, dp_rank=6, ep_size=1, pcp_size=1, sp=False, tp_size=1):
    moe_config = SimpleNamespace(
        dp_size=dp_size,
        ep_size=ep_size,
        pcp_size=pcp_size,
        is_sequence_parallel=sp,
        tp_group=SimpleNamespace(world_size=tp_size),
        dp_group=SimpleNamespace(
            rank_in_group=dp_rank,
            world_size=dp_size,
            ranks=list(range(dp_size)),
            device_group=None,
        ),
    )
    pf = PrepareAndFinalizeWithAllGather.__new__(PrepareAndFinalizeWithAllGather)
    pf.moe_config = moe_config
    pf.flat_ep = False
    pf._uneven_dp_splits = None
    pf._uneven_dp_offset = 0
    return pf


def _make_packed_ag_fixtures():
    router = AscendFusedTopKRouter.__new__(AscendFusedTopKRouter)
    router.bias_vl = None
    router.scoring_func = "sqrtsoftplus"
    router.renormalize = True
    router.use_grouped_topk = False
    router.custom_routing_function = None
    router.tid2eid = None
    router.capture_fn = None
    router.eplb_state = None

    moe_config = SimpleNamespace(
        dp_size=8,
        pcp_size=1,
        is_sequence_parallel=False,
        num_experts=384,
        experts_per_token=6,
    )
    routed_experts = SimpleNamespace(
        quant_type=QuantType.W4A8MXFP,
        _ascend_moe_lora_context=None,
        apply_router_weight_on_input=False,
        ascend_expert_map=None,
        moe_config=moe_config,
        router=router,
    )
    gate = SimpleNamespace(
        weight=torch.randn((384, 5120), dtype=torch.bfloat16),
        e_score_correction_bias=torch.zeros(384, dtype=torch.float32),
    )
    return routed_experts, gate


class TestDSV41GuardsAndTritonRouting(unittest.TestCase):
    def test_dsv41_model_registration_and_forward_cache(self):
        orig_cache = guards_mod._MODEL_STATE.cache
        orig_flag = guards_mod._MODEL_STATE.flag
        try:
            guards_mod._MODEL_STATE.cache = None
            guards_mod._MODEL_STATE.flag = False

            dsv41_cfg = SimpleNamespace(model_config=SimpleNamespace(hf_config=object()))
            other_cfg = SimpleNamespace(model_config=SimpleNamespace(hf_config=object()))
            no_hf_cfg = SimpleNamespace(model_config=None)

            with (
                patch.object(
                    guards_mod,
                    "is_deepseek_v41",
                    side_effect=lambda hf: hf is dsv41_cfg.model_config.hf_config,
                ),
                patch.object(guards_mod, "get_current_vllm_config_or_none", return_value=dsv41_cfg),
            ):
                self.assertTrue(guards_mod.register_dsv41_model_from_current_config())
                self.assertTrue(guards_mod.is_dsv41_model())

            # Outside set_current_vllm_config (forward / ACLGraph capture), the cached worker flag persists.
            with patch.object(guards_mod, "get_current_vllm_config_or_none", return_value=None):
                self.assertTrue(guards_mod.is_dsv41_model())

            # Switching to a non-DSV4.1 config isolates per config identity.
            with (
                patch.object(guards_mod, "is_deepseek_v41", return_value=False),
                patch.object(guards_mod, "get_current_vllm_config_or_none", return_value=other_cfg),
            ):
                self.assertFalse(guards_mod.is_dsv41_model())

            with patch.object(guards_mod, "get_current_vllm_config_or_none", return_value=no_hf_cfg):
                self.assertFalse(guards_mod.is_dsv41_model())
        finally:
            guards_mod._MODEL_STATE.cache = orig_cache
            guards_mod._MODEL_STATE.flag = orig_flag

    def test_can_use_fast_moe_init_routing_mxfp8_guards(self):
        x_bf16 = torch.empty((8, 5120), dtype=torch.bfloat16)
        x_fp8 = torch.empty((8, 5120), dtype=torch.float8_e4m3fn)
        sf = torch.empty((8, 160), dtype=torch.uint8)
        ids = torch.zeros((8, 6), dtype=torch.int32)

        cases = [
            ("valid_qmode3", True, x_bf16, ids, None, 48, 384, 1, True, [0, 384], 3, torch.float8_e4m3fn, True),
            ("valid_prequant", True, x_fp8, ids, sf, 48, 384, 1, True, [0, 384], -1, None, True),
            ("non_dsv41", False, x_bf16, ids, None, 48, 384, 1, True, [0, 384], 3, None, False),
            ("ep_partial_range", True, x_bf16, ids, None, 48, 384, 1, True, [0, 48], 3, None, False),
            (
                "over_512_pairs",
                True,
                torch.empty((100, 5120), dtype=torch.bfloat16),
                torch.zeros((100, 6), dtype=torch.int32),
                None,
                600,
                384,
                1,
                True,
                [0, 384],
                3,
                None,
                False,
            ),
            ("wrong_ids_dtype", True, x_bf16, ids.to(torch.int64), None, 48, 384, 1, True, [0, 384], 3, None, False),
            (
                "unaligned_h",
                True,
                torch.empty((8, 5100), dtype=torch.bfloat16),
                ids,
                None,
                48,
                384,
                1,
                True,
                [0, 384],
                3,
                None,
                False,
            ),
            ("bad_quant_mode", True, x_bf16, ids, None, 48, 384, 1, True, [0, 384], 1, None, False),
        ]
        for (
            name,
            is_dsv41,
            x,
            topk_ids,
            scale,
            active_num,
            expert_num,
            tok_type,
            tok_flag,
            exp_range,
            qmode,
            act_qtype,
            expected,
        ) in cases:
            with self.subTest(case=name), patch.object(tri_mod, "is_dsv41_model", return_value=is_dsv41):
                got = tri_mod.can_use_fast_moe_init_routing_mxfp8(
                    x,
                    topk_ids,
                    scale=scale,
                    active_num=active_num,
                    expert_num=expert_num,
                    expert_tokens_num_type=tok_type,
                    expert_tokens_num_flag=tok_flag,
                    active_expert_range=exp_range,
                    quant_mode=qmode,
                    act_quant_type=act_qtype,
                )
                self.assertEqual(got, expected)

    def test_can_use_fast_moe_unpermute_guards(self):
        permuted = torch.empty((48, 5120), dtype=torch.bfloat16)
        idx = torch.arange(48, dtype=torch.int32)
        probs = torch.ones((8, 6), dtype=torch.bfloat16)

        cases = [
            ("valid_m8_k6", True, permuted, idx, probs, True),
            ("probs_none", True, permuted, idx, None, False),
            ("non_dsv41", False, permuted, idx, probs, False),
            (
                "m_over_64",
                True,
                torch.empty((65 * 6, 5120), dtype=torch.bfloat16),
                torch.arange(65 * 6, dtype=torch.int32),
                torch.ones((65, 6), dtype=torch.bfloat16),
                False,
            ),
            ("unaligned_h", True, torch.empty((48, 1024), dtype=torch.bfloat16), idx, probs, False),
            ("wrong_probs_dtype", True, permuted, idx, probs.to(torch.float32), False),
        ]
        for name, is_dsv41, p_tok, s_idx, pr, expected in cases:
            with self.subTest(case=name), patch.object(tri_mod, "is_dsv41_model", return_value=is_dsv41):
                self.assertEqual(tri_mod.can_use_fast_moe_unpermute(p_tok, s_idx, pr), expected)


class TestTpFusedMlpAndUnevenDp(unittest.TestCase):
    def test_tp_fused_mlp_fake_tensor_meta(self):
        if not tp_mod._has_tp_fused_mlp_op():
            self.skipTest("npu_tp_moe_fused_mlp custom op not built")

        e_cnt, n_rows, hidden = 8, 64, 5120
        with FakeTensorMode():
            x = torch.empty((n_rows, hidden), dtype=torch.float8_e4m3fn)
            x_sf = torch.empty((n_rows, hidden // 64), dtype=torch.int16)
            counts = torch.empty((e_cnt,), dtype=torch.int64)
            w13 = torch.empty((e_cnt, 5, 10, 128, 256), dtype=torch.uint8)
            w13_sf = torch.empty((e_cnt, 5, 10, 128, 16), dtype=torch.uint8)
            w2 = torch.empty((e_cnt, 20, 9, 256, 16), dtype=torch.uint8)
            w2_sf = torch.empty((e_cnt, 20, 256, 10), dtype=torch.uint8)
            inter_fp8 = torch.empty((2048 * 5 * 32 * 64,), dtype=torch.uint8)
            inter_sf = torch.empty((2048 * 5 * 64,), dtype=torch.uint8)
            meta_buf = torch.empty((230912,), dtype=torch.int64)

            out_new = torch.ops._C_ascend.npu_tp_moe_fused_mlp(
                x, x_sf, counts, w13, w13_sf, w2, w2_sf, inter_fp8, inter_sf, meta_buf, 10.0
            )
            self.assertEqual(out_new.shape, (n_rows, hidden))
            self.assertEqual(out_new.dtype, torch.bfloat16)

            prealloc = torch.empty((n_rows, hidden), dtype=torch.bfloat16)
            out_inplace = torch.ops._C_ascend.npu_tp_moe_fused_mlp(
                x, x_sf, counts, w13, w13_sf, w2, w2_sf, inter_fp8, inter_sf, meta_buf, 10.0, prealloc
            )
            self.assertIs(out_inplace, prealloc)

    def test_run_tp_fused_mlp_single_vs_chunked_inplace_out(self):
        calls: list[tuple[int, bool, Any]] = []

        def fake_op(x, x_sf, counts, w13, w13_sf, w2, w2_sf, inter_fp8, inter_sf, meta_buf, clamp, out=None):
            calls.append((int(x.shape[0]), out is not None, out))
            if out is not None:
                out.fill_(1.0)
                return out
            return torch.ones((x.shape[0], x.shape[1]), dtype=torch.bfloat16)

        fake_c_ascend = SimpleNamespace(npu_tp_moe_fused_mlp=fake_op)
        fake_ws = (
            torch.empty(1, dtype=torch.uint8),
            torch.empty(1, dtype=torch.uint8),
            torch.empty(1, dtype=torch.int64),
        )

        def make_input(num_experts: int, num_rows: int, counts_vals: list[int]):
            hidden = 64
            layer = SimpleNamespace(
                _tp_fused_mlp_cfg=(num_experts, hidden, 288),
                w13_weight=SimpleNamespace(data=torch.empty((num_experts, 1), dtype=torch.uint8)),
                w13_weight_scale=SimpleNamespace(data=torch.empty((num_experts, 1), dtype=torch.uint8)),
                w2_weight=SimpleNamespace(data=torch.empty((num_experts, 1), dtype=torch.uint8)),
                w2_weight_scale=SimpleNamespace(data=torch.empty((num_experts, 1), dtype=torch.uint8)),
            )
            return SimpleNamespace(
                layer=layer,
                hidden_states=torch.empty((num_rows, hidden), dtype=torch.float8_e4m3fn),
                dynamic_scale=torch.empty((num_rows, hidden // 64, 2), dtype=torch.uint8),
                group_list=torch.tensor(counts_vals, dtype=torch.int64),
                group_list_type=1,
                swiglu_limit=10.0,
            )

        with (
            patch.object(torch.ops, "_C_ascend", fake_c_ascend, create=True),
            patch.object(tp_mod, "_ensure_workspace", return_value=fake_ws),
        ):
            # Single-shot for N=24576, E=384 (384 + 767 = 1151 <= 2048)
            calls.clear()
            out_single = tp_mod.run_tp_fused_mlp(make_input(384, 24576, [64] * 384))
            self.assertEqual(out_single.shape, (24576, 64))
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], 24576)
            self.assertFalse(calls[0][1])

            # Chunked for N=70000 > _MAX_SINGLE_ROW_START: in-place output slices
            calls.clear()
            out_chunked = tp_mod.run_tp_fused_mlp(make_input(4, 70000, [20000, 20000, 20000, 10000]))
            self.assertEqual(out_chunked.shape, (70000, 64))
            self.assertGreaterEqual(len(calls), 2)
            self.assertTrue(all(used_out for _, used_out, _ in calls))
            self.assertEqual(sum(n for n, _, _ in calls), 70000)
            self.assertTrue(bool(torch.all(out_chunked == 1.0)))

            # Hot single expert > _MAX_ACTIVE_BLOCKS * _BLOCK_M: splits in-place
            calls.clear()
            out_hot = tp_mod.run_tp_fused_mlp(make_input(2, 70000, [68000, 2000]))
            self.assertEqual(out_hot.shape, (70000, 64))
            self.assertEqual(len(calls), 3)
            self.assertTrue(all(used_out for _, used_out, _ in calls))
            self.assertEqual(sum(n for n, _, _ in calls), 70000)
            self.assertTrue(bool(torch.all(out_hot == 1.0)))

    def test_resolve_uneven_dp_splits_guards(self):
        pf = _make_pf(dp_size=8, dp_rank=6)
        splits_uneven = [1, 1, 1, 1, 1, 1, 4096, 1]
        extra_ctx = SimpleNamespace(in_profile_run=False, capturing=False, max_tokens_across_dp=4096)
        fwd_ctx = SimpleNamespace(dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor(splits_uneven)))
        x_heavy = torch.empty((4096, 16), dtype=torch.bfloat16)

        with (
            patch.object(pf_mod, "is_forward_context_available", return_value=True),
            patch.object(pf_mod, "_EXTRA_CTX", extra_ctx),
            patch.object(pf_mod, "get_forward_context", return_value=fwd_ctx),
            patch.object(pf_mod, "is_dsv41_model", return_value=True),
        ):
            self.assertEqual(pf._resolve_uneven_dp_splits(x_heavy), (splits_uneven, 6))

            with patch.object(pf_mod, "is_dsv41_model", return_value=False):
                self.assertIsNone(pf._resolve_uneven_dp_splits(x_heavy))

            with patch.object(pf_mod, "is_forward_context_available", return_value=False):
                self.assertIsNone(pf._resolve_uneven_dp_splits(x_heavy))

            extra_ctx.in_profile_run = True
            self.assertIsNone(pf._resolve_uneven_dp_splits(x_heavy))
            extra_ctx.in_profile_run = False

            extra_ctx.capturing = True
            self.assertIsNone(pf._resolve_uneven_dp_splits(x_heavy))
            extra_ctx.capturing = False

            # Decode (max_tok <= 64) and balanced prefill (>75% filled) stay on standard path
            fwd_ctx.dp_metadata.num_tokens_across_dp_cpu = torch.tensor([1, 1, 1, 1, 1, 1, 6, 1])
            self.assertIsNone(pf._resolve_uneven_dp_splits(torch.empty((6, 16))))

            fwd_ctx.dp_metadata.num_tokens_across_dp_cpu = torch.tensor([4096] * 7 + [1])
            self.assertIsNone(pf._resolve_uneven_dp_splits(x_heavy))

            # Local row count mismatch
            fwd_ctx.dp_metadata.num_tokens_across_dp_cpu = torch.tensor(splits_uneven)
            self.assertIsNone(pf._resolve_uneven_dp_splits(torch.empty((10, 16))))

            # Ineligible topologies
            for name, bad_pf in [
                ("dp1", _make_pf(dp_size=1, dp_rank=0)),
                ("ep8", _make_pf(ep_size=8)),
                ("tp8", _make_pf(tp_size=8)),
                ("sp", _make_pf(sp=True)),
                ("pcp2", _make_pf(pcp_size=2)),
            ]:
                with self.subTest(topology=name):
                    self.assertIsNone(bad_pf._resolve_uneven_dp_splits(x_heavy))

    def test_uneven_dp_all_gather_broadcast_and_fallback(self):
        splits = [1, 2, 100, 0]
        rank_tensors = [
            torch.full((1, 4), 10.0),
            torch.full((2, 4), 20.0),
            torch.arange(400, dtype=torch.float32).view(100, 4),
            torch.empty((0, 4), dtype=torch.float32),
        ]
        broadcast_calls: list[tuple[int, tuple[int, ...]]] = []

        def fake_broadcast(dst, src, group=None):
            broadcast_calls.append((src, tuple(dst.shape)))
            dst.copy_(rank_tensors[src])

        def fake_all_gather(small_in, dim=0):
            small_max = small_in.shape[0]
            parts = []
            for r, s in enumerate(splits):
                buf = torch.zeros((small_max, 4), dtype=small_in.dtype)
                if r != 2 and s > 0:
                    buf[:s].copy_(rank_tensors[r])
                parts.append(buf)
            return torch.cat(parts, dim=0)

        dp_group = SimpleNamespace(
            rank_in_group=1,
            world_size=4,
            ranks=[0, 1, 2, 3],
            device_group="g",
            all_gather=fake_all_gather,
        )
        with patch.object(pf_mod.dist, "broadcast", side_effect=fake_broadcast):
            out = _uneven_dp_all_gather(rank_tensors[1], splits, dp_group)
        self.assertEqual(broadcast_calls, [(2, (100, 4))])
        self.assertTrue(torch.equal(out, torch.cat(rank_tensors, dim=0)))

        splits_3 = [100, 100, 100, 1]
        uneven_called: list[list[int]] = []

        def fake_uneven(out_t, in_t, output_split_sizes, group=None):
            uneven_called.append(list(output_split_sizes))
            out_t.fill_(7.0)

        with patch.object(pf_mod.torch_npu.distributed, "all_gather_into_tensor_uneven", side_effect=fake_uneven):
            out2 = _uneven_dp_all_gather(torch.zeros((100, 4)), splits_3, dp_group)
        self.assertEqual(uneven_called, [splits_3])
        self.assertEqual(out2.shape, (301, 4))
        self.assertTrue(bool(torch.all(out2 == 7.0)))

    def test_prepare_finalize_uneven_dp_lifecycle(self):
        pf = _make_pf(dp_size=4, dp_rank=2)
        splits = [1, 1, 100, 1]
        pf._uneven_dp_splits = splits
        pf._uneven_dp_offset = 2
        pf.num_tokens = 100

        seen: dict[str, Any] = {}

        def fake_ag(x, sp, grp):
            seen["shape"] = tuple(x.shape)
            seen["splits"] = sp
            return torch.arange(sum(sp), dtype=x.dtype)

        with patch.object(pf_mod, "_uneven_dp_all_gather", side_effect=fake_ag):
            ids_out = pf.all_gather_input_ids(torch.arange(120, dtype=torch.int64))
        self.assertEqual(seen, {"shape": (100,), "splits": splits})
        self.assertEqual(ids_out.shape, (103,))

        reduced: list[tuple[Any, tuple[int, ...]]] = []

        def fake_all_reduce(tensor, op, group=None):
            reduced.append((op, tuple(tensor.shape)))
            tensor.mul_(2.0)

        gathered = torch.arange(103 * 8, dtype=torch.float32).view(103, 8)
        expected = gathered[2:102] * 2.0
        with patch.object(pf_mod.dist, "all_reduce", side_effect=fake_all_reduce):
            res = pf._finalize_with_dp_group(gathered, reduce_results=True)
        self.assertEqual(reduced, [(pf_mod.dist.ReduceOp.SUM, (103, 8))])
        self.assertTrue(torch.equal(res, expected))
        self.assertTrue(res.is_contiguous())
        self.assertIsNone(pf._uneven_dp_splits)
        self.assertEqual(pf._uneven_dp_offset, 0)


class TestSymmCommAndSharedOverlap(unittest.TestCase):
    def test_ensure_symm_comm_initialized_and_ag_dispatch_guards(self):
        orig_active = symm_mod._RUNTIME_STATE.has_active_symm_ag_dispatch
        try:
            symm_mod._RUNTIME_STATE.has_active_symm_ag_dispatch = False
            dp_group = SimpleNamespace(device_group=MagicMock())
            dp_group.device_group.rank.return_value = 0
            dp_group.device_group.size.return_value = 8
            dp_group.device_group._get_backend.return_value.get_hccl_comm_name.return_value = "hccl_dp0"
            dp_group._dsv41_symm_hccl_probed = True

            moe_cfg = SimpleNamespace(
                ep_size=1,
                dp_size=8,
                pcp_size=1,
                is_sequence_parallel=False,
                hidden_dim=5120,
                experts_per_token=6,
                dp_group=dp_group,
            )

            # Ineligible non-DSV4.1 returns None
            with patch.object(symm_mod, "is_dsv41_model", return_value=False):
                self.assertIsNone(symm_mod.ensure_symm_comm_initialized(moe_cfg))

            # Valid topology allocates SymmBuffer once and caches result
            created_handles: list[Any] = []

            class FakeSymmBuffer:
                def __init__(self, rank, num_ranks, comm_name, total_bytes):
                    self.buffer_ptrs = [0x100000 + i * 0x1000000 for i in range(num_ranks)]
                    created_handles.append((rank, num_ranks, comm_name, total_bytes))

            fake_dg = SimpleNamespace(_C=SimpleNamespace(SymmBuffer=FakeSymmBuffer))
            with (
                patch.object(symm_mod, "is_dsv41_model", return_value=True),
                patch.object(symm_mod, "_has_ag_dispatch_op", return_value=True),
                patch.object(symm_mod, "_has_rs_op", return_value=True),
                patch("vllm_ascend.third_party.deepgemm.load_deepgemm", return_value=fake_dg),
                patch.object(torch.npu, "synchronize"),
                patch.object(symm_mod.dist, "barrier"),
            ):
                ctx = symm_mod.ensure_symm_comm_initialized(moe_cfg)
                self.assertIsNotNone(ctx)
                assert ctx is not None
                self.assertEqual(ctx.rank_idx, 0)
                self.assertEqual(ctx.num_ranks, 8)
                self.assertIsNotNone(ctx.ag_disp_peer_ptrs)
                self.assertEqual(len(ctx.rs_peer_ptrs), 8)
                self.assertTrue(all(r > a for r, a in zip(ctx.rs_peer_ptrs, ctx.ag_disp_peer_ptrs or [])))
                self.assertTrue(symm_mod.has_active_symm_ag_dispatch())

                # Second call returns cached context without reallocating SymmBuffer
                ctx2 = symm_mod.ensure_symm_comm_initialized(moe_cfg)
                self.assertIs(ctx2, ctx)
                self.assertEqual(len(created_handles), 1)

                # Boundary guards on get_symm_comm_for_ag_dispatch
                self.assertIs(
                    symm_mod.get_symm_comm_for_ag_dispatch(
                        moe_cfg, hidden_dim=5120, top_k=6, num_experts=384, m_pad=64
                    ),
                    ctx,
                )
                self.assertIsNone(
                    symm_mod.get_symm_comm_for_ag_dispatch(
                        moe_cfg, hidden_dim=5120, top_k=6, num_experts=513, m_pad=6
                    )
                )
                self.assertIsNone(
                    symm_mod.get_symm_comm_for_ag_dispatch(
                        moe_cfg, hidden_dim=5120, top_k=6, num_experts=384, m_pad=65
                    )
                )
        finally:
            symm_mod._RUNTIME_STATE.has_active_symm_ag_dispatch = orig_active

    def test_symm_ag_dispatch_uses_prequantized_inputs(self):
        ctx = symm_mod.SymmCommContext(
            rank_idx=0,
            num_ranks=8,
            max_m_pad=64,
            hidden=5120,
            top_k=6,
            handle=None,
            ag_disp_peer_ptrs=[100 + i for i in range(8)],
            rs_peer_ptrs=[200 + i for i in range(8)],
        )
        x_fp8 = torch.empty((4, 5120), dtype=torch.float8_e4m3fn)
        x_sf = torch.empty((4, 160), dtype=torch.uint8)
        ids = torch.zeros((4, 6), dtype=torch.int32)
        wts = torch.ones((4, 6), dtype=torch.float32)
        fake_ret = (
            torch.empty((192, 5120), dtype=torch.float8_e4m3fn),
            torch.empty((192, 160), dtype=torch.uint8),
            torch.arange(192, dtype=torch.int32),
            torch.zeros(384, dtype=torch.int64),
            torch.ones((32, 6), dtype=torch.bfloat16),
        )
        captured: list[tuple[Any, ...]] = []

        def fake_op(*args):
            captured.append(args)
            return fake_ret

        fake_ops = SimpleNamespace(_C_ascend=SimpleNamespace(npu_symm_ag_dispatch=fake_op))
        with patch.object(symm_mod.torch, "ops", fake_ops):
            sorted_x, exp_idx, exp_cnt, dyn_sf, wts_bf16 = symm_mod.symm_ag_dispatch(
                ctx,
                torch.empty((4, 5120), dtype=torch.bfloat16),
                ids,
                wts,
                m_pad=4,
                num_experts=384,
                prequantized_mx=(x_fp8, x_sf),
            )
        self.assertEqual(len(captured), 1)
        self.assertIs(captured[0][0], x_fp8)
        self.assertIs(captured[0][1], x_sf)
        self.assertIs(sorted_x, fake_ret[0])
        self.assertIs(dyn_sf, fake_ret[1])
        self.assertIs(exp_idx, fake_ret[2])
        self.assertIs(exp_cnt, fake_ret[3])
        self.assertIs(wts_bf16, fake_ret[4])

    def test_token_combine_without_async_flag_skips_shared_fusion(self):
        dispatcher = TokenDispatcherWithAllGather.__new__(TokenDispatcherWithAllGather)
        dispatcher.num_experts = 384
        dispatcher.num_experts_local = 384

        symm_ctx = SimpleNamespace(num_ranks=8, top_k=6, hidden=16)
        m_pad, m_loc = 2, 2
        m_global = symm_ctx.num_ranks * m_pad

        shared_out = torch.randn(m_loc, symm_ctx.hidden, dtype=torch.bfloat16)
        shared_evt = MagicMock()
        dispatcher._symm_unpermute_rs_cfg = (symm_ctx, m_pad, m_loc, None)
        dispatcher._symm_early_shared_out = (shared_out, shared_evt)

        mock_stream = MagicMock()
        captured: dict[str, Any] = {}

        def fake_symm_rs(ctx, x, idx, probs, *, m_pad, m_loc, shared_out):
            captured["shared_out"] = shared_out
            return torch.zeros(m_loc, ctx.hidden, dtype=torch.bfloat16)

        hidden = torch.randn(m_global * symm_ctx.top_k, symm_ctx.hidden, dtype=torch.bfloat16)
        metadata = MoEAllGatherCombineMetadata(
            topk_weights=torch.ones(m_global, symm_ctx.top_k, dtype=torch.bfloat16),
            expanded_row_idx=torch.arange(m_global * symm_ctx.top_k, dtype=torch.int32),
            restore_shape=torch.Size((m_global, symm_ctx.hidden)),
        )
        with (
            patch.object(torch.npu, "current_stream", return_value=mock_stream),
            patch.object(td_mod, "symm_unpermute_reduce_scatter", side_effect=fake_symm_rs),
        ):
            out = dispatcher.token_combine(hidden, metadata, bias=None)
        self.assertEqual(out.shape, (m_loc, symm_ctx.hidden))
        self.assertTrue(dispatcher._symm_rs_completed)
        self.assertFalse(dispatcher._symm_rs_fused_shared)
        mock_stream.wait_event.assert_not_called()
        self.assertIsNone(captured["shared_out"])

    def test_token_combine_route_a_async_shared_flag(self):
        disp = TokenDispatcherWithAllGather.__new__(TokenDispatcherWithAllGather)
        disp.num_experts = 384
        disp.num_experts_local = 384

        symm_ctx = SimpleNamespace(num_ranks=8, rank_idx=0, hidden=64, top_k=6, max_m_pad=64)
        async_flag = torch.zeros(16, dtype=torch.int64)
        disp._symm_unpermute_rs_cfg = (symm_ctx, 4, 4, async_flag)
        disp._symm_rs_completed = False
        disp._symm_rs_fused_shared = False

        shared_out = torch.ones((4, 64), dtype=torch.bfloat16)
        shared_evt = MagicMock()
        recorded_streams: list[Any] = []
        disp._symm_early_shared_out = (shared_out, shared_evt)

        events_order: list[tuple[Any, ...]] = []
        mock_stream = MagicMock()
        mock_stream.wait_event.side_effect = lambda e: events_order.append(("wait_event", e))

        def fake_rs(ctx, h, ridx, wts, *, m_pad, m_loc, shared_out=None, shared_ready_flag=None):
            events_order.append(("rs", shared_out is not None, shared_ready_flag is async_flag))
            return torch.zeros((m_loc, ctx.hidden), dtype=torch.bfloat16)

        hidden = torch.zeros((32 * 6, 64), dtype=torch.bfloat16)
        meta = MoEAllGatherCombineMetadata(
            topk_weights=torch.ones((32, 6), dtype=torch.float32),
            expanded_row_idx=torch.arange(32 * 6, dtype=torch.int32),
            restore_shape=(32, 64),
        )
        with (
            patch.object(shared_out, "record_stream", side_effect=recorded_streams.append),
            patch.object(torch.npu, "current_stream", return_value=mock_stream),
            patch.object(td_mod, "symm_unpermute_reduce_scatter", side_effect=fake_rs),
        ):
            out = disp.token_combine(hidden, meta)
        self.assertEqual(out.shape, (4, 64))
        self.assertTrue(disp._symm_rs_completed)
        self.assertTrue(disp._symm_rs_fused_shared)
        self.assertEqual(recorded_streams, [mock_stream])
        self.assertEqual(events_order, [("rs", True, True), ("wait_event", shared_evt)])

    def test_prepare_packed_ag_router_and_milestones_reuses_shared_quant(self):
        runner = fm_mod.AscendMoERunner.__new__(fm_mod.AscendMoERunner)
        torch.nn.Module.__init__(runner)

        hidden = torch.randn(4, 64, dtype=torch.bfloat16)
        router_logits = torch.empty((4, 8), dtype=torch.float32)
        q_x = torch.empty((4, 64), dtype=torch.float8_e4m3fn)
        q_s = torch.empty((4, 2), dtype=torch.uint8)
        quant_evt = MagicMock()
        shared_in_evt = MagicMock()
        router_out_evt = MagicMock()
        evts = iter([shared_in_evt, router_out_evt])

        prepared_exec = SimpleNamespace(gate_up_input=(q_x, q_s), gate_up_input_ready=quant_evt)
        submitted_gate_up = object()
        local_topk = (torch.zeros((4, 6), dtype=torch.int32), torch.ones((4, 6), dtype=torch.float32))

        prep_mock = MagicMock(return_value=prepared_exec)
        enq_mock = MagicMock(return_value=submitted_gate_up)
        mock_stream = MagicMock()

        runner.ascend_shared_experts = SimpleNamespace(  # type: ignore[assignment]
            multistream_overlap=True,
            prepare_for_router_overlap=prep_mock,
            enqueue_gate_up_after_router=enq_mock,
        )
        with (
            patch.object(runner, "_compute_local_topk_for_packed_ag", return_value=local_topk),
            patch.object(fm_mod, "maybe_record_event", side_effect=lambda: next(evts)),
            patch.object(fm_mod.torch.npu, "current_stream", return_value=mock_stream),
        ):
            out = runner._prepare_packed_ag_router_and_milestones(
                fm_mod.PreparedSharedExpertInput(hidden),
                hidden,
                router_logits,
                input_ids=None,
                image_token_mask=None,
            )
        self.assertEqual(out, (router_logits, shared_in_evt, router_out_evt, submitted_gate_up, local_topk, (q_x, q_s)))
        prep_mock.assert_called_once_with(
            fm_mod.PreparedSharedExpertInput(hidden),
            shared_in_evt,
            record_quant_ready=True,
        )
        mock_stream.wait_event.assert_called_once_with(quant_evt)
        enq_mock.assert_called_once_with(prepared_exec, router_out_evt)

    def test_should_use_async_shared_add_in_symm_rs_guards(self):
        cases = [
            ("all_enabled", True, True, True, True, True),
            ("tp_mlp_off", False, True, True, True, False),
            ("non_dsv41", True, False, True, True, False),
            ("no_sdma_op", True, True, True, False, False),
        ]
        for name, tp_active, is_dsv41, has_rs, has_sdma, expected in cases:
            with (
                self.subTest(case=name),
                patch.object(symm_mod, "is_dsv41_model", return_value=is_dsv41),
                patch.object(symm_mod, "_has_rs_op", return_value=has_rs),
                patch.object(symm_mod, "_has_sdma_signal_op", return_value=has_sdma),
            ):
                self.assertEqual(symm_mod.should_use_async_shared_add_in_symm_rs(tp_active), expected)

    def test_enqueue_finish_after_event_emits_sdma_signal(self):
        se = se_mod.AscendSharedExperts.__new__(se_mod.AscendSharedExperts)
        se.multistream_overlap = True

        signal_calls: list[tuple[Any, Any]] = []
        mock_stream = MagicMock()
        mock_evt = MagicMock()
        mock_stream.record_event.return_value = mock_evt

        flag = torch.zeros(16, dtype=torch.int64)
        one = torch.ones(16, dtype=torch.int64)

        with (
            patch.object(se_mod, "npu_stream_switch", side_effect=lambda stream, enabled=True: nullcontext()),
            patch.object(se_mod, "shared_experts_calculation_stream", return_value=MagicMock()),
            patch.object(torch.npu, "current_stream", return_value=mock_stream),
            patch.object(
                torch.ops._C_ascend,
                "npu_sdma_signal_flag",
                side_effect=lambda f, o: signal_calls.append((f, o)),
                create=True,
            ),
        ):
            with patch.object(se, "_finish_shared_mlp", return_value=torch.zeros((4, 64), dtype=torch.bfloat16)):
                out, evt = se.enqueue_finish_after_event(MagicMock(), None, signal_flag=flag, signal_one=one)
            self.assertEqual(out.shape, (4, 64))
            self.assertIs(evt, mock_evt)
            self.assertEqual(len(signal_calls), 1)
            self.assertIs(signal_calls[0][0], flag)
            self.assertIs(signal_calls[0][1], one)

            signal_calls.clear()
            with patch.object(se, "_finish_shared_mlp", return_value=torch.zeros((0, 64), dtype=torch.bfloat16)):
                out0, _ = se.enqueue_finish_after_event(MagicMock(), None, signal_flag=flag, signal_one=one)
            self.assertEqual(out0.shape, (0, 64))
            self.assertEqual(signal_calls, [])

    def test_can_use_packed_mxfp8_allgather_unlocks_symm_ag_dispatch_above_512_pairs(self):
        routed_experts, gate = _make_packed_ag_fixtures()
        x_48 = torch.randn((48, 5120), dtype=torch.bfloat16)
        x_6 = torch.randn((6, 5120), dtype=torch.bfloat16)

        with patch.object(symm_mod, "is_dsv41_model", return_value=True):
            # m_pad=48, dp=8, top_k=6 -> 2304 pairs (>512 Triton cap, <=3072 symm_ag_dispatch cap)
            with patch.object(symm_mod, "get_symm_comm_for_ag_dispatch", return_value=object()):
                self.assertTrue(
                    symm_mod.can_use_packed_mxfp8_allgather(
                        routed_experts,
                        gate,
                        x_48,
                        moe_comm_type=MoECommType.ALLGATHER,
                        max_tokens_across_dp=48,
                        in_profile_run=False,
                    )
                )

            # Without symm_ag_dispatch available, both large and small batches return False
            with patch.object(symm_mod, "get_symm_comm_for_ag_dispatch", return_value=None):
                for name, x_in, m_pad in [("m48", x_48, 48), ("m6", x_6, 6)]:
                    with self.subTest(case=name):
                        self.assertFalse(
                            symm_mod.can_use_packed_mxfp8_allgather(
                                routed_experts,
                                gate,
                                x_in,
                                moe_comm_type=MoECommType.ALLGATHER,
                                max_tokens_across_dp=m_pad,
                                in_profile_run=False,
                            )
                        )

    def test_symm_comm_and_tp_megamoe_delegate_enable_custom_op(self):
        calls: list[str] = []

        def _fake_enable_custom_op() -> bool:
            calls.append("enable")
            return False

        fake_ops = SimpleNamespace(_C_ascend=SimpleNamespace())
        with (
            patch.object(asc_utils, "enable_custom_op", side_effect=_fake_enable_custom_op),
            patch.object(torch.compiler, "is_compiling", return_value=False),
            patch.object(symm_mod.torch, "ops", fake_ops),
            patch.object(tp_mod.torch, "ops", fake_ops),
        ):
            self.assertFalse(symm_mod._has_ag_dispatch_op())
            self.assertFalse(tp_mod._has_tp_fused_mlp_op())
        self.assertEqual(calls, ["enable", "enable"])

    def test_prepare_mega_gate_image_mask_and_symm_forwarding(self):
        cfg = SimpleNamespace(vision_n_layers=1, image_sentinel_base_id=DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID)
        input_ids = torch.tensor(
            [10, DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID, 20, DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID + 1]
        )

        with patch.object(dsv41_model, "is_deepgemm_mega_moe_requested", return_value=False):
            with patch.object(dsv41_model, "has_active_symm_ag_dispatch", return_value=False):
                self.assertIsNone(dsv41_model.prepare_mega_gate_image_mask(input_ids, cfg))

            with patch.object(dsv41_model, "has_active_symm_ag_dispatch", return_value=True):
                mask = dsv41_model.prepare_mega_gate_image_mask(input_ids, cfg)
            expected = deepseek_v4_image_token_mask(input_ids, DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID)
            self.assertIsNotNone(mask)
            assert mask is not None
            self.assertTrue(torch.equal(mask, expected))

        moe = dsv41_model.DeepseekV41MoE.__new__(dsv41_model.DeepseekV41MoE)
        torch.nn.Module.__init__(moe)
        moe.is_sequence_parallel = False
        moe.tp_size = 1
        moe.shared_experts = None
        moe.routed_scaling_factor = 1.0
        received: dict[str, Any] = {}

        class FakeExperts:
            is_internal_router = True

            def __call__(self, *, hidden_states, router_logits, input_ids=None, **kwargs):
                received.clear()
                received.update(kwargs)
                return hidden_states

        moe.experts = FakeExperts()  # type: ignore[assignment]
        x = torch.zeros((4, 8), dtype=torch.bfloat16)
        moe.forward(x, input_ids=input_ids, image_token_mask=mask)
        self.assertIs(received.get("image_token_mask"), mask)
        moe.forward(x, input_ids=input_ids)
        self.assertNotIn("image_token_mask", received)

        fwd_kwargs: dict[str, Any] = {}

        class FakeLayer:
            def _forward_impl(self, h, r, s, ids, *, image_token_mask=None, allow_symm_fused_shared=False):
                fwd_kwargs["image_token_mask"] = image_token_mask
                fwd_kwargs["allow_symm_fused_shared"] = allow_symm_fused_shared
                return None, h

        with (
            patch.object(fm_mod, "_resolve_layer_name", side_effect=lambda name: name),
            patch.object(fm_mod, "get_layer_from_name", return_value=FakeLayer()),
        ):
            out = fm_mod._ascend_moe_forward_symm_combined(x, x, None, input_ids, "layer0", 0, mask)
        self.assertIs(out, x)
        self.assertEqual(fwd_kwargs, {"image_token_mask": mask, "allow_symm_fused_shared": True})
        fake_out = fm_mod._ascend_moe_forward_symm_combined_fake(x, x, None, input_ids, "layer0", 0, mask)
        self.assertEqual(fake_out.shape, x.shape)
        self.assertEqual(fake_out.dtype, x.dtype)

    def test_symm_unpermute_rs_async_shared_reserves_aiv_blocks(self):
        captured: list[tuple[Any, ...]] = []

        def fake_op(*args):
            captured.append(args)
            return torch.zeros((4, 64), dtype=torch.bfloat16)

        ctx = symm_mod.SymmCommContext(
            rank_idx=0,
            num_ranks=8,
            max_m_pad=64,
            hidden=64,
            top_k=6,
            handle=None,
            ag_disp_peer_ptrs=None,
            rs_peer_ptrs=[100 + i for i in range(8)],
        )
        permuted = torch.zeros((32 * 6, 64), dtype=torch.bfloat16)
        indices = torch.arange(32 * 6, dtype=torch.int32)
        probs = torch.ones((32, 6), dtype=torch.bfloat16)
        shared_out = torch.zeros((4, 64), dtype=torch.bfloat16)
        flag = torch.zeros(16, dtype=torch.int64)

        fake_ops = SimpleNamespace(_C_ascend=SimpleNamespace(npu_symm_unpermute_rs_add=fake_op))
        with patch.object(symm_mod.torch, "ops", fake_ops):
            symm_mod.symm_unpermute_reduce_scatter(
                ctx,
                permuted,
                indices,
                probs,
                m_pad=4,
                m_loc=4,
                shared_out=shared_out,
                shared_ready_flag=flag,
            )
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0][10], 56)
        self.assertIs(captured[0][11], flag)


    def test_packed_ag_reuses_prepared_linear_input_from_shared_stream(self):
        from vllm_ascend.ops.fused_moe import fused_moe as fm_mod
        from vllm_ascend.ops.fused_moe.shared_experts import PreparedSharedExpertExecution
        from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

        hidden = torch.zeros((4, 64), dtype=torch.bfloat16)
        q_x = torch.zeros((4, 64), dtype=torch.float8_e4m3fn)
        q_scale = torch.zeros((4, 2), dtype=torch.uint8)
        ready_evt = SimpleNamespace(name="quant_ready")
        prepared_exec = PreparedSharedExpertExecution(
            hidden_states=hidden,
            gate_up_input=PreparedLinearInput(q_x, q_scale, torch.bfloat16),
            local_dp_metadata=None,
            gate_up_input_ready=ready_evt,
        )

        waited: list[Any] = []
        fake_stream = SimpleNamespace(wait_event=lambda e: waited.append(e))
        runner = fm_mod.AscendMoERunner.__new__(fm_mod.AscendMoERunner)
        runner._prepare_shared_for_router_overlap = lambda *args, **kwargs: prepared_exec
        runner._compute_local_topk_for_packed_ag = lambda *args, **kwargs: (
            torch.zeros((4, 6), dtype=torch.int32),
            torch.ones((4, 6), dtype=torch.float32),
        )
        runner.ascend_shared_experts = SimpleNamespace(
            enqueue_gate_up_after_router=lambda prep, evt: SimpleNamespace(prep=prep, evt=evt)
        )

        with (
            patch.object(fm_mod, "maybe_record_event", return_value="evt"),
            patch.object(fm_mod.torch.npu, "current_stream", return_value=fake_stream),
        ):
            _, _, _, _, _, shared_prequant = runner._prepare_packed_ag_router_and_milestones(
                SimpleNamespace(), hidden, hidden
            )

        self.assertIsNotNone(shared_prequant)
        assert shared_prequant is not None
        self.assertIs(shared_prequant[0], q_x)
        self.assertIs(shared_prequant[1], q_scale)
        self.assertEqual(waited, [ready_evt])

    def test_w8a8_mxfp_shared_activation_fuses_dsv41_clamped_swiglu(self):
        from vllm_ascend.ops.activation import AscendSiluAndMulWithClamp
        from vllm_ascend.ops.fused_moe import shared_experts as se_mod
        from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
            AscendW8A8MXFP8DSDynamicLinearMethod,
        )
        from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
        from vllm_ascend.quantization.quant_type import QuantType

        scheme = AscendW8A8MXFP8DSDynamicLinearMethod.__new__(AscendW8A8MXFP8DSDynamicLinearMethod)
        scheme.quant_type = QuantType.W8A8MXFP
        scheme.dynamic_mx_quant_scale_alg = 0
        scheme.group_size = se_mod.MXFP8_ACTIVATION_GROUP_SIZE

        act_fn = AscendSiluAndMulWithClamp.__new__(AscendSiluAndMulWithClamp)
        act_fn.swiglu_limit = 10.0
        act_fn.alpha = 1.0
        act_fn.beta = 0.0

        down_proj = SimpleNamespace(
            quant_method=SimpleNamespace(quant_method=scheme),
            weight_scale=object(),
            mxfp8_tp_padding=(0, 0),
            input_is_parallel=True,
        )
        gate_up_proj = SimpleNamespace(
            quant_method=SimpleNamespace(quant_method=scheme),
            weight_scale=object(),
        )

        shared = se_mod.AscendSharedExperts.__new__(se_mod.AscendSharedExperts)
        shared.layer = SimpleNamespace(
            gate_up_proj=gate_up_proj,
            down_proj=down_proj,
            act_fn=act_fn,
        )
        shared.quant_type = QuantType.W4A8MXFP
        shared.lora_context = None
        shared.swiglu_limit = 10.0

        gate_up = torch.zeros((6, 4608), dtype=torch.bfloat16)
        q_out = torch.zeros((6, 2304), dtype=torch.float8_e4m3fn)
        s_out = torch.zeros((6, 72), dtype=torch.uint8)
        captured: dict[str, Any] = {}

        def fake_swiglu(x, **kwargs):
            captured["shape"] = tuple(x.shape)
            captured.update(kwargs)
            return q_out, s_out, None

        fake_ops = SimpleNamespace(_C_ascend=SimpleNamespace(npu_swiglu_group_quant=fake_swiglu))
        with patch.object(se_mod.torch, "ops", fake_ops):
            self.assertTrue(shared._can_fuse_w8a8_mxfp_activation(gate_up))
            res = shared._prepare_w8a8_mxfp_down_input(gate_up)
            self.assertIsInstance(res, PreparedLinearInput)
            self.assertIs(res.quantized, q_out)
            self.assertIs(res.scale, s_out)
            self.assertEqual(captured["clamp_value"], 10.0)
            self.assertEqual(captured["quant_mode"], se_mod.SWIGLU_MX_QUANT_MODE)

            # Reject mismatched clamp parameters
            act_fn.swiglu_limit = 7.0
            self.assertFalse(shared._can_fuse_w8a8_mxfp_activation(gate_up))
            act_fn.swiglu_limit = 10.0
            act_fn.alpha = 1.702
            self.assertFalse(shared._can_fuse_w8a8_mxfp_activation(gate_up))
