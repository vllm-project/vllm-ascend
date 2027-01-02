# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from unittest.mock import MagicMock, patch

import torch
from torch._functorch.aot_autograd import aot_module_simplified

from vllm_ascend.ops.triton.fla import fused_qkvzba_split_reshape as qkvzba_mod


def _independent_ref_split_reshape_cat(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent per-head loop reference that shares zero code with the operator."""
    rows = mixed_qkvz.shape[0]
    v_per_qk = num_heads_v // num_heads_qk
    v_dim = v_per_qk * head_v
    hdim = 2 * head_qk + 2 * v_dim
    qs, ks, vs, zs, bs, as_ = [], [], [], [], [], []
    for h in range(num_heads_qk):
        blk = mixed_qkvz[:, h * hdim : (h + 1) * hdim]
        qs.append(blk[:, :head_qk])
        ks.append(blk[:, head_qk : 2 * head_qk])
        vs.append(blk[:, 2 * head_qk : 2 * head_qk + v_dim])
        zs.append(blk[:, 2 * head_qk + v_dim :])
        ba_blk = mixed_ba[:, h * 2 * v_per_qk : (h + 1) * 2 * v_per_qk]
        bs.append(ba_blk[:, :v_per_qk])
        as_.append(ba_blk[:, v_per_qk:])
    q = torch.cat(qs, dim=-1)
    k = torch.cat(ks, dim=-1)
    v = torch.cat(vs, dim=-1)
    z = torch.cat(zs, dim=-1).reshape(rows, num_heads_v, head_v)
    b = torch.cat(bs, dim=-1)
    a = torch.cat(as_, dim=-1)
    return torch.cat((q, k, v), dim=-1), z, b, a


class TestFusedQkvzbaSplitReshapeHost(unittest.TestCase):
    def test_invalid_arguments_rejected(self):
        qkvz = torch.zeros((4, 3072), dtype=torch.bfloat16)
        ba = torch.zeros((4, 16), dtype=torch.bfloat16)
        bad_cases = [
            ("zero_hqk", qkvz, ba, 0, 8, 128, 128),
            ("indivisible_heads", qkvz, ba, 3, 8, 128, 128),
            ("non_positive_dim", qkvz, ba, 4, 8, 0, 128),
            ("non_2d_input", qkvz.unsqueeze(0), ba, 4, 8, 128, 128),
            ("row_mismatch", qkvz, ba[:2], 4, 8, 128, 128),
            ("qkvz_width_mismatch", qkvz[:, :-1], ba, 4, 8, 128, 128),
            ("ba_width_mismatch", qkvz, ba[:, :-1], 4, 8, 128, 128),
            ("unsupported_qkvz_dtype", qkvz.to(torch.int32), ba, 4, 8, 128, 128),
            ("unsupported_ba_dtype", qkvz, ba.to(torch.float64), 4, 8, 128, 128),
            ("device_mismatch", qkvz, torch.empty((4, 16), dtype=torch.bfloat16, device="meta"), 4, 8, 128, 128),
        ]
        for name, x_qkvz, x_ba, h_qk, h_v, d_qk, d_v in bad_cases:
            with self.subTest(case=name), self.assertRaises(ValueError):
                qkvzba_mod.fused_qkvzba_split_reshape_cat(x_qkvz, x_ba, h_qk, h_v, d_qk, d_v)

    def test_cpu_dispatch_and_opcheck_without_npu_mocks(self):
        """Public wrapper executes cleanly on CPU without NPU mocks and passes opcheck."""
        for rows, h_qk, h_v, d_qk, d_v in [(0, 4, 8, 16, 16), (1, 1, 4, 16, 32), (3, 2, 4, 32, 16)]:
            with self.subTest(rows=rows, h_qk=h_qk):
                qkvz = torch.randn(rows, 2 * h_qk * d_qk + 2 * h_v * d_v, dtype=torch.bfloat16)
                ba = torch.randn(rows, 2 * h_v, dtype=torch.float32)
                torch.library.opcheck(
                    torch.ops.vllm.ascend_fused_qkvzba_split_reshape_cat.default,
                    (qkvz, ba, h_qk, h_v, d_qk, d_v),
                    test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
                )
                qkvz_orig = qkvz.clone()
                ba_orig = ba.clone()
                actual = qkvzba_mod.fused_qkvzba_split_reshape_cat(qkvz, ba, h_qk, h_v, d_qk, d_v)
                expected = _independent_ref_split_reshape_cat(qkvz_orig, ba_orig, h_qk, h_v, d_qk, d_v)
                in_ptrs = {qkvz.untyped_storage().data_ptr(), ba.untyped_storage().data_ptr()}
                for out_cal, out_ref in zip(actual, expected):
                    torch.testing.assert_close(out_cal, out_ref, rtol=0, atol=0)
                    if rows > 0:
                        self.assertNotIn(out_cal.untyped_storage().data_ptr(), in_ptrs)
                        out_cal.fill_(99.0)
                torch.testing.assert_close(qkvz, qkvz_orig, rtol=0, atol=0)
                torch.testing.assert_close(ba, ba_orig, rtol=0, atol=0)

    def test_npu_empty_batch_skips_kernel_launch_and_preserves_mixed_dtypes(self):
        qkvz = torch.empty((0, 3072), dtype=torch.bfloat16)
        ba = torch.empty((0, 16), dtype=torch.float32)
        with patch.object(qkvzba_mod, "fused_qkvzba_split_reshape_cat_kernel") as kernel_mock:
            mixed_qkv, z, b, a = qkvzba_mod._fused_qkvzba_split_reshape_cat_npu(qkvz, ba, 4, 8, 128, 128)
            kernel_mock.__getitem__.assert_not_called()

        self.assertEqual(mixed_qkv.shape, (0, 2048))
        self.assertEqual(z.shape, (0, 8, 128))
        self.assertEqual(b.shape, (0, 8))
        self.assertEqual(a.shape, (0, 8))
        self.assertEqual(mixed_qkv.dtype, torch.bfloat16)
        self.assertEqual(b.dtype, torch.float32)

    def test_tiling_ub_bounds_write_ownership_parallelism_and_compile_keys(self):
        ub_bytes = 192 * 1024
        ub_limit = (ub_bytes * qkvzba_mod._UB_SAFE_BUDGET_NUM) // qkvzba_mod._UB_SAFE_BUDGET_DEN
        cores = 40
        model_shapes = [
            ("qwen3_next_tp1", 16, 32, 128, 128, 2, 2),
            ("qwen3_next_tp4", 4, 8, 128, 128, 2, 4),
            ("qwen3_next_tp8", 2, 4, 128, 128, 2, 2),
            ("qwen3_gdn_wide", 16, 128, 512, 512, 2, 2),
            ("unaligned_odd", 6, 18, 60, 48, 2, 2),
            ("asymmetric_960_1", 1, 1, 960, 1, 2, 2),
            ("asymmetric_512_3", 1, 1, 512, 3, 2, 2),
            ("inner_pad_4096", 4096, 4096, 1, 1, 2, 2),
        ]
        token_sweep = [1, 2, 4, 7, 8, 9, 16, 41, 85, 130, 256, 1024, 4096, 16384]

        for name, h_qk, h_v, d_qk, d_v, q_elem, ba_elem in model_shapes:
            with self.subTest(shape=name):
                compile_keys = set()
                v_per_qk = h_v // h_qk
                qkv_row_bytes = (2 * h_qk * d_qk + h_v * d_v) * q_elem
                z_row_bytes = (h_v * d_v) * q_elem
                ba_row_bytes = h_v * ba_elem

                for rows in token_sweep:
                    tiling = qkvzba_mod._select_qkvzba_tiling(
                        total_rows=rows,
                        num_heads_qk=h_qk,
                        num_heads_v=h_v,
                        head_qk=d_qk,
                        head_v=d_v,
                        qkvz_elem_size=q_elem,
                        ba_elem_size=ba_elem,
                        ub_size_bytes=ub_bytes,
                        num_vectorcore=cores,
                    )
                    self.assertIsNotNone(tiling)
                    assert tiling is not None
                    hc, rpi, max_progs, split_ba = tiling
                    self.assertEqual(h_qk % hc, 0)
                    self.assertLessEqual(rpi, qkvzba_mod._MAX_ROWS_PER_ITER)
                    compile_keys.add((hc, rpi, split_ba))

                    est_ub = qkvzba_mod._estimate_tile_ub_bytes(
                        rows_per_iter=rpi,
                        head_chunk=hc,
                        num_heads_qk=h_qk,
                        num_heads_v=h_v,
                        head_qk=d_qk,
                        head_v=d_v,
                        qkvz_elem_size=q_elem,
                        ba_elem_size=ba_elem,
                        split_ba_by_chunk=split_ba,
                    )
                    self.assertLessEqual(est_ub, ub_limit)

                    num_row_tiles = (rows + rpi - 1) // rpi
                    total_tasks = num_row_tiles * (h_qk // hc)
                    actual_progs = min(max_progs, total_tasks)
                    if actual_progs > 1 and hc < h_qk:
                        self.assertEqual((hc * d_qk * q_elem) % 32, 0)
                        self.assertEqual((hc * v_per_qk * d_v * q_elem) % 32, 0)
                        if split_ba:
                            self.assertEqual((hc * v_per_qk * ba_elem) % 32, 0)
                    if actual_progs > 1 and num_row_tiles > 1:
                        self.assertEqual((rpi * qkv_row_bytes) % 32, 0)
                        self.assertEqual((rpi * z_row_bytes) % 32, 0)
                        if not split_ba:
                            self.assertEqual((rpi * ba_row_bytes) % 32, 0)

                self.assertLessEqual(len(compile_keys), 2)

        tp1_decode = qkvzba_mod._select_qkvzba_tiling(1, 16, 32, 128, 128, 2, 2, ub_bytes, cores)
        tp1_prefill = qkvzba_mod._select_qkvzba_tiling(1024, 16, 32, 128, 128, 2, 2, ub_bytes, cores)
        assert tp1_decode is not None and tp1_prefill is not None
        self.assertEqual(min(tp1_decode[2], 16 // tp1_decode[0]), 4)
        self.assertEqual(min(tp1_prefill[2], 1024 // tp1_prefill[1]), 40)

        serial_asym = qkvzba_mod._select_qkvzba_tiling(9, 1, 1, 960, 1, 2, 2, ub_bytes, cores)
        serial_wide_ba = qkvzba_mod._select_qkvzba_tiling(4, 6, 6, 512, 4096, 2, 2, ub_bytes, cores)
        assert serial_asym is not None and serial_wide_ba is not None
        self.assertEqual(serial_asym, (1, 1, 1, False))
        self.assertEqual(serial_wide_ba[2], 1)

    def test_npu_fallback_shapes_do_not_launch_triton_or_alias_inputs(self):
        for rows, h_qk, h_v, d_qk, d_v, dtype in [
            (1, 1, 64, 128, 512, torch.float32),
            (2, 1, 128, 128, 512, torch.bfloat16),
            (9, 1, 1, 4600, 1, torch.bfloat16),
            (9, 255, 255, 1, 1, torch.bfloat16),
            (2, 3, 3, 5001, 5001, torch.bfloat16),
        ]:
            with self.subTest(rows=rows, h_qk=h_qk, d_qk=d_qk):
                tiling = qkvzba_mod._select_qkvzba_tiling(
                    rows, h_qk, h_v, d_qk, d_v, dtype.itemsize, dtype.itemsize, 192 * 1024, 40
                )
                self.assertIsNone(tiling)

                qkvz = torch.randn(rows, 2 * h_qk * d_qk + 2 * h_v * d_v, dtype=dtype)
                ba = torch.randn(rows, 2 * h_v, dtype=dtype)
                qkvz_orig = qkvz.clone()
                ba_orig = ba.clone()
                with (
                    patch.object(qkvzba_mod, "init_device_properties_triton"),
                    patch.object(qkvzba_mod, "get_vectorcore_num", return_value=40),
                    patch.object(qkvzba_mod, "get_ub_size_bytes", return_value=192 * 1024),
                    patch.object(qkvzba_mod, "fused_qkvzba_split_reshape_cat_kernel") as kernel_mock,
                ):
                    actual = qkvzba_mod._fused_qkvzba_split_reshape_cat_npu(qkvz, ba, h_qk, h_v, d_qk, d_v)
                    kernel_mock.__getitem__.assert_not_called()

                expected = _independent_ref_split_reshape_cat(qkvz_orig, ba_orig, h_qk, h_v, d_qk, d_v)
                in_ptrs = {qkvz.untyped_storage().data_ptr(), ba.untyped_storage().data_ptr()}
                for out_cal, out_ref in zip(actual, expected):
                    torch.testing.assert_close(out_cal, out_ref, rtol=0, atol=0)
                    self.assertNotIn(out_cal.untyped_storage().data_ptr(), in_ptrs)
                    out_cal.fill_(-7.0)
                torch.testing.assert_close(qkvz, qkvz_orig, rtol=0, atol=0)
                torch.testing.assert_close(ba, ba_orig, rtol=0, atol=0)

    def test_npu_materializes_non_contiguous_and_aot_has_no_clones_or_threshold_guards(self):
        padded_qkvz = torch.randn(5, 3100, dtype=torch.float16)
        padded_ba = torch.randn(5, 24, dtype=torch.float32)
        qkvz_view = padded_qkvz[:, :3072]
        ba_view = padded_ba[:, :16]

        launcher = MagicMock()
        kernel_mock = MagicMock()
        kernel_mock.__getitem__.return_value = launcher
        with (
            patch.object(qkvzba_mod, "init_device_properties_triton"),
            patch.object(qkvzba_mod, "get_vectorcore_num", return_value=40),
            patch.object(qkvzba_mod, "get_ub_size_bytes", return_value=192 * 1024),
            patch.object(qkvzba_mod, "fused_qkvzba_split_reshape_cat_kernel", kernel_mock),
        ):
            qkvzba_mod._fused_qkvzba_split_reshape_cat_npu(qkvz_view, ba_view, 4, 8, 128, 128)

        launcher.assert_called_once()
        self.assertTrue(launcher.call_args.args[4].is_contiguous())
        self.assertTrue(launcher.call_args.args[5].is_contiguous())

        class _ExportMod(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor):
                return qkvzba_mod.fused_qkvzba_split_reshape_cat(x, y, 4, 8, 128, 128)

        tokens_dim = torch.export.Dim("tokens", min=0, max=16384)
        ep = torch.export.export(
            _ExportMod(),
            (torch.zeros((8, 3072), dtype=torch.bfloat16), torch.zeros((8, 16), dtype=torch.float32)),
            dynamic_shapes={"x": {0: tokens_dim}, "y": {0: tokens_dim}},
        )
        op_targets = [str(n.target) for n in ep.graph.nodes if n.op == "call_function"]
        self.assertTrue(any("ascend_fused_qkvzba_split_reshape_cat" in t for t in op_targets))

        fw_graphs: list[torch.fx.Graph] = []

        def _aot_inspect(gm: torch.fx.GraphModule, example_inputs):
            def _fw(fw_gm: torch.fx.GraphModule, _inp):
                fw_graphs.append(fw_gm.graph)
                return fw_gm.forward

            return aot_module_simplified(gm, example_inputs, fw_compiler=_fw)

        compiled = torch.compile(_ExportMod(), backend=_aot_inspect, fullgraph=True, dynamic=True)
        for rows in (7, 8, 9, 17):
            x = torch.randn(rows, 3072, dtype=torch.bfloat16)
            y = torch.randn(rows, 16, dtype=torch.float32)
            outs = compiled(x, y)
            refs = _independent_ref_split_reshape_cat(x, y, 4, 8, 128, 128)
            for out_cal, out_ref in zip(outs, refs):
                torch.testing.assert_close(out_cal, out_ref, rtol=0, atol=0)
        # Crossing the 8->9 head-split threshold must reuse one single AOT graph with zero buffer clones.
        self.assertEqual(len(fw_graphs), 1)
        for rows in (0, 1):
            x = torch.randn(rows, 3072, dtype=torch.bfloat16)
            y = torch.randn(rows, 16, dtype=torch.float32)
            outs = compiled(x, y)
            refs = _independent_ref_split_reshape_cat(x, y, 4, 8, 128, 128)
            for out_cal, out_ref in zip(outs, refs):
                torch.testing.assert_close(out_cal, out_ref, rtol=0, atol=0)
        for g in fw_graphs:
            clone_nodes = [n for n in g.nodes if "clone" in str(n.target)]
            self.assertEqual(clone_nodes, [])


if __name__ == "__main__":
    unittest.main()
