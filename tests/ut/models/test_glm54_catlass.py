# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
import unittest
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref

import torch
from vllm.config import KVTransferConfig

from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.models.glm54 import catlass, flashinfer
from vllm_ascend.models.glm54.attention import Glm54HiSparseImpl, Glm54SFAImpl
from vllm_ascend.models.glm54.hisparse import make_two_bank_attention


class TestGlm54Catlass(unittest.TestCase):
    def setUp(self):
        self.query = torch.ones(3, 8, 512, dtype=torch.bfloat16)
        self.rope = torch.full((3, 8, 64), 2, dtype=torch.bfloat16)
        self.history = torch.zeros(2, 2, 128, 656, dtype=torch.float8_e4m3fn)[:, 1]
        self.slots = torch.full((3, 2048), -1, dtype=torch.int32)
        self.slots[0, :4] = torch.tensor([127, -1, 128, 128])
        self.slots[1, 0] = 1
        self.window = torch.zeros(4, 128, 1, 656, dtype=torch.float8_e4m3fn)
        self.table = torch.tensor([[0, 3]], dtype=torch.int32)
        self.meta = SimpleNamespace(
            num_prefills=0,
            num_decode_tokens=3,
            c8_overlap=True,
            pcp_partitioned=False,
            req_id_per_token=torch.tensor([0, 0, 1], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            seq_lens=torch.tensor([129], dtype=torch.int32),
        )

    @patch.object(catlass, "_supported_query", return_value=True)
    def test_both_passes_keep_physical_rows_and_causal_window(self, _):
        result = torch.ones(3, 64, 512, dtype=torch.bfloat16)
        impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
        impl.c8_cache_dtype = self.history.dtype
        impl.scale = 0.0625
        impl.has_kv_reuse_cache = True
        impl._qsfa_op = Mock(return_value=(result, None))
        impl._qsmla_csa_op = Mock(return_value=(result, None))
        first = impl._attention_physical(self.query, self.rope, self.history, self.slots, lengths=(1, 1))
        torch.testing.assert_close(first, self.query)
        (query, kv, indices, pages, lengths), kwargs = impl._qsfa_op.call_args
        self.assertEqual(kv.data_ptr(), self.history.data_ptr())
        self.assertEqual(kwargs["sparse_mode"], 0)
        self.assertEqual(kwargs["softmax_scale"], impl.scale)
        self.assertEqual(kwargs["backend"], "catlass_dsl")
        torch.testing.assert_close(query[:, :8], torch.cat((self.query, self.rope), dim=-1))
        self.assertEqual(pages[0, :4].tolist(), [0, -1, 2, 2])
        self.assertEqual(indices[0, :4].tolist(), [127, 255, 256, 384])
        self.assertEqual(lengths.tolist(), [2048 * 128] * 3)

        attend = make_two_bank_attention(SimpleNamespace(impl=impl), (self.window,), self.meta, self.table, 128)
        later = attend(self.query, self.rope, None)
        torch.testing.assert_close(later[:2], self.query[:2])
        self.assertFalse(later[2].any())
        _, window, main, local_pages, main_pages, selected, ends, used = impl._qsmla_csa_op.call_args.args
        self.assertIs(window, self.window)
        self.assertEqual(main.data_ptr(), kv.data_ptr())
        torch.testing.assert_close(main_pages, pages)
        torch.testing.assert_close(selected, indices)
        self.assertEqual(local_pages.tolist(), [[-1, 0], [0, 3], [-1, -1]])
        self.assertEqual(ends.tolist(), [256, 129, 0])
        self.assertEqual(used.tolist(), [2048 * 128, 2048 * 128, 0])
        self.assertIs(impl._loop_decode_kv[1], self.slots)

    def test_refill_selection_is_batch_local(self):
        impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
        impl.index_group_index = 0
        impl._qsfa_op = Mock()
        with patch.object(AscendHiSparseImpl, "forward", side_effect=lambda *args: args[3]) as forward:
            decode = impl.forward("main", None, None, self.meta)
            self.assertFalse(decode.c8_overlap)
            self.assertTrue(self.meta.c8_overlap)
            impl._qsfa_gather = Mock()
            self.assertIs(impl.forward("main", None, None, self.meta), self.meta)
            self.meta.num_prefills = 1
            self.assertFalse(impl.forward("main", None, None, self.meta).c8_overlap)
            self.assertTrue(self.meta.c8_overlap)
            self.assertEqual(forward.call_count, 3)

    @patch.object(catlass, "_supported_query", return_value=True)
    def test_unsupported_layout_and_launch_error(self, _):
        op = Mock(side_effect=RuntimeError("launch failed"))
        args = op, self.query, self.rope, self.history
        self.assertIsNone(catlass.try_qsfa(*args, self.slots[:, :128], False, 0.125))
        impl = SimpleNamespace(_qsmla_csa_op=op)
        self.meta.num_prefills = 1
        self.assertIsNone(
            catlass.try_qsmla_csa(impl, self.query, self.rope, self.slots, self.meta, self.window, self.table, 64)
        )
        op.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "launch failed"):
            catlass.try_qsfa(*args, self.slots, True, 0.125)
        self.assertEqual(op.call_count, 1)

    @patch.object(catlass, "_supported_query", return_value=True)
    def test_gather_reuses_binding_and_retains_original_selection(self, _):
        impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
        impl.index_group_index, impl.scale, impl.has_kv_reuse_cache = 0, 0.0625, True
        result = self.query.clone()
        launch = Mock(return_value=result)
        impl._qsfa_gather = catlass.QSFAGather(launch)
        impl._qsfa_op = Mock()
        bitmap = torch.full((3, 2056), -1, dtype=torch.int32)
        host = torch.zeros(256, 1, 656, dtype=self.history.dtype)
        source, target, counts = self.slots.clone(), self.slots.clone(), torch.IntTensor([2, 0, 0])

        plan = torch.cat([bitmap.flatten(), source.flatten(), target.flatten(), counts]).view(3, -1)

        def run(mapped_host):
            return impl._attention_physical(
                self.query,
                self.rope,
                self.history,
                self.slots,
                lengths=(1, 1),
                indices_are_mapped=True,
                overlap_inputs=(plan, mapped_host),
            )

        with (
            patch.object(catlass.torch, "npu", create=True) as npu,
            patch.object(AscendHiSparseImpl, "_attention_physical", return_value=None) as native,
        ):
            npu.is_current_stream_capturing.return_value = False
            eager = run(host)
            self.assertIsNone(launch.call_args.kwargs["keepalive"])
            torch.testing.assert_close(launch.call_args.args[0], torch.cat((self.query, self.rope), dim=-1))
            npu.is_current_stream_capturing.return_value = True
            launch.return_value = torch.nn.functional.pad(result, (0, 0, 0, 56))
            replay = run(host)
            result.zero_()
            launch.return_value.zero_()
            torch.testing.assert_close(eager, self.query)
            torch.testing.assert_close(replay, self.query)
            args, kwargs = launch.call_args
            self.assertEqual(args[0].shape, (3, 64, 576))
            torch.testing.assert_close(args[0][:, :8], torch.cat((self.query, self.rope), dim=-1))
            self.assertFalse(args[0][:, 8:].any())
            self.assertEqual(args[1:3], (host.data_ptr(), 256))
            self.assertEqual(args[3].data_ptr(), self.history.data_ptr())
            self.assertEqual(args[3].shape, (3, 128, 1, 656))
            self.assertEqual(args[3].dtype, torch.uint8)
            torch.testing.assert_close(args[4], source)
            torch.testing.assert_close(args[5], target)
            torch.testing.assert_close(kwargs["miss_counts"], counts)
            self.assertIsNotNone(kwargs["keepalive"])
            self.assertIs(impl._loop_decode_kv[1], self.slots)
            self.assertTrue(impl._loop_decode_kv[2])
            native.assert_not_called()

            # The resolver has advanced. Never replay it or use paged QSFA on pending misses.
            launch.side_effect = RuntimeError("launch failed")
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                run(host)
            native.assert_not_called()
            self.assertIsNone(run(host[:127]))
            self.assertIsNone(run(host.clone()))
            self.assertEqual(native.call_count, 2)
            torch.testing.assert_close(native.call_args.kwargs["overlap_inputs"][0], bitmap)
            impl._qsfa_op.assert_not_called()

    @patch.object(catlass, "_supported_query", return_value=True)
    def test_gather_capture_releases_launch_tensors_and_keeps_executor(self, _):
        host = torch.zeros(256, 1, 656, dtype=self.history.dtype)
        query = self.query.repeat(1, 8, 1)
        rope = self.rope.repeat(1, 8, 1)
        executor = Mock()
        compiled = ref(executor)
        temporaries: list[ref[torch.Tensor]] = []

        def launch(packed, *args, keepalive, **kwargs):
            out = packed[..., :512].contiguous()
            if keepalive is not None:
                scratch = torch.empty(16)
                temporaries.extend(map(ref, (packed, out, scratch)))
                # Exercise both the flattened and cached launch payloads. Even
                # keeping only the argument tuple can indirectly retain storage.
                inputs = (packed, out, scratch)
                keepalive.append(packed)
                keepalive.extend((out, inputs) if packed.shape[0] == 1 else (out, scratch, *inputs))
                keepalive.extend((compiled(), (packed, scratch)))
            return out

        gather = catlass.QSFAGather(launch)

        def run(rows, binding):
            plan = torch.zeros(rows, catlass.gather_plan_width(2048), dtype=torch.int32)
            return gather(query[:rows], rope[:rows], self.history, self.slots[:rows], plan, binding, 0.0625)

        with patch.object(catlass.torch, "npu", create=True) as npu:
            for rows in (3, 1, 3):
                npu.is_current_stream_capturing.return_value = False
                run(rows, host)
                npu.is_current_stream_capturing.return_value = True
                result = run(rows, host)
                torch.testing.assert_close(result, query[:rows])
                self.assertTrue(all(t() is None for t in temporaries))
            del executor
            self.assertIsNotNone(compiled())
            self.assertEqual(len(gather._graph_executors), 1)
            replacement = host.clone()
            self.assertIsNone(run(3, replacement))
            self.assertIsNone(compiled())
            self.assertIsNone(run(1, replacement))

    @patch.object(catlass, "_supported_query", return_value=True)
    def test_prefetched_follower_uses_resident_qsfa(self, _):
        impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
        impl.index_group_index, impl.scale = 1, 0.0625
        impl._qsfa_op = Mock(return_value=(torch.ones(3, 64, 512, dtype=self.query.dtype), None))
        out = impl._attention_physical(
            self.query,
            self.rope,
            self.history,
            self.slots,
            lengths=(1, 1),
            indices_are_mapped=True,
            overlap_inputs=(Mock(), Mock()),
        )
        torch.testing.assert_close(out, self.query)

    def test_resident_prefill_keeps_short_queries_and_separate_tables(self):
        impl = Glm54SFAImpl.__new__(Glm54SFAImpl)
        impl.scale = 0.125
        impl.topk_indices_buffer = self.slots
        impl._qsfa_op = Mock(return_value=(torch.ones(2, 64, 512), None))
        impl._qsmla_csa_op = Mock(return_value=(torch.full((2, 64, 512), 2.0), None))
        ends = torch.IntTensor([1, 1, 2])
        lengths = torch.IntTensor([129, 0, 1])
        main = torch.IntTensor([[1, 0], [0, 0], [0, 1]])
        window = torch.IntTensor([[0, 2], [0, 0], [1, 0]])
        meta = SimpleNamespace(num_actual_tokens=2, block_table=main, cum_query_lens=ends, seq_lens=lengths)
        history = self.history.unsqueeze(2)
        first = impl._execute_sparse_flash_attention_process(
            self.query, self.rope, (history,), self.slots.unsqueeze(1), meta, ends, lengths
        )
        torch.testing.assert_close(first[:2], torch.ones(2, 8, 512))
        self.assertEqual(first[2].count_nonzero(), 0)
        second = impl._attend_window(
            self.query[:2], self.rope[:2], (history,), (self.window,), meta, SimpleNamespace(block_table=window), 128
        )
        torch.testing.assert_close(second, torch.full((2, 8, 512), 2.0))
        args, kwargs = impl._qsfa_op.call_args
        self.assertIs(args[1], history)
        self.assertEqual(kwargs["sparse_mode"], 3)
        torch.testing.assert_close(args[3], main)
        torch.testing.assert_close(args[4], lengths)
        args, kwargs = impl._qsmla_csa_op.call_args
        self.assertIs(args[1], self.window)
        self.assertIs(args[2], history)
        torch.testing.assert_close(args[3], window)
        torch.testing.assert_close(args[4], main)
        for op in (impl._qsfa_op, impl._qsmla_csa_op):
            args, kwargs = op.call_args
            self.assertEqual(args[0].shape, (2, 64, 576))
            self.assertEqual(kwargs["backend"], "catlass_dsl")
            self.assertEqual(kwargs["cu_seqlens_q"].tolist(), [0, 1, 1, 2])

    def test_only_pure_producers_require_catlass(self):
        impl = Glm54SFAImpl.__new__(Glm54SFAImpl)
        impl.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype="fp8"),
            attention_config=SimpleNamespace(indexer_kv_dtype="mxfp8"),
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
            model_config=SimpleNamespace(enforce_eager=True),
            kv_transfer_config=KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_both"),
        )
        impl.c8_cache_dtype, impl.num_heads = torch.float8_e4m3fn, 64
        with (
            patch("vllm_ascend.models.glm54.attention._Glm54SFAMixin.__init__", return_value=None),
            patch.object(catlass, "resident_ops", return_value=(Mock(), Mock())) as load,
        ):
            impl.__init__()
            impl.vllm_config.kv_transfer_config = KVTransferConfig(
                kv_connector="MooncakePullConnector", kv_role="kv_producer"
            )
            impl.__init__()
            impl.vllm_config.kv_transfer_config.kv_connector = "MooncakeConnectorV2"
            impl.vllm_config.attention_config.indexer_kv_dtype = "fp8"
            impl.__init__()
            load.assert_not_called()
            impl.vllm_config.attention_config.indexer_kv_dtype = "mxfp8"
            impl.__init__()
            self.assertEqual((impl._qsfa_op, impl._qsmla_csa_op), load.return_value)
            impl.num_heads = 16
            with self.assertRaisesRegex(ValueError, "CATLASS"):
                impl.__init__()

    def test_producer_requires_both_catlass_operators(self):
        with (
            patch.object(catlass, "load_op", side_effect=lambda name: None if name.startswith("mixed") else Mock()),
            self.assertRaisesRegex(RuntimeError, "CATLASS"),
        ):
            catlass.resident_ops()

    def test_producer_warms_only_prefill_kernels(self):
        registry = make_registry()
        with (
            patch.object(catlass, "load_op", return_value=Mock()),
            patch.object(catlass._PAGED_WARMUP, "compile") as compile_kernel,
        ):
            with registry.activate():
                catlass.resident_ops()
                catlass.resident_ops()
            registry.warmup()
        self.assertEqual(
            [call.args[0] for call in compile_kernel.call_args_list],
            [
                ("quant_sparse_flash_attention", (True, False, False, False)),
                ("mixed_quant_sparse_flash_mla", (False,)),
            ],
        )

    def test_qli_alone_installs_the_shared_compile_lock(self):
        flashinfer.catlass_available.cache_clear()
        flashinfer.load_qli.cache_clear()
        self.addCleanup(flashinfer.catlass_available.cache_clear)
        self.addCleanup(flashinfer.load_qli.cache_clear)
        qli = Mock()
        with (
            patch.object(flashinfer, "get_current_hardware_profile"),
            patch.object(flashinfer, "HAS_CATLASS", True),
            patch.object(flashinfer, "ensure_catlass_compile_lock") as install_lock,
            patch.dict(
                sys.modules,
                {
                    "flashinfer.config": SimpleNamespace(jit_disabled=lambda: False),
                    "catlass.tla": SimpleNamespace(),
                    "flashinfer.attention": SimpleNamespace(quant_lightning_indexer=qli),
                },
            ),
        ):
            self.assertIs(flashinfer.load_qli(), qli)
            self.assertTrue(flashinfer.catlass_available())
            install_lock.assert_called_once_with()

    def test_missing_compile_hooks_disable_catlass(self):
        flashinfer.catlass_available.cache_clear()
        self.addCleanup(flashinfer.catlass_available.cache_clear)
        with (
            patch.object(flashinfer, "get_current_hardware_profile"),
            patch.object(flashinfer, "HAS_CATLASS", True),
            patch.dict(
                sys.modules,
                {
                    "flashinfer.config": SimpleNamespace(jit_disabled=lambda: False),
                    "catlass.tla": SimpleNamespace(),
                    "catlass.execution": SimpleNamespace(_compile_kernel=Mock()),
                },
            ),
        ):
            self.assertFalse(flashinfer.catlass_available())

    @patch.object(flashinfer, "catlass_available")
    def test_missing_wheel_entry_leaves_other_pass_available(self, available):
        qsfa = Mock()
        wheel = SimpleNamespace(glm_v5=SimpleNamespace(quant_sparse_flash_attention=qsfa))
        catlass.load_op.cache_clear()
        self.addCleanup(catlass.load_op.cache_clear)
        with patch.dict(sys.modules, {"flashinfer": wheel}):
            available.return_value = False
            self.assertIsNone(catlass.load_op(flashinfer.QSFA))
            catlass.load_op.cache_clear()
            available.return_value = True
            self.assertIsNone(catlass.load_op(flashinfer.QSMLA))
            self.assertIs(catlass.load_op(flashinfer.QSFA), qsfa)

    def test_fp8_loads_available_operators_independently(self):
        def build():
            impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
            impl.c8_cache_dtype, impl.num_heads = torch.float8_e4m3fn, 8
            impl.index_group_index, impl.ascend_hisparse_cache_handle = 0, Mock()
            impl.__init__()
            return impl

        with (
            patch("vllm_ascend.models.glm54.attention._Glm54SFAMixin.__init__", return_value=None),
            patch.object(catlass, "load_op") as load,
        ):
            qsfa, csa, gather = Mock(), Mock(), Mock()
            for first, later, fused in [
                (qsfa, csa, gather),
                (qsfa, None, None),
                (None, csa, gather),
                (None, None, None),
            ]:
                load.side_effect = {
                    "quant_sparse_flash_attention": first,
                    "mixed_quant_sparse_flash_mla": later,
                    "mixed_qsfa_gather": fused,
                }.get
                registry = make_registry()
                with registry.activate():
                    impl = build()
                    build()
                self.assertEqual(len(registry), sum(op is not None for op in (first, later, fused)))
                self.assertIs(impl._qsfa_op, first)
                self.assertIs(impl._qsmla_csa_op, later)
                self.assertIs(impl._qsfa_gather.gather_qsfa_kernel if impl._qsfa_gather else None, fused)

    def test_paged_warmup_prepares_flashinfer_caches_without_launching(self):
        registry = make_registry()
        launch = Mock()
        lock = Lock()

        def prepare(op, kernel, tensors, scalars, constants, arch, scalar_types):
            self.assertTrue(lock.locked())
            self.assertEqual(op, f"glm_v5.{kernel}")
            self.assertEqual(len(scalars), len(scalar_types))
            return launch, False

        launcher = SimpleNamespace(launch_attention=Mock(), _prepare=Mock(side_effect=prepare), _compile_lock=lock)
        base = SimpleNamespace(NPU_ARCH="3510")
        qsfa = SimpleNamespace(_cache={}, base=base, _SCALARS=(float, int), online_attention_kernel=flashinfer.QSFA)
        qsmla = SimpleNamespace(_cache={}, base=base, _SCALARS=(float, int), csa_attention_kernel=flashinfer.QSMLA)
        modules = {
            f"{flashinfer.GLM_DSL_MODULE}.{flashinfer.QSFA}.kernels": qsfa,
            f"{flashinfer.GLM_DSL_MODULE}.{flashinfer.QSMLA}.kernels": qsmla,
            f"{flashinfer.GLM_DSL_MODULE}.{flashinfer.QSFA}.qsfa_launch": launcher,
        }
        with (
            patch.object(catlass, "load_op", return_value=Mock()),
            patch.object(flashinfer, "import_module", side_effect=modules.__getitem__),
            patch.object(torch.npu, "current_device", return_value="cpu"),
            patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
            patch.object(catlass, "_PAGED_WARMUP", catlass._PagedAttentionWarmup()),
        ):
            with registry.activate():
                catlass.load_attention_ops(enable_gather=False)
            launcher._prepare.assert_not_called()
            registry.warmup()
            registry.warmup()
        self.assertEqual(launcher._prepare.call_count, 3)
        self.assertEqual({key[2] for key in qsfa._cache}, {(False, False, False, False), (True, False, False, False)})
        self.assertEqual([key[2] for key in qsmla._cache], [(False,)])
        launcher.launch_attention.assert_not_called()
        launch.assert_not_called()

    def test_paged_warmup_skips_unavailable_flashinfer_kernels(self):
        for error in (ModuleNotFoundError, OSError):
            with (
                self.subTest(error=error),
                patch.object(flashinfer, "import_module", side_effect=error) as load,
                patch.object(torch.npu, "current_device") as device,
            ):
                self.assertIsNone(flashinfer.prepare_paged_attention(flashinfer.QSFA, (True, False, False, False)))
                load.assert_called_once_with(f"{flashinfer.GLM_DSL_MODULE}.{flashinfer.QSFA}.kernels")
                device.assert_not_called()

    def test_paged_warmup_supports_legacy_launch_args(self):
        kernels = SimpleNamespace(
            _cache={}, base=SimpleNamespace(NPU_ARCH="3510"), _SCALARS=(float,), online_attention_kernel=object()
        )
        launcher = SimpleNamespace(launch_args=Mock())
        with (
            patch.object(flashinfer, "import_module", side_effect=[kernels, launcher]),
            patch.object(torch.npu, "current_device", return_value="cpu"),
        ):
            flashinfer.prepare_paged_attention(flashinfer.QSFA, (True, False, False, False))
        self.assertIs(launcher.launch_args.call_args.args[0], kernels._cache)
        launcher.launch_args.return_value.assert_not_called()

    def test_gather_warmup_only_compiles_reachable_wave_counts(self):
        config = make_mock_vllm_config(max_num_seqs=64)
        registry = make_registry(config)
        compiled = []

        def gather(q, *args, compile_only=False, **kwargs):
            self.assertTrue(compile_only)
            self.assertTrue(kwargs["decode_batch"])
            self.assertEqual(kwargs["miss_counts"].shape, (len(q),))
            compiled.append(len(q))

        with (
            patch.object(catlass, "load_op", side_effect=lambda name: gather if name == "mixed_qsfa_gather" else None),
            patch.object(torch.npu, "current_device", return_value="cpu"),
            patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
            patch.object(torch.npu, "get_device_properties", return_value=SimpleNamespace(cube_core_num=32)),
            patch.object(catlass, "_GATHER_WARMUP", catlass._GatherWarmup()),
        ):
            with registry.activate():
                catlass.load_attention_ops(enable_gather=True)
            for capture_rows, expected in [(None, [1, 2, 33]), (128, [1, 2, 33, 65])]:
                config.compilation_config.max_cudagraph_capture_size = capture_rows
                compiled.clear()
                registry.warmup()
                self.assertEqual(compiled, expected)

    @patch.object(catlass, "_supported_query", return_value=True)
    def test_paged_prefill_skips_decode_prefix(self, _):
        impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
        impl._qsfa_op = Mock(return_value=(torch.ones(3, 64, 512), None))
        self.meta.num_decodes = self.meta.num_decode_tokens = 1
        self.meta.num_actual_tokens = 4
        self.meta.num_prefills = 2
        self.meta.query_start_loc = torch.IntTensor([0, 1, 3, 4])
        self.meta.seq_lens = torch.IntTensor([501, 129, 23])
        table = torch.IntTensor([[2, 3], [1, 0]])
        impl.scale = 0.125
        out = impl._run_paged_prefill(
            self.query,
            self.rope,
            self.slots,
            self.meta,
            self.meta.query_start_loc[1:],
            self.meta.seq_lens,
            (self.window,),
            table,
        )
        args, kwargs = impl._qsfa_op.call_args
        self.assertEqual(args[0].shape, (3, 64, 576))
        self.assertEqual(out.shape, self.query.shape)
        self.assertEqual(kwargs["sparse_mode"], 3)
        self.assertEqual(kwargs["cu_seqlens_q"].tolist(), [0, 2, 3])
        self.assertEqual(args[4].tolist(), [129, 23])
        self.assertEqual(args[3].tolist(), table.tolist())
        torch.testing.assert_close(args[2], self.slots)
