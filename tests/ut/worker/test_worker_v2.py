import importlib
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from vllm.config import AttentionConfig, CUDAGraphMode, KVTransferConfig
from vllm.sequence import IntermediateTensors
from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.ut.base import TestBase
from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker import worker as worker_module

kw_module = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")


@pytest.mark.parametrize("enforce_eager", [False, True])
def test_triton_warmup_follows_dummy_runs_before_capture(enforce_eager):
    from vllm_ascend.worker.worker import NPUWorker

    events: list[tuple[str] | tuple[str, int]] = []
    compilation_config = SimpleNamespace(
        compile_sizes=[2, 4],
        cudagraph_mode=CUDAGraphMode.NONE,
        get_compile_ranges=lambda: [],
        compilation_time=0.0,
    )
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=compilation_config,
            kernel_config=SimpleNamespace(enable_jit_warmup=True),
        ),
        # Pinned off so this test keeps measuring the kernel_warmup / capture
        # ordering instead of the V2 Triton warmup added on top of it.
        model_config=SimpleNamespace(enforce_eager=enforce_eager, seed=0),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=1),
        model_runner=SimpleNamespace(
            supports_v2_triton_warmup=lambda: False,
            _dummy_run=lambda size: events.append(("dummy", size)),
            capture_model=lambda: events.append(("capture",)),
        ),
    )
    with (
        patch(
            "vllm_ascend.model_executor.warmup.kernel_warmup.kernel_warmup",
            side_effect=lambda worker: events.append(("kernels",)),
        ),
        patch("vllm_ascend.worker.worker.get_current_hardware_profile") as profile,
        patch("vllm_ascend.worker.worker.get_ascend_config", return_value=SimpleNamespace(enable_cpu_binding=False)),
        patch("vllm_ascend.worker.worker.set_random_seed", side_effect=lambda seed: events.append(("seed", seed))),
        patch("vllm_ascend.worker.worker.freeze_gc_heap", side_effect=lambda: events.append(("freeze_gc",))),
    ):
        profile.return_value.supports.return_value = False
        NPUWorker.compile_or_warm_up_model(worker)
    expected = [("dummy", 4), ("dummy", 2), ("kernels",)]
    if not enforce_eager:
        expected.append(("capture",))
    expected.extend([("seed", 0), ("freeze_gc",)])
    assert events == expected


def test_triton_warmup_failure_prevents_capture():
    from vllm_ascend.worker.worker import NPUWorker

    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                compile_sizes=[2, 4],
                cudagraph_mode=CUDAGraphMode.NONE,
                get_compile_ranges=lambda: [],
            ),
            kernel_config=SimpleNamespace(enable_jit_warmup=True),
        ),
        # Pinned off: this test asserts the kernel_warmup failure path, not the
        # V2 Triton warmup, which would need execute_model / sample_tokens.
        model_config=SimpleNamespace(enforce_eager=False),
        model_runner=MagicMock(supports_v2_triton_warmup=lambda: False),
    )
    with (
        patch(
            "vllm_ascend.model_executor.warmup.kernel_warmup.kernel_warmup",
            side_effect=RuntimeError("KDA compilation failed"),
        ),
        patch("vllm_ascend.worker.worker.freeze_gc_heap") as freeze_gc_heap,
        pytest.raises(RuntimeError, match="KDA compilation failed"),
    ):
        NPUWorker.compile_or_warm_up_model(worker)
    assert worker.model_runner._dummy_run.call_args_list == [call(4), call(2)]
    worker.model_runner.capture_model.assert_not_called()
    freeze_gc_heap.assert_not_called()


class TestNPUWorkerV2(TestBase):
    def test_worker_imports_planning_helpers_from_supported_lane(self):
        from vllm.v1.core import kv_cache_planning as planning
        from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder

        from vllm_ascend.worker import worker

        self.assertIs(worker.get_kv_cache_config_builder, get_kv_cache_config_builder)
        self.assertIs(worker.unify_hybrid_kv_cache_specs, planning.unify_hybrid_kv_cache_specs)

    def test_get_encoder_cudagraph_stats_is_serializable(self):
        from vllm_ascend.worker.worker import NPUWorker

        with patch.object(NPUWorker, "__init__", lambda self, **kwargs: None):
            worker = NPUWorker()
            manager = MagicMock()
            manager.is_captured.return_value = True
            manager.get_cumulative_stats.return_value = {
                "graph_hits": 4,
                "graph_misses": 0,
                "hit_rate": 1.0,
                "num_budgets": 1,
                "token_budgets": [2048],
            }
            worker.model_runner = SimpleNamespace(
                model_state=SimpleNamespace(
                    encoder_runner=SimpleNamespace(cudagraph_manager=manager),
                ),
            )

            stats = worker.get_encoder_cudagraph_stats()

        self.assertEqual(
            stats,
            {
                "manager": type(manager).__name__,
                "captured": True,
                "graph_hits": 4,
                "graph_misses": 0,
                "hit_rate": 1.0,
                "num_budgets": 1,
                "token_budgets": [2048],
            },
        )

    @staticmethod
    def _make_worker_for_lifecycle_test():
        from vllm_ascend.worker.worker import NPUWorker

        with patch.object(NPUWorker, "__init__", lambda self, **kwargs: None):
            worker = NPUWorker()
        worker._static_kernel_runtime_initialized = False
        worker.model_runner = MagicMock()
        worker.vllm_config = MagicMock()
        worker.vllm_config.model_config.enable_sleep_mode = False
        worker.vllm_config.parallel_config.pipeline_parallel_size = 1
        worker.vllm_config.weight_transfer_config = None
        worker.worker_sentinel = None
        return worker

    def test_init_device_selects_mm_encoder_runner_under_cuda_wrapper(self):
        from vllm_ascend.worker.worker import NPUWorker

        device = object()
        runner = MagicMock()
        events = []

        @contextmanager
        def wrapper():
            events.append("wrapper_enter")
            yield
            events.append("wrapper_exit")

        def make_runner(vllm_config, runner_device):
            events.append("runner")
            return runner

        with (
            patch.object(NPUWorker, "__init__", lambda self, **kwargs: None),
            patch.object(NPUWorker, "_init_device", return_value=device),
            patch(
                "vllm_ascend.worker.worker.get_ascend_config",
                return_value=SimpleNamespace(
                    ascend_compilation_config=SimpleNamespace(
                        enable_static_kernel=False, enable_super_kernel=False, enable_npugraph_ex=False
                    )
                ),
            ),
            patch(
                "vllm.v1.worker.gpu_worker.Worker._init_workspace_and_model_runner",
                new=lambda self: setattr(self, "model_runner", self._make_model_runner()),
            ),
            patch(
                "vllm_ascend.worker.v2.utils.torch_cuda_wrapper",
                side_effect=wrapper,
            ) as torch_cuda_wrapper,
            patch(
                "vllm.v1.worker.mm_encoder_model_runner.MMEncoderModelRunner",
                side_effect=make_runner,
            ) as mm_encoder_runner,
        ):
            worker = NPUWorker()
            worker.vllm_config = SimpleNamespace(is_mm_encoder_only=True)
            worker.rank = 1

            worker.init_device()

        self.assertEqual(events, ["wrapper_enter", "runner", "wrapper_exit"])
        torch_cuda_wrapper.assert_called_once_with()
        mm_encoder_runner.assert_called_once_with(worker.vllm_config, device)
        self.assertIs(worker.model_runner, runner)

    @patch("vllm_ascend.worker.worker.get_ec_transfer")
    @patch("vllm_ascend.worker.worker.has_ec_transfer", return_value=True)
    @patch("vllm_ascend.worker.worker.shared_expert_tp_enable", return_value=False)
    def test_load_model_starts_ec_worker_services(
        self,
        _mock_shared_tp,
        mock_has_ec_transfer,
        mock_get_ec_transfer,
    ):
        """Start MRV2 EC services only after model loading completes."""
        events = []
        connector = mock_get_ec_transfer.return_value
        connector.start_worker_services.side_effect = lambda: events.append("ec")
        worker = self._make_worker_for_lifecycle_test()
        worker.model_runner.load_model.side_effect = lambda: events.append("model")

        worker.load_model()

        self.assertEqual(events, ["model", "ec"])
        mock_has_ec_transfer.assert_called_once_with()
        mock_get_ec_transfer.assert_called_once_with()
        connector.start_worker_services.assert_called_once_with()

    @patch("vllm_ascend.worker.worker.get_ec_transfer")
    @patch("vllm_ascend.worker.worker.has_ec_transfer", return_value=False)
    @patch("vllm_ascend.worker.worker.shared_expert_tp_enable", return_value=False)
    def test_load_model_skips_ec_worker_services_when_disabled(
        self,
        _mock_shared_tp,
        mock_has_ec_transfer,
        mock_get_ec_transfer,
    ):
        worker = self._make_worker_for_lifecycle_test()

        worker.load_model()

        mock_has_ec_transfer.assert_called_once_with()
        mock_get_ec_transfer.assert_not_called()

    @patch("vllm_ascend.worker.worker.ensure_ec_transfer_shutdown")
    @patch("vllm_ascend.worker.worker.ensure_kv_transfer_shutdown")
    def test_shutdown_releases_ec_connector(
        self,
        mock_kv_shutdown,
        mock_ec_shutdown,
    ):
        worker = self._make_worker_for_lifecycle_test()
        worker.profiler = None

        worker.shutdown()

        mock_kv_shutdown.assert_called_once_with()
        mock_ec_shutdown.assert_called_once_with()

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.enable_sp", return_value=False)
    @patch("vllm_ascend.worker.worker.get_pp_group")
    @patch("vllm_ascend.worker.worker.get_tp_group")
    def test_execute_model_middle_rank_pp(
        self, mock_get_tp_group, mock_get_pp_group, mock_enable_sp, mock_get_ascend_config
    ):
        """MRV2 PP middle ranks send intermediate tensors and return None."""
        mock_get_ascend_config.return_value.msmonitor_use_daemon = False
        worker = self._make_worker_for_lifecycle_test()
        worker.log_memory_stats = MagicMock()
        worker.vllm_config.parallel_config.distributed_executor_backend = "mp"
        worker.profiler = None
        worker._pp_send_work = []
        worker.model_runner.is_pooling_model = False
        worker.model_runner.pcp_manager = None
        worker.model_runner.pp_handler.sequence_parallel = frozenset()
        worker.model_runner.execute_model_state.input_batch = SimpleNamespace(num_tokens=1, num_tokens_after_padding=1)
        tp = mock_get_tp_group.return_value
        tp.world_size = 2
        pp = mock_get_pp_group.return_value
        pp.is_first_rank = False
        pp.is_last_rank = False
        hidden = torch.ones(1, 4)
        worker.model_runner.intermediate_tensors = IntermediateTensors({"hidden_states": hidden})
        worker._pp_recv_specs = worker_module._build_pp_recv_specs(worker.model_runner)
        output = IntermediateTensors({"residual": torch.zeros_like(hidden), "hidden_states": hidden})
        specs = worker_module._build_pp_recv_specs(SimpleNamespace(intermediate_tensors=output))
        worker._pp_send_specs = dict(sorted(specs.items()))
        scheduler = SimpleNamespace(total_num_scheduled_tokens=1)
        worker._pp_send_check = worker_module._PPRowCheck(tp.world_size)
        worker._pp_recv_check = worker_module._PPRowCheck(tp.world_size)
        status = worker_module._PP_STATUS
        events = []
        peer_rejected = False

        def gather(rows, local):
            events.append("start")
            for row in rows:
                row.copy_(local)
            if peer_rejected:
                rows[1].fill_(worker_module._PP_REJECTED)
            return SimpleNamespace(wait=lambda: events.append("wait"))

        def send(*args, **kwargs):
            events.append("send")
            return []

        pp.isend_tensor_dict.side_effect = send

        def run_step(_, received):
            events.append("prepare")
            torch.testing.assert_close(received["hidden_states"], hidden)
            return output

        pp.irecv_tensor_dict.return_value = (
            {"hidden_states": hidden, status: (1, 0)},
            [],
            [lambda: events.append("reconstruct")],
        )
        worker.model_runner.execute_model.side_effect = run_step
        with patch.object(tp.cpu_group, "allgather", side_effect=gather):
            self.assertIsNone(worker.execute_model(scheduler))
        self.assertEqual(events, ["start", "prepare", "wait", "reconstruct", "start", "send", "wait"])
        sent = pp.isend_tensor_dict.call_args.args[0]
        self.assertEqual(sent[status], (1, 0))
        self.assertEqual(list(sent), ["hidden_states", "residual", status])
        self.assertEqual(list(output.tensors), ["residual", "hidden_states"])

        # The next stage is already waiting, including when one TP lane has no output.
        pp.is_first_rank = True
        worker.model_runner.execute_model.side_effect = None
        state = worker.model_runner.execute_model_state
        with patch.object(tp.cpu_group, "allgather", side_effect=gather):
            for result in (IntermediateTensors({"hidden_states": hidden}), None, output):
                peer_rejected = result is output
                with self.subTest(result=result, peer_rejected=peer_rejected):
                    worker.model_runner.execute_model_state = state
                    worker.model_runner.execute_model.return_value = result
                    with self.assertRaisesRegex(RuntimeError, "PP intermediate tensors") as exc:
                        worker.execute_model(scheduler)
                    # Neither sender may wait for a sample that will never be broadcast.
                    self.assertIsNone(worker.model_runner.execute_model_state)
                    payload = pp.isend_tensor_dict.call_args.args[0]
                    if peer_rejected:
                        self.assertEqual(payload[status], (1, 0))
                    else:
                        self.assertEqual(payload, {status: str(exc.exception)})

    @patch("vllm_ascend.worker.worker.get_pp_group")
    @patch("vllm_ascend.worker.worker.get_tp_group")
    def test_pp_rejection_reaches_last_stage_before_tp_reconstruction(self, tp_group, pp_group):
        tp = tp_group.return_value
        tp.world_size = 2
        pp = pp_group.return_value
        pp.is_last_rank = False
        message = "PP intermediate tensors: residual has 0 rows, expected 1"
        row_check = worker_module._PPRowCheck(tp.world_size)

        def gather(rows, local, **kwargs):
            for row in rows:
                row.copy_(local)
            rows[1].copy_(peer)
            return MagicMock()

        def errors(reasons, error, group):
            reasons[:] = [error, message]

        with (
            patch.object(tp.cpu_group, "allgather", side_effect=gather),
            patch("torch.distributed.all_gather_object", side_effect=errors),
        ):
            for counts, reason in (
                ((worker_module._PP_REJECTED,) * 2, message),
                ((2, 0), "TP ranks disagree"),
                ((1, 1), "TP ranks disagree"),
            ):
                with self.subTest(counts=counts):
                    # TP0 has a valid shard. It must stop before gathering with TP1.
                    peer = torch.tensor(counts)
                    check = row_check.start((1, 0))
                    with self.assertRaisesRegex(RuntimeError, reason) as exc:
                        check()
                    self.assertEqual(
                        pp.isend_tensor_dict.call_args.args[0], {worker_module._PP_STATUS: str(exc.exception)}
                    )

            pp.is_last_rank = True
            pp.isend_tensor_dict.reset_mock()
            peer = torch.tensor([worker_module._PP_REJECTED] * tp.world_size)
            with self.assertRaisesRegex(RuntimeError, message):
                row_check.start(message)()
            pp.isend_tensor_dict.assert_not_called()

    @patch("vllm_ascend.worker.worker.has_ec_transfer", return_value=False)
    @patch("vllm_ascend.worker.worker.shared_expert_tp_enable", return_value=False)
    def test_load_model_records_and_clears_pp_recv_specs(self, _mock_shared_tp, _mock_has_ec_transfer):
        """load_model records persistent PP buffer specs on non-first ranks and clears them otherwise."""
        worker = self._make_worker_for_lifecycle_test()
        worker.model_runner.intermediate_tensors = IntermediateTensors(
            {
                "hidden_states": torch.zeros(4, 8, dtype=torch.bfloat16),
                "residual": torch.zeros(4, 8, dtype=torch.float32),
            }
        )
        worker.model_runner.pp_handler = SimpleNamespace(sequence_parallel=frozenset({"hidden_states"}))

        worker.load_model()

        self.assertIsNotNone(worker._pp_recv_specs)
        self.assertEqual(set(worker._pp_recv_specs.keys()), {"hidden_states", "residual"})

        # First PP rank / PP=1 has no persistent intermediate buffers.
        worker.model_runner.intermediate_tensors = None
        worker.load_model()
        self.assertIsNone(worker._pp_recv_specs)
        self.assertIsNone(worker._pp_send_specs)

        # The first stage has no receive buffers but still learns the next
        # stage's keys. They may be declared in a different order on each TP rank.
        worker.vllm_config.parallel_config.pipeline_parallel_size = 2
        pp = SimpleNamespace(world_size=2, cpu_group=object(), rank_in_group=0, is_last_rank=False)

        tp = SimpleNamespace(world_size=2, cpu_group=object())
        declared = {"residual": (torch.float32, (8,)), "hidden_states": (torch.bfloat16, (8,))}
        peer = dict(reversed(declared.items()))

        def exchange(specs, local, group):
            if group is pp.cpu_group:
                specs[1] = declared
            else:
                self.assertIs(group, tp.cpu_group)
                specs[:] = [local, [None, peer]]

        with (
            patch("vllm_ascend.worker.worker.get_pp_group", return_value=pp),
            patch("vllm_ascend.worker.worker.get_tp_group", return_value=tp),
            patch("torch.distributed.all_gather_object", side_effect=exchange),
        ):
            worker.load_model()
            self.assertEqual(list(worker._pp_send_specs), ["hidden_states", "residual"])
            peer["aaa"] = peer.pop("residual")
            with self.assertRaisesRegex(RuntimeError, "TP ranks disagree on pipeline tensor specs"):
                worker.load_model()

    @patch("vllm_ascend.worker.worker.has_ec_transfer", return_value=False)
    @patch("vllm_ascend.worker.worker.shared_expert_tp_enable", return_value=False)
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.enable_sp", return_value=False)
    @patch("vllm_ascend.worker.worker.get_pp_group")
    @patch("vllm_ascend.worker.worker.get_tp_group")
    def test_execute_model_validates_pp_intermediate_tensors_every_step(
        self,
        _mock_get_tp_group,
        mock_get_pp_group,
        _mock_enable_sp,
        mock_get_ascend_config,
        _mock_shared_tp,
        _mock_has_ec_transfer,
    ):
        """PP receive checks exact keys, dtypes and trailing shapes after postprocess on every step."""
        mock_get_ascend_config.return_value = SimpleNamespace(msmonitor_use_daemon=False)

        _mock_get_tp_group.return_value.world_size = 1
        worker = self._make_worker_for_lifecycle_test()
        worker.log_memory_stats = MagicMock()
        worker.vllm_config.parallel_config.distributed_executor_backend = "ray"
        worker.profiler = None
        worker._pp_send_work = []
        worker.model_runner.is_pooling_model = False
        worker.model_runner.pcp_manager = None
        worker.model_runner.intermediate_tensors = IntermediateTensors(
            {
                "hidden_states": torch.zeros(4, 8, dtype=torch.bfloat16),
                "residual": torch.zeros(4, 8, dtype=torch.bfloat16),
            }
        )
        worker.model_runner.pp_handler = SimpleNamespace(sequence_parallel=frozenset())
        worker.load_model()

        mock_pp_group = MagicMock()
        mock_pp_group.is_first_rank = False
        mock_pp_group.is_last_rank = True
        mock_get_pp_group.return_value = mock_pp_group

        persistent = worker.model_runner.intermediate_tensors

        def fake_runner_execute(_scheduler_output, intermediate_tensors):
            received = intermediate_tensors.tensors
            for key, dst in persistent.items():
                dst[:2].copy_(received[key])
            return None

        worker.model_runner.execute_model.side_effect = fake_runner_execute
        scheduler_output = SimpleNamespace(total_num_scheduled_tokens=2)

        # Step 1: postprocess reshapes a sharded 1D slice into (2, 8) before validation runs.
        step1_tensors = {
            "hidden_states": torch.ones(16, dtype=torch.bfloat16),
            "residual": torch.ones(2, 8, dtype=torch.bfloat16),
        }

        def all_gather_reshape():
            step1_tensors["hidden_states"] = step1_tensors["hidden_states"].reshape(2, 8)

        mock_pp_group.irecv_tensor_dict.return_value = (step1_tensors, [], [all_gather_reshape])
        worker.execute_model(scheduler_output)
        for _, dst in persistent.items():
            torch.testing.assert_close(dst[:2], torch.ones_like(dst[:2]))

        # Step 2: check still enforces on subsequent steps (not first-step-only).
        mismatch_cases = {
            "dtype_mismatch": {
                "hidden_states": torch.zeros(2, 8, dtype=torch.bfloat16),
                "residual": torch.zeros(2, 8, dtype=torch.float32),
            },
            "missing_key": {
                "hidden_states": torch.zeros(2, 8, dtype=torch.bfloat16),
            },
            "extra_key": {
                "hidden_states": torch.zeros(2, 8, dtype=torch.bfloat16),
                "residual": torch.zeros(2, 8, dtype=torch.bfloat16),
                "extra": torch.zeros(2, 8, dtype=torch.bfloat16),
            },
            "trailing_shape_mismatch": {
                "hidden_states": torch.zeros(2, 1, 8, dtype=torch.bfloat16),
                "residual": torch.zeros(2, 8, dtype=torch.bfloat16),
            },
            "extra_residual_row": {
                "hidden_states": torch.zeros(2, 8, dtype=torch.bfloat16),
                "residual": torch.zeros(3, 8, dtype=torch.bfloat16),
            },
            "short_residual": {
                "hidden_states": torch.zeros(2, 8, dtype=torch.bfloat16),
                "residual": torch.zeros(1, 8, dtype=torch.bfloat16),
            },
        }
        for case_name, bad_tensors in mismatch_cases.items():
            with self.subTest(case=case_name):
                mock_pp_group.irecv_tensor_dict.return_value = (bad_tensors, [], None)
                with self.assertRaisesRegex(RuntimeError, "PP intermediate tensors"):
                    worker.execute_model(scheduler_output)
                for _, dst in persistent.items():
                    torch.testing.assert_close(dst[:2], torch.ones_like(dst[:2]))

        worker._pp_recv_specs = None
        mock_pp_group.irecv_tensor_dict.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "Missing PP intermediate tensor specs"):
            worker.execute_model(scheduler_output)
        mock_pp_group.irecv_tensor_dict.assert_not_called()

    @patch("vllm_ascend.worker.worker.get_tp_group")
    def test_pp_receive_uses_local_tokens_and_per_tensor_sharding(self, tp_group):
        tp_group.return_value.world_size = 2
        keys = ("hidden_states", "residual")
        runner = SimpleNamespace(
            intermediate_tensors=IntermediateTensors(
                {k: torch.empty(8, 4) for k in keys} | {"positions": torch.empty(8)}
            ),
            pp_handler=SimpleNamespace(sequence_parallel=frozenset(keys)),
        )
        specs = worker_module._build_pp_recv_specs(runner)
        pcp = SimpleNamespace(_local_batch=SimpleNamespace(num_tokens=5))
        # Only main declares sharded rows. Positions always contain every local token.
        rows = 5 if vllm_version_is("0.35.0") else 3
        received = {k: torch.ones(rows, 4) for k in keys} | {"positions": torch.ones(5)}
        worker_module._check_pp_tensors(received, specs, 10, pcp_manager=pcp)
        for key in received:
            with self.assertRaisesRegex(RuntimeError, key):
                worker_module._check_pp_tensors({**received, key: received[key][:-1]}, specs, 10, pcp_manager=pcp)
        with self.assertRaisesRegex(RuntimeError, "positions"):
            worker_module._check_pp_tensors({**received, "positions": torch.tensor(1.0)}, specs, 10, pcp_manager=pcp)

        if not vllm_version_is("0.35.0"):
            # A different sender graph is valid, but all SP keys must use its padding.
            padded = {**received, **{k: torch.ones(4, 4) for k in keys}}
            worker_module._check_pp_tensors(padded, specs, 10, pcp_manager=pcp)
            worker_module._check_pp_tensors(padded, specs, 5, padded_tokens=8)
            worker_module._check_pp_tensors(received, specs, 5, padded_tokens=6)
            with self.assertRaisesRegex(RuntimeError, "residual"):
                worker_module._check_pp_tensors(
                    {**padded, "residual": received["residual"]}, specs, 10, pcp_manager=pcp
                )
            with self.assertRaisesRegex(RuntimeError, "hidden_states"):
                worker_module._check_pp_tensors(received, specs, 5, padded_tokens=8)
            with self.assertRaisesRegex(RuntimeError, "hidden_states"):
                worker_module._check_pp_tensors(
                    {**received, "hidden_states": torch.ones(6, 4)}, specs, 10, pcp_manager=pcp
                )

        pcp._local_batch.num_tokens = 0
        empty = {k: v[:0] for k, v in received.items()}
        worker_module._check_pp_tensors(empty, specs, 10, pcp_manager=pcp)
        with self.assertRaisesRegex(RuntimeError, "positions"):
            worker_module._check_pp_tensors({**empty, "positions": torch.ones(1)}, specs, 10, pcp_manager=pcp)

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.get_pp_group")
    def test_execute_model_pooling_uses_pool_output(self, mock_get_pp_group, mock_get_ascend_config):
        """MRV2 pooling must finish in execute_model instead of sampling logits."""
        from vllm.v1.outputs import ModelRunnerOutput

        from vllm_ascend.worker.worker import NPUWorker

        mock_ascend_config = MagicMock()
        mock_ascend_config.msmonitor_use_daemon = False
        mock_get_ascend_config.return_value = mock_ascend_config
        mock_get_pp_group.return_value.is_first_rank = True

        with patch.object(NPUWorker, "__init__", lambda self, **kwargs: None):
            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.model_runner.is_pooling_model = True
            worker.vllm_config = MagicMock()
            worker.profiler = None
            worker._pp_send_work = []

            pooling_output = ModelRunnerOutput(req_ids=[])
            worker.model_runner.execute_model.return_value = None
            worker.model_runner.pool.return_value = pooling_output

            scheduler_output = MagicMock()
            scheduler_output.total_num_scheduled_tokens = 1

            result = worker.execute_model(scheduler_output)

        self.assertIs(result, pooling_output)
        worker.model_runner.execute_model.assert_called_once()
        worker.model_runner.pool.assert_called_once_with()

    @staticmethod
    def _make_v2_warmup_worker(lmhead_tp, finegrained_graph):
        """Common fixture for the V2 Triton warmup skip conditions.

        Returns an open ExitStack holding the patches: the caller must keep
        it active (addCleanup(stack.close)) while calling
        compile_or_warm_up_model(), exactly like the original separate tests
        which ran the call inside the patch context.
        """
        from vllm_ascend.worker.worker import NPUWorker

        ascend_config = SimpleNamespace(
            ascend_compilation_config=SimpleNamespace(enable_npugraph_ex=False),
            enable_cpu_binding=False,
        )
        stack = ExitStack()
        stack.enter_context(patch.object(NPUWorker, "__init__", lambda x, **kwargs: None))
        stack.enter_context(patch.object(NPUWorker, "_warm_up_atb"))
        stack.enter_context(patch.object(kw_module, "kernel_warmup"))
        stack.enter_context(patch("vllm.triton_utils.HAS_TRITON", True))
        stack.enter_context(patch("vllm_ascend.utils.lmhead_tp_enable", return_value=lmhead_tp))
        mock_warmup_kernels = stack.enter_context(patch("vllm.v1.worker.gpu.warmup.warmup_kernels"))
        stack.enter_context(patch("vllm_ascend.worker.worker.get_ascend_config", return_value=ascend_config))
        profile = stack.enter_context(patch("vllm_ascend.worker.worker.get_current_hardware_profile"))
        stack.enter_context(patch("vllm_ascend.worker.worker.set_random_seed"))
        profile.return_value = get_hardware_profile(AscendDeviceType.A2)
        worker = NPUWorker()
        worker.model_runner = MagicMock()
        worker.model_runner.supports_v2_triton_warmup.return_value = False
        worker.model_runner._finegrained_tp_requires_graph = finegrained_graph
        worker.vllm_config = MagicMock(attention_config=AttentionConfig())
        worker.vllm_config.kernel_config = MagicMock()
        worker.vllm_config.kernel_config.enable_jit_warmup = True
        worker.model_config = MagicMock()
        worker.model_config.enforce_eager = True
        worker.model_config.seed = 12345
        worker.cache_config = MagicMock()
        worker.cache_config.kv_cache_memory_bytes = 1024
        worker.vllm_config.compilation_config = MagicMock()
        worker.vllm_config.compilation_config.compile_sizes = []
        worker.vllm_config.compilation_config.cudagraph_capture_sizes = []
        worker.vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        worker.vllm_config.compilation_config.get_compile_ranges.return_value = []
        return worker, mock_warmup_kernels, stack

    def test_compile_or_warm_up_model_skips_v2_warmup(self):
        """V2 Triton warmup must be skipped when either skip condition applies.

        The upstream warmup sampler asks for prompt_logprobs, which
        NPUModelRunner.sample_tokens does not implement yet (lmhead TP), and
        the warmup runs before capture_model(), so fine-grained TP graph
        requirements would raise in _check_finegrained_tp_graph_step."""
        for lmhead_tp, finegrained_graph in ((True, False), (False, True)):
            with self.subTest(lmhead_tp=lmhead_tp, finegrained_graph=finegrained_graph):
                worker, mock_warmup_kernels, stack = self._make_v2_warmup_worker(lmhead_tp, finegrained_graph)
                self.addCleanup(stack.close)
                worker.compile_or_warm_up_model()
                mock_warmup_kernels.assert_not_called()

    def test_compile_or_warm_up_model_runs_v2_warmup_when_supported(self):
        """V2 Triton warmup runs when neither skip condition applies."""
        from vllm_ascend.distributed.expert_transfer.expert_offload_manager import ExpertOffloadManager
        from vllm_ascend.worker.worker import NPUWorker

        ascend_config = SimpleNamespace(
            ascend_compilation_config=SimpleNamespace(enable_npugraph_ex=False),
            enable_cpu_binding=False,
        )
        manager = ExpertOffloadManager()
        with (
            patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
            patch.object(NPUWorker, "_warm_up_atb"),
            patch.object(kw_module, "kernel_warmup"),
            patch("vllm.triton_utils.HAS_TRITON", True),
            patch("vllm_ascend.utils.lmhead_tp_enable", return_value=False),
            patch("vllm.v1.worker.gpu.warmup.warmup_kernels") as mock_warmup_kernels,
            patch("vllm_ascend.worker.worker.get_ascend_config", return_value=ascend_config),
            patch("vllm_ascend.worker.worker.get_current_hardware_profile") as profile,
            patch("vllm_ascend.worker.worker.set_random_seed"),
            patch.object(torch.npu, "mem_get_info", return_value=(16 << 30, 64 << 30)),
            patch.object(torch.npu, "empty_cache"),
        ):
            profile.return_value = get_hardware_profile(AscendDeviceType.A2)
            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.model_runner.supports_v2_triton_warmup.return_value = True
            worker.model_runner._finegrained_tp_requires_graph = False
            worker.model_runner.max_num_tokens = 8192
            worker.model_runner.model = SimpleNamespace(_expert_offload_manager=manager)
            worker.vllm_config = MagicMock(attention_config=AttentionConfig())
            worker.vllm_config.kernel_config = MagicMock()
            worker.vllm_config.kernel_config.enable_jit_warmup = True
            worker.model_config = MagicMock()
            worker.model_config.enforce_eager = True
            worker.model_config.seed = 12345
            worker.cache_config = MagicMock()
            worker.cache_config.kv_cache_memory_bytes = 1024
            worker.vllm_config.compilation_config = MagicMock()
            worker.vllm_config.compilation_config.compile_sizes = []
            worker.vllm_config.compilation_config.cudagraph_capture_sizes = []
            worker.vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
            worker.vllm_config.compilation_config.get_compile_ranges.return_value = []
            mock_warmup_kernels.side_effect = lambda *args, **kwargs: manager.prepare_cache_observation(
                1, has_prefill=False
            )

            worker.compile_or_warm_up_model()

            mock_warmup_kernels.assert_called_once_with(worker.model_runner, worker.execute_model, worker.sample_tokens)
            assert manager.num_observed_tokens == 0
            manager.prepare_cache_observation(1, has_prefill=False)
            assert manager.num_observed_tokens == 1

    def test_compile_or_warm_up_model_skips_v2_warmup_for_encoder_only_runner(self):
        """Encoder-only workers use the upstream MMEncoderModelRunner.

        That runner has no supports_v2_triton_warmup(), so the capability gate
        must default to False instead of raising AttributeError at startup.
        """
        from vllm_ascend.worker.worker import NPUWorker

        ascend_config = SimpleNamespace(
            ascend_compilation_config=SimpleNamespace(enable_npugraph_ex=False),
            enable_cpu_binding=False,
        )
        with (
            patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
            patch.object(NPUWorker, "_warm_up_atb"),
            patch.object(kw_module, "kernel_warmup"),
            patch("vllm.triton_utils.HAS_TRITON", True),
            patch("vllm.v1.worker.gpu.warmup.warmup_kernels") as mock_warmup_kernels,
            patch("vllm_ascend.worker.worker.get_ascend_config", return_value=ascend_config),
            patch("vllm_ascend.worker.worker.get_current_hardware_profile") as profile,
            patch("vllm_ascend.worker.worker.set_random_seed"),
        ):
            profile.return_value = get_hardware_profile(AscendDeviceType.A2)
            worker = NPUWorker()
            # Shaped like the upstream MMEncoderModelRunner: no warmup capability.
            worker.model_runner = SimpleNamespace(
                _dummy_run=lambda size: None,
                capture_model=lambda: 0,
                # An encoder-only runner is a pooling model, so the
                # post-capture sampler warmup is skipped.
                is_pooling_model=True,
            )
            worker.vllm_config = MagicMock(attention_config=AttentionConfig())
            worker.vllm_config.kernel_config = MagicMock()
            worker.vllm_config.kernel_config.enable_jit_warmup = True
            worker.model_config = MagicMock()
            worker.model_config.enforce_eager = True
            worker.model_config.seed = 12345
            worker.cache_config = MagicMock()
            worker.cache_config.kv_cache_memory_bytes = 1024
            worker.vllm_config.compilation_config = MagicMock()
            worker.vllm_config.compilation_config.compile_sizes = []
            worker.vllm_config.compilation_config.cudagraph_capture_sizes = []
            worker.vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
            worker.vllm_config.compilation_config.get_compile_ranges.return_value = []

            worker.compile_or_warm_up_model()

            mock_warmup_kernels.assert_not_called()

    def test_compile_or_warm_up_model_scales_the_warmup_batch_under_memory_pressure(self):
        """A tight device scales the warmup batch down instead of OOMing.

        The dummy forwards allocate real activation buffers on top of the
        profiled weights and KV cache. With little free memory the batch is
        scaled to fit, and the original limit is restored afterwards.
        """
        from vllm_ascend.worker.worker import NPUWorker

        ascend_config = SimpleNamespace(
            ascend_compilation_config=SimpleNamespace(enable_npugraph_ex=False),
            enable_cpu_binding=False,
        )
        seen_max_num_tokens: list[int] = []
        with (
            patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
            patch.object(NPUWorker, "_warm_up_atb"),
            patch.object(kw_module, "kernel_warmup"),
            patch("vllm.triton_utils.HAS_TRITON", True),
            patch("vllm_ascend.utils.lmhead_tp_enable", return_value=False),
            patch("vllm.v1.worker.gpu.warmup.warmup_kernels") as mock_warmup_kernels,
            patch("vllm_ascend.worker.worker.get_ascend_config", return_value=ascend_config),
            patch("vllm_ascend.worker.worker.get_current_hardware_profile") as profile,
            patch("vllm_ascend.worker.worker.set_random_seed"),
            # 2 GiB free against the 16 GiB headroom: an eighth fits.
            patch.object(torch.npu, "mem_get_info", return_value=(2 << 30, 64 << 30)),
            patch.object(torch.npu, "empty_cache"),
        ):
            profile.return_value = get_hardware_profile(AscendDeviceType.A2)
            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.model_runner.supports_v2_triton_warmup.return_value = True
            worker.model_runner._finegrained_tp_requires_graph = False
            worker.model_runner.max_num_tokens = 8192
            worker.vllm_config = MagicMock(attention_config=AttentionConfig())
            worker.vllm_config.kernel_config = MagicMock()
            worker.vllm_config.kernel_config.enable_jit_warmup = True
            worker.model_config = MagicMock()
            worker.model_config.enforce_eager = True
            worker.model_config.seed = 12345
            worker.cache_config = MagicMock()
            worker.cache_config.kv_cache_memory_bytes = 1024
            worker.vllm_config.compilation_config = MagicMock()
            worker.vllm_config.compilation_config.compile_sizes = []
            worker.vllm_config.compilation_config.cudagraph_capture_sizes = []
            worker.vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
            worker.vllm_config.compilation_config.get_compile_ranges.return_value = []
            mock_warmup_kernels.side_effect = lambda *args, **kwargs: seen_max_num_tokens.append(
                worker.model_runner.max_num_tokens
            )

            worker.compile_or_warm_up_model()

            mock_warmup_kernels.assert_called_once()
            # Scaled to 2/8 of 8192 while warming, restored afterwards.
            assert seen_max_num_tokens == [1024]
            assert worker.model_runner.max_num_tokens == 8192

    def test_compile_or_warm_up_model_survives_warmup_oom(self):
        """A warmup OOM must not fail engine startup.

        Warming up is an optimization; when the dummy forwards cannot fit, the
        kernels compile on first use instead. The batch limit is restored and
        the allocator cache is emptied either way.
        """
        from vllm_ascend.distributed.expert_transfer.expert_offload_manager import ExpertOffloadManager
        from vllm_ascend.worker.worker import NPUWorker

        ascend_config = SimpleNamespace(
            ascend_compilation_config=SimpleNamespace(enable_npugraph_ex=False),
            enable_cpu_binding=False,
        )
        manager = ExpertOffloadManager()
        seen_suppressed: list[bool] = []

        def oom_warmup(*args, **kwargs):
            seen_suppressed.append(manager.observation_suppressed)
            raise torch.OutOfMemoryError("NPU out of memory")

        with (
            patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
            patch.object(NPUWorker, "_warm_up_atb"),
            patch.object(kw_module, "kernel_warmup"),
            patch("vllm.triton_utils.HAS_TRITON", True),
            patch("vllm_ascend.utils.lmhead_tp_enable", return_value=False),
            patch("vllm.v1.worker.gpu.warmup.warmup_kernels", side_effect=oom_warmup) as mock_warmup_kernels,
            patch("vllm_ascend.worker.worker.get_ascend_config", return_value=ascend_config),
            patch("vllm_ascend.worker.worker.get_current_hardware_profile") as profile,
            patch("vllm_ascend.worker.worker.set_random_seed"),
            patch.object(torch.npu, "mem_get_info", return_value=(4 << 30, 64 << 30)),
            patch.object(torch.npu, "empty_cache") as mock_empty_cache,
        ):
            profile.return_value = get_hardware_profile(AscendDeviceType.A2)
            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.model_runner.supports_v2_triton_warmup.return_value = True
            worker.model_runner._finegrained_tp_requires_graph = False
            worker.model_runner.max_num_tokens = 8192
            worker.model_runner.model = SimpleNamespace(_expert_offload_manager=manager)
            worker.vllm_config = MagicMock(attention_config=AttentionConfig())
            worker.vllm_config.kernel_config = MagicMock()
            worker.vllm_config.kernel_config.enable_jit_warmup = True
            worker.model_config = MagicMock()
            worker.model_config.enforce_eager = True
            worker.model_config.seed = 12345
            worker.cache_config = MagicMock()
            worker.cache_config.kv_cache_memory_bytes = 1024
            worker.vllm_config.compilation_config = MagicMock()
            worker.vllm_config.compilation_config.compile_sizes = []
            worker.vllm_config.compilation_config.cudagraph_capture_sizes = []
            worker.vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
            worker.vllm_config.compilation_config.get_compile_ranges.return_value = []

            worker.compile_or_warm_up_model()  # must not raise

            mock_warmup_kernels.assert_called_once()
            assert worker.model_runner.max_num_tokens == 8192
            worker.model_runner.kv_connector.set_disabled.assert_called_once_with(False)
            assert mock_empty_cache.called
            assert seen_suppressed == [True]
            assert manager.observation_suppressed is False

    def test_compile_or_warm_up_model_releases_leftover_warmup_request_slots(self):
        """Slots held by synthetic warmup requests must not leak.

        Their cleanup runs through the upstream scheduler path, which can leave
        ids registered; the next real request would then hit "No free indices".
        Real requests must be left untouched.
        """
        from vllm_ascend.worker.worker import NPUWorker

        ascend_config = SimpleNamespace(
            ascend_compilation_config=SimpleNamespace(enable_npugraph_ex=False),
            enable_cpu_binding=False,
        )
        with (
            patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
            patch.object(NPUWorker, "_warm_up_atb"),
            patch.object(kw_module, "kernel_warmup"),
            patch("vllm.triton_utils.HAS_TRITON", True),
            patch("vllm_ascend.utils.lmhead_tp_enable", return_value=False),
            patch("vllm.v1.worker.gpu.warmup.warmup_kernels"),
            patch("vllm_ascend.worker.worker.get_ascend_config", return_value=ascend_config),
            patch("vllm_ascend.worker.worker.get_current_hardware_profile") as profile,
            patch("vllm_ascend.worker.worker.set_random_seed"),
            patch.object(torch.npu, "mem_get_info", return_value=(16 << 30, 64 << 30)),
            patch.object(torch.npu, "empty_cache"),
        ):
            profile.return_value = get_hardware_profile(AscendDeviceType.A2)
            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.model_runner.supports_v2_triton_warmup.return_value = True
            worker.model_runner._finegrained_tp_requires_graph = False
            worker.model_runner.max_num_tokens = 8192
            worker.model_runner.req_states = SimpleNamespace(
                req_id_to_index={
                    "_warmup_0_": 0,
                    "_context_warmup_1_": 1,
                    "_v2_mixed_warmup_2_": 2,
                    "real-request": 3,
                },
                remove_request=MagicMock(),
            )
            worker.vllm_config = MagicMock(attention_config=AttentionConfig())
            worker.vllm_config.kernel_config = MagicMock()
            worker.vllm_config.kernel_config.enable_jit_warmup = True
            worker.model_config = MagicMock()
            worker.model_config.enforce_eager = True
            worker.model_config.seed = 12345
            worker.cache_config = MagicMock()
            worker.cache_config.kv_cache_memory_bytes = 1024
            worker.vllm_config.compilation_config = MagicMock()
            worker.vllm_config.compilation_config.compile_sizes = []
            worker.vllm_config.compilation_config.cudagraph_capture_sizes = []
            worker.vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
            worker.vllm_config.compilation_config.get_compile_ranges.return_value = []

            worker.compile_or_warm_up_model()

            released = [call.args[0] for call in worker.model_runner.req_states.remove_request.call_args_list]
            assert sorted(released) == [
                "_context_warmup_1_",
                "_v2_mixed_warmup_2_",
                "_warmup_0_",
            ]


class TestNPUWorkerV2WeightUpdate(TestBase):
    def setUp(self):
        super().setUp()
        ascend_config = patch(
            "vllm_ascend.worker.worker.get_ascend_config",
            return_value=SimpleNamespace(weight_nz_mode=0),
        )
        ascend_config.start()
        self.addCleanup(ascend_config.stop)

    @staticmethod
    def _make_worker():
        from vllm_ascend.worker.worker import NPUWorker

        worker = NPUWorker.__new__(NPUWorker)
        target = torch.nn.Linear(2, 2)
        draft = torch.nn.Linear(2, 2)
        worker.weight_transfer_engine = MagicMock(supports_draft_weight_update=True)
        worker._staging_future = None
        worker._weight_update_active = False
        worker._weight_update_is_draft = False
        worker._incomplete_weight_updates = set()
        worker._kv_cache_reclaimable = False
        worker._weight_update_kv_cache_loan = ExitStack()
        worker.use_v2_model_runner = True
        worker.parallel_config = SimpleNamespace(pipeline_parallel_size=1, data_parallel_index=0, world_size=1)
        worker.rank = 0
        worker.vllm_config = SimpleNamespace(
            weight_transfer_config=SimpleNamespace(backend="hccl"),
            speculative_config=SimpleNamespace(draft_model_config=object(), prefill_context_kv_only=False),
        )
        worker.speculative_config = worker.vllm_config.speculative_config
        worker.vllm_config.parallel_config = worker.parallel_config
        worker.model_runner = SimpleNamespace(
            get_model=lambda: target,
            get_draft_model=lambda: draft,
            extensible_kv_cache=None,
            reset_lora_state=MagicMock(),
            on_target_weights_replaced=MagicMock(),
        )
        return worker, draft

    def test_draft_update_then_target_update(self):
        worker, draft = self._make_worker()
        engine = worker.weight_transfer_engine
        worker.start_draft_weight_update()
        if not vllm_version_is("0.33.0"):
            assert worker.has_incomplete_weight_update()
        engine.set_weight_update_target.assert_called_once_with(
            draft, worker.vllm_config.speculative_config.draft_model_config
        )
        worker.update_weights({})
        worker.finish_weight_update()
        self.assertFalse(worker._weight_update_active)
        if not vllm_version_is("0.33.0"):
            assert not worker.has_incomplete_weight_update()
        worker.model_runner.reset_lora_state.assert_not_called()
        worker.model_runner.on_target_weights_replaced.assert_not_called()
        engine.reset_weight_update_target.assert_called_once_with()

        worker.start_weight_update()
        worker.finish_weight_update()
        engine.update_weights.assert_called_once_with({})
        self.assertEqual(engine.start_weight_update.call_count, 2)
        self.assertEqual(engine.finish_weight_update.call_count, 2)
        self.assertEqual(engine.reset_weight_update_target.call_count, 2)
        worker.model_runner.on_target_weights_replaced.assert_called_once_with()
        worker.model_runner.reset_lora_state.assert_not_called()

    def test_update_weights_selects_dp2_tp2_worker_payload(self):
        dp_size, tp_size = 2, 2
        payloads = [{"names": [f"worker_{rank}.weight"], "size": rank + 1} for rank in range(dp_size * tp_size)]
        for is_draft in (False, True):
            for dp_index in range(dp_size):
                for tp_rank in range(tp_size):
                    with self.subTest(is_draft=is_draft, dp_index=dp_index, tp_rank=tp_rank):
                        worker, _ = self._make_worker()
                        worker.rank = tp_rank
                        worker.parallel_config = SimpleNamespace(
                            data_parallel_index=dp_index,
                            tensor_parallel_size=tp_size,
                            pipeline_parallel_size=1,
                            world_size=tp_size,
                        )
                        worker.vllm_config.parallel_config = worker.parallel_config
                        if is_draft:
                            worker.start_draft_weight_update()
                        else:
                            worker.start_weight_update()

                        engine = worker.weight_transfer_engine
                        expected_payload = payloads[dp_index * tp_size + tp_rank]
                        worker.update_weights(payloads)
                        engine.update_weights.assert_called_once_with(expected_payload)
                        assert engine.update_weights.call_args.args[0] is expected_payload

                        engine.update_weights.reset_mock()
                        worker.update_weights(expected_payload)
                        engine.update_weights.assert_called_once_with(expected_payload)
                        assert engine.update_weights.call_args.args[0] is expected_payload
                        worker.finish_weight_update()

    def test_failed_draft_update_follows_upstream_lifecycle(self):
        for operation in ("start_weight_update", "update_weights", "finish_weight_update"):
            with self.subTest(operation=operation), patch.dict("os.environ", {"VLLM_RELOAD_MODE": "layerwise"}):
                worker, _ = self._make_worker()
                engine = worker.weight_transfer_engine

                def fail_reload(*args, worker=worker):
                    if not vllm_version_is("0.33.0"):
                        assert worker.has_incomplete_weight_update()
                    raise RuntimeError("reload failed")

                getattr(engine, operation).side_effect = fail_reload
                with self.assertRaisesRegex(RuntimeError, "reload failed"):
                    worker.start_draft_weight_update()
                    worker.update_weights({})
                    worker.finish_weight_update()
                # The release keeps a failed layerwise FINISH active. Main
                # ends the session on every failed FINISH so a full retry can start.
                engine.reset_weight_update_target.assert_called_once_with()
                assert not worker._weight_update_active
                worker.model_runner.reset_lora_state.assert_not_called()
                worker.model_runner.on_target_weights_replaced.assert_not_called()
                if not vllm_version_is("0.33.0"):
                    from vllm.v1.engine.core import EngineCore

                    core = SimpleNamespace(
                        is_sleeping=lambda: False,
                        collective_rpc=lambda method, worker=worker: [getattr(worker, method)()],
                    )
                    assert not EngineCore.is_inference_ready(core)

    def test_draft_capability_follows_engine_support(self):
        for engine_support in (True, False):
            with self.subTest(engine_support=engine_support):
                worker, _ = self._make_worker()
                worker.weight_transfer_engine.supports_draft_weight_update = engine_support
                self.assertEqual(worker.supports_draft_weight_updates(), engine_support)
                if not engine_support:
                    with self.assertRaisesRegex(RuntimeError, "does not support draft model weight updates"):
                        worker.start_draft_weight_update()
                    worker.weight_transfer_engine.set_weight_update_target.assert_not_called()

    def test_draft_update_rejects_runner_without_draft_model(self):
        worker, _ = self._make_worker()
        worker.model_runner.get_draft_model = lambda: None
        self.assertFalse(worker.supports_draft_weight_updates())
        with self.assertRaisesRegex(RuntimeError, "no draft model is configured"):
            worker.start_draft_weight_update()
        worker.weight_transfer_engine.start_weight_update.assert_not_called()


@pytest.mark.parametrize("with_kv_transfer", [False, True])
@pytest.mark.parametrize("use_compress", [False, True])
def test_mrv2_block_outermost_hybrid_budget_respects_shared_backing(with_kv_transfer, use_compress):
    from vllm_ascend.worker.worker import NPUWorker

    compressed_spec = MLAAttentionSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.float16,
        tokens_per_state=4,
    )
    mamba_spec = MambaSpec(
        block_size=8,
        shapes=((2, 4),),
        dtypes=(torch.float32,),
    )
    groups = [
        KVCacheGroupSpec(
            layer_names=["compressed_attn"],
            kv_cache_spec=compressed_spec,
        ),
        KVCacheGroupSpec(
            layer_names=["linear_attn"],
            kv_cache_spec=mamba_spec,
        ),
    ]
    worker = NPUWorker.__new__(NPUWorker)
    worker.model_config = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen4_exp"))
    worker.vllm_config = SimpleNamespace(
        attention_config=AttentionConfig(),
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC),
        kv_transfer_config=(
            KVTransferConfig(kv_connector="MooncakeConnector", kv_role="kv_both") if with_kv_transfer else None
        ),
    )
    worker.get_kv_cache_spec = MagicMock(
        return_value={
            "compressed_attn": compressed_spec,
            "linear_attn": mamba_spec,
        }
    )
    worker.get_kv_cache_layer_configs = lambda: make_layer_cache_configs(worker.get_kv_cache_spec())
    for use_sparse in (False, True):
        worker.model_runner = SimpleNamespace(
            supports_standardized_shared_kv_backing=True,
            use_sparse=use_sparse,
            use_compress=use_compress,
        )
        with patch(
            "vllm_ascend.worker.worker.get_kv_cache_groups",
            return_value=groups,
        ):
            expected = 8230 if use_sparse or use_compress else 12345
            assert worker._scale_kv_cache_memory_for_multi_group(12345) == expected
