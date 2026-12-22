import importlib
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, call, patch

import torch
from vllm.config import CacheConfig, ModelConfig, ParallelConfig, ProfilerConfig, VllmConfig
from vllm.config.attention import AttentionConfig
from vllm.sequence import IntermediateTensors
from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

from tests.ut.base import TestBase
from tests.ut.kvpp_utils import (
    layer_name,
    make_dspark_kvpp_case,
    make_kvpp_config,
    make_kvpp_specs,
    make_layer_cache_configs,
)
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.core.kv_cache_placement import create_kvpp_cache_allocation_plan
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbState
from vllm_ascend.utils import get_potential_max_tokens, vllm_version_is
from vllm_ascend.worker import worker as worker_module

init_cached_hf_modules_path = "vllm.utils.import_utils.init_cached_hf_modules"
kw_module = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")


class TestPPSequenceParallelTransport(unittest.TestCase):
    @patch("vllm.config.get_current_vllm_config", side_effect=AssertionError("No current config"))
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.get_pp_group")
    @patch("vllm_ascend.worker.worker.get_tp_group")
    def test_transport_without_current_config(self, tp_group, pp_group, ascend_config, _current_config):
        from vllm_ascend.worker.worker import NPUWorker

        ascend_config.return_value.msmonitor_use_daemon = False
        pp_group.return_value.is_first_rank = False
        pp_group.return_value.is_last_rank = False
        pp_group.return_value.irecv_tensor_dict.return_value = ({"hidden_states": torch.ones(2, 4)}, [], [])
        for sp_enabled in (False, True):
            for forward_pass in (False, True):
                with self.subTest(sp=sp_enabled, forward=forward_pass):
                    pp_group.return_value.reset_mock()
                    worker = NPUWorker.__new__(NPUWorker)
                    worker.vllm_config = SimpleNamespace(
                        parallel_config=SimpleNamespace(
                            use_sequence_parallel_moe=sp_enabled,
                            distributed_executor_backend="mp",
                        )
                    )
                    worker.log_memory_stats = MagicMock()
                    worker._pp_send_work = []
                    worker.profiler = None
                    output = IntermediateTensors({"hidden_states": torch.ones(2, 4)})
                    output.kv_connector_output = None
                    worker.model_runner = MagicMock()
                    worker.model_runner.execute_model.return_value = output
                    scheduler_output = SimpleNamespace(total_num_scheduled_tokens=int(forward_pass))

                    self.assertIsNone(worker.execute_model(scheduler_output))

                    group = None if sp_enabled else tp_group.return_value
                    if forward_pass:
                        pp_group.return_value.irecv_tensor_dict.assert_called_once_with(all_gather_group=group)
                    else:
                        pp_group.return_value.irecv_tensor_dict.assert_not_called()
                    pp_group.return_value.isend_tensor_dict.assert_called_once_with(
                        output.tensors, all_gather_group=group
                    )


def _attach_sleep_backend(worker) -> None:
    """Wire the Ascend backend into a worker created via __new__."""
    worker.model_config = SimpleNamespace(
        sleep_mode_backend="camem",
        sleep_preserve_parameter_names=[],
    )
    if not hasattr(worker, "vllm_config"):
        worker.vllm_config = SimpleNamespace(model_config=worker.model_config)
    else:
        worker.vllm_config.model_config = worker.model_config
    if not hasattr(worker, "sleep_wakeup_manager"):
        worker.sleep_wakeup_manager = MagicMock()
    worker._extra_cleanup_pending = False
    worker._sleep_mode_backend = None


class TestNPUWorker(TestBase):
    def setUp(self):
        """Setup test environment"""
        # Create configuration mocks
        self.cache_config_mock = MagicMock(spec=CacheConfig)
        self.cache_config_mock.cache_dtype = "auto"

        self.model_config_mock = MagicMock(spec=ModelConfig)
        self.model_config_mock.dtype = torch.float16
        self.model_config_mock.trust_remote_code = False

        self.hf_config_mock = MagicMock()
        self.hf_config_mock.model_type = "test_model"
        if hasattr(self.hf_config_mock, "index_topk"):
            delattr(self.hf_config_mock, "index_topk")

        self.model_config_mock.hf_config = self.hf_config_mock
        self.model_config_mock.hf_text_config = self.hf_config_mock

        self.parallel_config_mock = MagicMock(spec=ParallelConfig)
        self.parallel_config_mock.enable_fault_tolerance = False

        self.vllm_config_mock = MagicMock(spec=VllmConfig)
        self.vllm_config_mock.cache_config = self.cache_config_mock
        self.vllm_config_mock.model_config = self.model_config_mock
        self.vllm_config_mock.parallel_config = self.parallel_config_mock
        self.vllm_config_mock.additional_config = None
        self.vllm_config_mock.load_config = None
        self.vllm_config_mock.scheduler_config = None
        self.vllm_config_mock.device_config = None
        self.vllm_config_mock.compilation_config = MagicMock()
        self.vllm_config_mock.compilation_config.ir_enable_torch_wrap = False
        self.vllm_config_mock.kernel_config = MagicMock()
        self.vllm_config_mock.kernel_config.ir_op_priority = MagicMock()
        self.vllm_config_mock.kernel_config.ir_op_priority.set_default = MagicMock()
        self.vllm_config_mock.profiler_config = MagicMock()
        self.vllm_config_mock.profiler_config.profiler = None
        self.vllm_config_mock.quant_config = MagicMock()
        self.vllm_config_mock.speculative_config = None
        self.vllm_config_mock.observability_config = None
        self.vllm_config_mock.weight_transfer_config = None

        self.local_rank = 0
        self.rank = 0
        self.distributed_init_method = "tcp://localhost:12345"
        self.is_driver_worker = False

    def test_engram_group_initialization_preserves_target_config(self):
        from vllm.config import get_current_vllm_config, set_current_vllm_config

        from vllm_ascend.worker.worker import NPUWorker

        for pcp_size, has_engram, fails in ((1, True, False), (2, False, False), (2, True, False), (2, True, True)):
            with self.subTest(pcp_size=pcp_size, has_engram=has_engram, fails=fails):
                engram_config = SimpleNamespace(dp_shared_memory=False) if has_engram else None
                config = SimpleNamespace(engram_config=engram_config)
                worker = NPUWorker.__new__(NPUWorker)
                worker.vllm_config = config
                worker.parallel_config = SimpleNamespace(
                    world_size=8,
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1,
                    prefill_context_parallel_size=pcp_size,
                    decode_context_parallel_size=1,
                )
                worker.rank = worker.local_rank = 0
                worker.distributed_init_method = "tcp://localhost:12345"

                def initialize_groups(
                    *args, pcp_size=pcp_size, engram_config=engram_config, config=config, fails=fails
                ):
                    active = get_current_vllm_config()
                    expected = None if pcp_size > 1 else engram_config
                    self.assertIs(active.engram_config, expected)
                    self.assertIs(config.engram_config, engram_config)
                    if fails:
                        raise RuntimeError("group initialization failed")

                with (
                    set_current_vllm_config(config),
                    patch("vllm_ascend.worker.worker.init_batch_invariance"),
                    patch("vllm_ascend.worker.worker.init_distributed_environment"),
                    patch("vllm_ascend.worker.worker.ensure_model_parallel_initialized", side_effect=initialize_groups),
                    patch("vllm_ascend.worker.worker.init_ascend_model_parallel") as ascend_init,
                    patch("vllm_ascend.worker.worker.ensure_ec_transfer_initialized"),
                ):
                    if fails:
                        with self.assertRaisesRegex(RuntimeError, "group initialization failed"):
                            worker._init_worker_distributed_environment()
                        ascend_init.assert_not_called()
                    else:
                        worker._init_worker_distributed_environment()
                        ascend_init.assert_called_once_with(worker.parallel_config, engram_config)
                    self.assertIs(get_current_vllm_config(), config)

    def test_hisparse_shared_slab_alignment_budget(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import DEVICE_BUFFER_ALIGNMENT
        from vllm_ascend.worker.worker import NPUWorker

        worker = NPUWorker.__new__(NPUWorker)
        worker.vllm_config = SimpleNamespace(
            attention_config=SimpleNamespace(hisparse_config=object()), kv_transfer_config=None
        )
        budget = 3 * DEVICE_BUFFER_ALIGNMENT
        scale = worker._scale_kv_cache_memory_for_multi_group
        self.assertEqual(scale(budget), budget)
        transfer = MagicMock()
        worker.vllm_config.kv_transfer_config = transfer
        transfer.has_connector.return_value = False
        self.assertEqual(scale(budget), budget)
        transfer.has_connector.return_value = True
        self.assertEqual(scale(budget), budget - DEVICE_BUFFER_ALIGNMENT + 1)
        self.assertEqual(scale(256), 0)
        transfer.has_connector.assert_called_with("AscendStoreConnector")

    def test_deepseek_v4_shared_tuple_layout_does_not_scale_budget(self):
        from vllm_ascend.worker.worker import NPUWorker

        spec = MLAAttentionSpec(
            block_size=512,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float16,
            tokens_per_state=4,
            model_version="deepseek_v4",
        )
        uniform_spec = UniformTypeKVCacheSpecs.from_specs({"attn": spec})
        self.assertIsNotNone(uniform_spec)
        assert uniform_spec is not None
        groups = [
            KVCacheGroupSpec(
                layer_names=["attn"],
                kv_cache_spec=uniform_spec,
            )
        ]
        worker = NPUWorker.__new__(NPUWorker)
        worker.vllm_config = SimpleNamespace(attention_config=AttentionConfig())
        worker.get_kv_cache_spec = MagicMock(return_value={"attn": spec})
        worker.get_kv_cache_layer_configs = lambda: make_layer_cache_configs(worker.get_kv_cache_spec())

        with patch("vllm_ascend.worker.worker.get_kv_cache_groups", return_value=groups):
            self.assertEqual(worker._scale_kv_cache_memory_for_multi_group(12345), 12345)

    def test_hybrid_budget_scaling_follows_runner_backing_layout(self):
        from vllm_ascend.worker.worker import NPUWorker

        attn_spec = FullAttentionSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=4,
            head_size_v=4,
            dtype=torch.float16,
        )
        mamba_spec = MambaSpec(
            block_size=2,
            shapes=((2, 4),),
            dtypes=(torch.float32,),
        )
        groups = [
            KVCacheGroupSpec(layer_names=["attn"], kv_cache_spec=attn_spec),
            KVCacheGroupSpec(layer_names=["linear_attn"], kv_cache_spec=mamba_spec),
        ]
        layout = SimpleNamespace(is_layer_compact=True, is_block_compact=True)
        cache_config = SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout)
        worker = NPUWorker.__new__(NPUWorker)
        worker.vllm_config = SimpleNamespace(
            attention_config=AttentionConfig(),
            cache_config=cache_config,
            # Connector identity must not change standardized shared-backing
            # allocation or its corresponding budget calculation.
            kv_transfer_config=SimpleNamespace(kv_connector="FutureConnector"),
        )
        worker.model_config = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3"))
        worker.get_kv_cache_spec = MagicMock(return_value={"attn": attn_spec, "linear_attn": mamba_spec})
        worker.get_kv_cache_layer_configs = lambda: make_layer_cache_configs(worker.get_kv_cache_spec())

        for supports_standardized_backing, expected_budget in (
            (True, 12345),
            (False, 6172),
        ):
            with self.subTest(
                supports_standardized_backing=supports_standardized_backing,
            ):
                worker.model_runner = SimpleNamespace(
                    use_sparse=False,
                    use_compress=False,
                    supports_standardized_shared_kv_backing=supports_standardized_backing,
                )
                with patch("vllm_ascend.worker.worker.get_kv_cache_groups", return_value=groups):
                    self.assertEqual(worker._scale_kv_cache_memory_for_multi_group(12345), expected_budget)

    def test_pure_attention_multi_group_budget_scales_for_private_layout(self):
        from vllm_ascend.worker.worker import NPUWorker

        spec = FullAttentionSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=4,
            head_size_v=4,
            dtype=torch.float16,
        )
        groups = [
            KVCacheGroupSpec(
                layer_names=["encoder_attn"],
                kv_cache_spec=spec,
            ),
            KVCacheGroupSpec(
                layer_names=["decoder_attn"],
                kv_cache_spec=spec,
            ),
        ]
        worker = NPUWorker.__new__(NPUWorker)
        worker.vllm_config = SimpleNamespace(
            attention_config=AttentionConfig(),
            cache_config=SimpleNamespace(
                get_resolved_kv_cache_layout=lambda: SimpleNamespace(
                    is_layer_compact=True,
                    is_block_compact=True,
                )
            ),
            kv_transfer_config=None,
        )
        worker.model_config = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3"))
        worker.get_kv_cache_spec = MagicMock(
            return_value={
                "encoder_attn": spec,
                "decoder_attn": spec,
            }
        )
        worker.get_kv_cache_layer_configs = lambda: make_layer_cache_configs(worker.get_kv_cache_spec())
        worker.model_runner = SimpleNamespace(
            supports_standardized_shared_kv_backing=True,
            use_sparse=False,
            use_compress=False,
        )

        with patch(
            "vllm_ascend.worker.worker.get_kv_cache_groups",
            return_value=groups,
        ):
            self.assertEqual(
                worker._scale_kv_cache_memory_for_multi_group(12345),
                6172,
            )

    @patch("vllm_ascend.utils.adapt_patch")
    @patch("vllm_ascend.ops")
    @patch("vllm_ascend.worker.worker._register_atb_extensions")
    @patch("vllm_ascend.worker.worker.register_ascend_customop")
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.init_ascend_config")
    @patch("vllm_ascend.worker.worker.check_ascend_device_type")
    @patch("vllm_ascend.worker.worker.TorchNPUProfilerWrapper")
    def test_init_npu_worker_cache_dtype(
        self,
        mock_profiler_wrapper,
        mock_check_ascend_device_type,
        mock_init_ascend_config,
        mock_get_ascend_config,
        mock_register_ascend_customop,
        mock_register_atb_extensions,
        mock_ops,
        mock_adapt_patch,
    ):
        """Worker initialization sets cache dtype and decode capacity before runner construction."""
        self.vllm_config_mock.is_mm_encoder_only = False
        self.vllm_config_mock.scheduler_config = SimpleNamespace(max_num_seqs=128)
        self.vllm_config_mock.compilation_config.cudagraph_capture_sizes = []
        cases = (
            # (cache_dtype_str, str_to_torch_map, expected_dtype, enable_sleep_mode)
            (None, {"fp16": torch.float16}, torch.float16, False),
            ("float32", {"float32": torch.float32}, torch.float32, True),
        )
        for cache_dtype, dtype_map, expected_dtype, enable_sleep_mode in cases:
            with self.subTest(cache_dtype=cache_dtype):
                # Reset decorator-level mocks per case: subTest iterations
                # share them, while the asserts below count calls per case.
                for mocked in (
                    mock_profiler_wrapper,
                    mock_check_ascend_device_type,
                    mock_init_ascend_config,
                    mock_get_ascend_config,
                    mock_register_ascend_customop,
                    mock_register_atb_extensions,
                    mock_ops,
                    mock_adapt_patch,
                ):
                    mocked.reset_mock()
                # configure_ascend_file_logging() creates directories under
                # str(ascend_log_path); a fresh mock keeps that path unique
                # across cases instead of colliding with the previous one.
                mock_init_ascend_config.return_value = MagicMock()
                self.model_config_mock.enable_sleep_mode = enable_sleep_mode
                mock_ops.register_dummy_fusion_op.return_value = None
                mock_ascend_config = MagicMock()
                mock_ascend_config.enable_cpu_binding = True
                mock_get_ascend_config.return_value = mock_ascend_config
                if cache_dtype is not None:
                    self.cache_config_mock.cache_dtype = cache_dtype

                from vllm_ascend.worker.worker import NPUWorker

                with (
                    patch("vllm.utils.torch_utils.STR_DTYPE_TO_TORCH_DTYPE", dtype_map or {}),
                    patch("vllm_ascend.utils._potential_max_tokens", None),
                ):
                    worker = NPUWorker(
                        vllm_config=self.vllm_config_mock,
                        local_rank=self.local_rank,
                        rank=self.rank,
                        distributed_init_method=self.distributed_init_method,
                        is_driver_worker=self.is_driver_worker,
                    )
                    self.assertEqual(get_potential_max_tokens(), 128)

                self.assertEqual(worker.cache_dtype, expected_dtype)
                mock_adapt_patch.assert_called()
                mock_ops.register_dummy_fusion_op.assert_called_once()
                mock_register_atb_extensions.assert_called_once()
                mock_register_ascend_customop.assert_called_once()
                mock_init_ascend_config.assert_called_once_with(self.vllm_config_mock)
                mock_check_ascend_device_type.assert_called_once()
                # Profiler is lazily initialized - not created during __init__ (RFC #6954)
                mock_profiler_wrapper.assert_not_called()

    @patch("vllm_ascend.worker.worker.NPUWorker.synchronize_device")
    @patch("vllm_ascend.worker.worker.torch.npu.mem_get_info", side_effect=[(100, 200), (150, 200)])
    @patch("vllm_ascend.device_allocator.sleep_mode_backend.CaMemAllocator")
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_sleep_uses_rl_extra_cleanup(
        self, mock_get_config, mock_allocator_class, mock_mem_get_info, mock_synchronize_device
    ):
        from vllm_ascend.worker.worker import NPUWorker

        mock_get_config.return_value = SimpleNamespace(
            rl_config=SimpleNamespace(enabled=True, sleep_mode_extra_cleanup=True)
        )
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
        worker.model_runner = MagicMock()
        worker.model_runner.model.named_buffers.return_value = []
        worker.sleep_wakeup_manager = MagicMock()
        _attach_sleep_backend(worker)

        worker.sleep()

        worker.sleep_wakeup_manager.sleep.assert_called_once_with()
        self.assertTrue(worker._extra_cleanup_pending)
        mock_allocator_class.get_instance.return_value.sleep.assert_called_once_with(
            ("weights", "runtime", "cudagraph"), set()
        )
        self.assertEqual(mock_mem_get_info.call_count, 2)
        # sleep() brackets the transition: one barrier before the baseline memory
        # snapshot, one after the optional RL extra cleanup and before the unmap.
        self.assertEqual(mock_synchronize_device.call_count, 2)

    @patch("vllm_ascend.worker.worker.global_te")
    @patch("vllm_ascend.worker.worker.get_kv_transfer_group")
    @patch("vllm_ascend.worker.worker.has_kv_transfer_group", return_value=True)
    def test_disconnect_drains_store_before_peers(self, _has_group, get_group, mock_global_te):
        from vllm_ascend.worker.worker import NPUWorker

        order: list[str] = []
        store = MagicMock()
        store.drain_queued_saves.side_effect = lambda: order.append("drain")
        p2p = MagicMock(spec=["wait_for_save"])
        connector = MagicMock()
        connector._connectors = [p2p, store]
        get_group.return_value = connector
        mock_global_te.disconnect_all_peers.side_effect = lambda: order.append("disconnect")

        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
        worker.disconnect_kv_transfer_peers()

        self.assertEqual(order, ["drain", "disconnect"])

    @patch("vllm_ascend.worker.worker.global_te")
    @patch("vllm_ascend.worker.worker.get_kv_transfer_group")
    @patch("vllm_ascend.worker.worker.has_kv_transfer_group", return_value=True)
    def test_disconnect_skips_peers_when_drain_fails(self, _has_group, get_group, mock_global_te):
        from vllm_ascend.worker.worker import NPUWorker

        store = MagicMock()
        store.drain_queued_saves.side_effect = RuntimeError("send queue stuck")
        connector = MagicMock()
        connector._connectors = [store]
        get_group.return_value = connector

        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
        with self.assertRaisesRegex(RuntimeError, "send queue stuck"):
            worker.disconnect_kv_transfer_peers()
        mock_global_te.disconnect_all_peers.assert_not_called()

    @patch("vllm_ascend.worker.worker.NPUWorker.synchronize_device")
    @patch("vllm_ascend.device_allocator.sleep_mode_backend.CaMemAllocator")
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_wake_up_mode_enabled(self, mock_get_config, mock_allocator_class, mock_synchronize_device):
        mock_config = MagicMock()
        mock_config.weight_nz_mode = 0
        mock_config.rl_config.enabled = True
        mock_config.rl_config.sleep_mode_extra_cleanup = True
        mock_get_config.return_value = mock_config
        """Test wake_up method when sleep mode is enabled"""
        from vllm_ascend.worker.worker import NPUWorker

        # Setup mock
        mock_allocator = MagicMock()
        mock_allocator_class.get_instance.return_value = mock_allocator

        mock_hidden_size = MagicMock()
        mock_hf_config = MagicMock()
        mock_hf_config.hidden_size = mock_hidden_size
        mock_model_config = MagicMock()
        mock_model_config.hf_config = mock_hf_config
        mock_vllm_config = MagicMock()
        mock_vllm_config.model_config = mock_model_config

        mock_model_runner = MagicMock()
        mock_model_runner.model = MagicMock()

        # Create worker mock
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.model_runner = mock_model_runner
            worker.vllm_config = mock_vllm_config
            worker.sleep_wakeup_manager = MagicMock()
            _attach_sleep_backend(worker)
            # As left by a sleep that ran the RL extra cleanup.
            worker._extra_cleanup_pending = True
            # Test wake_up method
            worker.wake_up(tags=["test_tag"])

            mock_allocator.wake_up.assert_called_once_with(["test_tag"])
            worker.sleep_wakeup_manager.wakeup.assert_called_once_with(["test_tag"])
            mock_model_runner.post_kv_cache_wake_up.assert_not_called()

            mock_synchronize_device.assert_called_once_with()

            worker.wake_up(tags=["kv_cache"])
            mock_model_runner.post_kv_cache_wake_up.assert_not_called()
            self.assertEqual(mock_synchronize_device.call_count, 2)

    @patch("vllm_ascend.worker.worker.NPUWorker.synchronize_device")
    @patch("vllm_ascend.device_allocator.sleep_mode_backend.CaMemAllocator")
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_wake_up_without_post_kv_cache_hook(self, mock_get_config, mock_allocator_class, mock_synchronize_device):
        from vllm_ascend.worker.worker import NPUWorker

        mock_get_config.return_value = SimpleNamespace(
            weight_nz_mode=0,
            rl_config=SimpleNamespace(
                enabled=False,
                sleep_mode_extra_cleanup=False,
            ),
        )
        mock_allocator = MagicMock()
        mock_allocator_class.get_instance.return_value = mock_allocator

        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
        worker.model_runner = SimpleNamespace(model=MagicMock())
        _attach_sleep_backend(worker)

        worker.wake_up(tags=["kv_cache"])

        mock_allocator.wake_up.assert_called_once_with(["kv_cache"])
        mock_synchronize_device.assert_called_once_with()

    @staticmethod
    def _make_unquantized_moe_model():
        model = torch.nn.Module()
        model.mlp = torch.nn.Module()
        model.mlp.experts = torch.nn.Module()
        model.mlp.experts.routed_experts = torch.nn.Module()
        routed_experts = model.mlp.experts.routed_experts
        routed_experts.w13_weight = torch.nn.Parameter(torch.empty(2, 4, 6))
        routed_experts.w2_weight = torch.nn.Parameter(torch.empty(2, 3, 4))
        routed_experts.w13_weight.weight_loader = MagicMock()
        routed_experts.w2_weight.weight_loader = MagicMock()
        return model

    @patch("vllm_ascend.worker.worker.NPUWorker.synchronize_device")
    @patch("vllm_ascend.device_allocator.sleep_mode_backend.CaMemAllocator")
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_wake_up_does_not_transpose_moe_weights(
        self, mock_get_config, mock_allocator_class, mock_synchronize_device
    ):
        """Level-2 reload uses reload_weights; wake_up must not transpose MoE layout."""
        from vllm_ascend.worker.worker import NPUWorker

        target_model = self._make_unquantized_moe_model()
        draft_model = self._make_unquantized_moe_model()
        weight_loaders = [
            (
                model.mlp.experts.routed_experts.w13_weight.weight_loader,
                model.mlp.experts.routed_experts.w2_weight.weight_loader,
            )
            for model in (target_model, draft_model)
        ]
        mock_get_config.return_value = SimpleNamespace(
            weight_nz_mode=0,
            rl_config=SimpleNamespace(enabled=False, sleep_mode_extra_cleanup=True),
        )

        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
        worker.model_runner = SimpleNamespace(
            model=target_model,
            drafter=SimpleNamespace(model=draft_model),
            post_kv_cache_wake_up=MagicMock(),
        )
        worker.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(hidden_size=4)),
            quant_config=None,
            speculative_config=SimpleNamespace(method="mtp"),
        )
        _attach_sleep_backend(worker)

        worker.wake_up(tags=["weights"])

        for model, (w13_loader, w2_loader) in zip((target_model, draft_model), weight_loaders):
            routed_experts = model.mlp.experts.routed_experts
            # Keep execution layout; do not transpose back to loadable layout.
            self.assertEqual(routed_experts.w13_weight.shape, (2, 4, 6))
            self.assertEqual(routed_experts.w2_weight.shape, (2, 3, 4))
            self.assertIs(routed_experts.w13_weight.weight_loader, w13_loader)
            self.assertIs(routed_experts.w2_weight.weight_loader, w2_loader)
        mock_allocator_class.get_instance.return_value.wake_up.assert_called_once_with(["weights"])
        mock_synchronize_device.assert_called_once_with()

    @patch("vllm_ascend.worker.worker.current_platform")
    @patch("vllm_ascend.worker.worker.MemorySnapshot")
    @patch("vllm_ascend.worker.worker.NPUWorker._init_worker_distributed_environment")
    @patch("vllm_ascend.worker.worker.init_device_properties_triton")
    @patch("vllm_ascend.worker.worker.get_current_hardware_profile")
    @patch("vllm_ascend.worker.worker.torch.npu.set_device")
    @patch("vllm_ascend.worker.worker.torch.npu.empty_cache")
    @patch("vllm_ascend.worker.worker.torch.npu.mem_get_info")
    @patch("vllm_ascend.worker.worker.torch.npu.device_count", return_value=1)
    @patch("vllm_ascend.worker.worker.torch.npu.is_available", return_value=True)
    def test_init_device(
        self,
        mock_is_available,
        mock_device_count,
        mock_mem_get_info,
        mock_empty_cache,
        mock_set_device,
        mock_get_device_type,
        mock_init_triton,
        mock_init_dist_env,
        mock_snapshot_cls,
        mock_current_platform,
    ):
        """Test _init_device method"""
        from vllm_ascend.worker.worker import NPUWorker

        # Setup mock
        mock_mem_get_info.return_value = (1000, 2000)
        profile = get_hardware_profile(AscendDeviceType.A2)
        mock_get_device_type.return_value = MagicMock(wraps=profile)
        mock_get_device_type.return_value.supports.side_effect = lambda capability: (
            capability == HardwareCapability.LOCAL_KV_COMM_RESOURCE or profile.supports(capability)
        )

        # Mock MemorySnapshot
        mock_snapshot = MagicMock()
        mock_snapshot.free_memory = 1000
        mock_snapshot.total_memory = 2000
        mock_snapshot_cls.return_value = mock_snapshot

        # Make the bound visible NPU differ from local_rank to verify that
        # local communication setup follows the actual device binding.
        mock_current_platform.logical_device_id_to_visible_device_id.return_value = 1
        mock_current_platform.device_type = "npu"

        # Create worker mock
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.local_rank = 0
            worker.model_config = MagicMock()
            worker.model_config.seed = 42
            worker.parallel_config = MagicMock()
            worker.parallel_config.local_world_size = 0
            worker.parallel_config.data_parallel_size = 1
            worker.parallel_config.assigned_physical_gpu_ids = None
            worker.parallel_config.distributed_executor_backend = "ray"
            worker.parallel_config.enable_fault_tolerance = False
            worker.vllm_config = MagicMock()
            worker.vllm_config.kv_transfer_config = None
            worker.cache_config = MagicMock()
            worker.cache_config.gpu_memory_utilization = 0.5

            # Test _init_device
            with (
                patch("vllm_ascend.worker.worker.setup_ascend_local_comm_res") as setup_endpoint,
                patch("vllm_ascend.worker.worker.set_random_seed") as seed,
            ):
                result = worker._init_device()

            # Both calls must use the mapped visible ordinal, not local_rank.
            mock_set_device.assert_called_once_with(torch.device("npu:1"))
            setup_endpoint.assert_called_once_with(1, worker.vllm_config.kv_transfer_config)
            seed.assert_called_once_with(42)
            self.assertEqual(worker.local_rank, 0)

            mock_init_dist_env.assert_called_once()
            self.assertEqual(str(result), "npu:1")
            self.assertEqual(worker.init_snapshot, mock_snapshot)
            self.assertEqual(worker.requested_memory, 2000 * 0.5)

    def test_init_device_selects_mm_encoder_runner_under_cuda_wrapper(self):
        from vllm_ascend.worker.worker import NPUWorker

        device = torch.device("npu:0")
        wrapper = MagicMock()
        wrapper_context = wrapper.return_value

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
            patch("vllm_ascend.worker.v2.utils.torch_cuda_wrapper", wrapper),
            patch("vllm.v1.worker.mm_encoder_model_runner.MMEncoderModelRunner") as mm_encoder_runner,
        ):
            worker = NPUWorker()
            worker.vllm_config = SimpleNamespace(is_mm_encoder_only=True)
            worker.rank = 1

            worker.init_device()

        wrapper.assert_called_once_with()
        wrapper_context.__enter__.assert_called_once_with()
        mm_encoder_runner.assert_called_once_with(worker.vllm_config, device)
        self.assertIs(worker.model_runner, mm_encoder_runner.return_value)

    def test_memory_utilization_resolves_default_and_preserves_explicit_budget(self):
        from vllm_ascend.worker.worker import NPUWorker

        worker = NPUWorker.__new__(NPUWorker)
        worker.cache_config = CacheConfig(gpu_memory_utilization=0.5)
        self.assertEqual(worker._get_gpu_memory_utilization(), 0.5)
        worker.cache_config = CacheConfig()
        expected = worker.cache_config.gpu_memory_utilization
        if expected is None:
            worker.cache_config.enable_extensible_kv_cache = False
            expected = worker.cache_config.DEFAULT_GPU_MEMORY_UTILIZATION
        self.assertEqual(worker._get_gpu_memory_utilization(), expected)
        self.assertEqual(2000 * worker._get_gpu_memory_utilization(), 2000 * expected)

    def test_profile_start_stop(self):
        """Test profile method start and stop"""
        from vllm_ascend.worker.worker import NPUWorker

        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
        )
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.profiler_config = profiler_config
            worker.rank = 0
            mock_profiler = MagicMock()
            worker.profiler = mock_profiler

            with patch("vllm.distributed.utils.get_worker_rank_suffix", return_value="dp0_pp0_tp0_dcp0_ep0_rank0"):
                worker.profile(is_start=True)
            mock_profiler.start.assert_called_once()

            worker.profile(is_start=False)
            mock_profiler.stop.assert_called_once()

    def test_profile_no_profiler_raises_error(self):
        """Test profile method raises exception when profiler is not available"""
        from vllm_ascend.worker.worker import NPUWorker

        # Create worker mock - profiler_config indicates profiling disabled
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.profiler = None
            worker.profiler_config = ProfilerConfig(profiler=None, torch_profiler_dir="")

            # Test should raise exception
            with self.assertRaises(RuntimeError) as cm:
                worker.profile()

            self.assertIn("Profiling is not enabled", str(cm.exception))

    def test_profile_with_prefix_uses_trace_name(self):
        """[RFC #6954] profile() accepts profile_prefix and passes trace_name to TorchNPUProfilerWrapper"""
        from vllm_ascend.worker.worker import NPUWorker

        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
        )
        vllm_config_mock = MagicMock()
        vllm_config_mock.profiler_config = profiler_config

        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.profiler_config = profiler_config
            worker.profiler = None
            worker.rank = 0

        with (
            patch("vllm.distributed.utils.get_worker_rank_suffix", return_value="dp0_pp0_tp0_dcp0_ep0_rank0"),
            patch("vllm_ascend.worker.worker.TorchNPUProfilerWrapper") as mock_profiler_wrapper,
        ):
            worker.profile(is_start=True, profile_prefix="warmup")

            mock_profiler_wrapper.assert_called_once_with(
                profiler_config,
                "warmup_dp0_pp0_tp0_dcp0_ep0_rank0",
            )
            mock_profiler_wrapper.return_value.start.assert_called_once()

    def test_profile_lazy_init(self):
        """[RFC #6954] Profiler is lazily created on first profile(is_start=True) call"""
        from vllm_ascend.worker.worker import NPUWorker

        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
        )
        vllm_config_mock = MagicMock()
        vllm_config_mock.profiler_config = profiler_config

        with patch("vllm_ascend.worker.worker.TorchNPUProfilerWrapper") as mock_profiler_wrapper:
            with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
                worker = NPUWorker()
                worker.profiler_config = profiler_config
                worker.profiler = None
                worker.rank = 0

            self.assertIsNone(worker.profiler)
            mock_profiler_wrapper.assert_not_called()

            with patch("vllm.distributed.utils.get_worker_rank_suffix", return_value="dp0_pp0_tp0_dcp0_ep0_rank0"):
                worker.profile(is_start=True)

            mock_profiler_wrapper.assert_called_once_with(
                profiler_config,
                "dp0_pp0_tp0_dcp0_ep0_rank0",
            )
            self.assertIs(worker.profiler, mock_profiler_wrapper.return_value)
            mock_profiler_wrapper.return_value.start.assert_called_once()

    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler", create=True)
    def test_profile_restart_refreshes_trace_name(self, native):
        from vllm_ascend.worker.worker import NPUWorker

        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
        )
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.profiler_config = profiler_config
            worker.profiler = None
            worker.rank = 0

        with (
            patch("vllm.distributed.utils.get_worker_rank_suffix", return_value="rank0"),
            patch("vllm_ascend.profiler.torch_npu_profiler.get_ascend_config", side_effect=RuntimeError),
        ):
            worker.profile(profile_prefix="first")
            first_wrapper = worker.profiler
            for prefix in ("second", None):
                worker.profile(is_start=False)
                worker.profile(profile_prefix=prefix)
            worker.profile(is_start=False)

        self.assertIs(worker.profiler, first_wrapper)
        names = [call.kwargs["worker_name"] for call in native.tensorboard_trace_handler.call_args_list]
        self.assertEqual(names, ["first_rank0", "second_rank0", "rank0"])

    @patch("vllm_ascend.worker.worker.logger")
    def test_profile_stop_without_start_logs_warning(self, mock_logger):
        """Test stopping profiling before start logs a warning and returns."""
        from vllm_ascend.worker.worker import NPUWorker

        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
        )

        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.profiler_config = profiler_config
            worker.profiler = None

            worker.profile(is_start=False)

        mock_logger.warning.assert_called_once_with("Profiler was not started, nothing to stop.")

    @patch("vllm_ascend.worker.worker.plan_sparse_kv_offload_memory")
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_sparse_kv_offload_memory_constraints_disabled(
        self,
        mock_get_ascend_config,
        mock_plan_memory,
    ):
        from vllm_ascend.worker.worker import NPUWorker

        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False
        worker = NPUWorker.__new__(NPUWorker)

        self.assertEqual(
            worker._apply_kv_offload_decode_memory_constraints(1234.9),
            1234,
        )
        mock_plan_memory.assert_not_called()

    @patch("vllm_ascend.worker.worker.plan_sparse_kv_offload_memory")
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_sparse_kv_offload_memory_constraints_use_planner_budget(
        self,
        mock_get_ascend_config,
        mock_plan_memory,
    ):
        from vllm_ascend.worker.worker import GiB_bytes, NPUWorker

        sparse_config = SimpleNamespace(
            enabled=True,
            dram_size_per_dp_GB=4,
            keep_device_kv_cache=True,
        )
        mock_get_ascend_config.return_value.sparse_kv_offload_config = sparse_config
        mock_plan_memory.return_value = SimpleNamespace(
            npu_limit_blocks=10,
            dram_limit_blocks=20,
            workload_limit_blocks=30,
            final_num_blocks=10,
            final_planner_bytes=4096,
            planned_host_bytes=2048,
            planned_device_bytes=4096,
            host_alignment_reserve_bytes=1024,
            limiting_factor="npu",
        )
        cached_spec = {"layer": MagicMock()}
        worker = NPUWorker.__new__(NPUWorker)
        worker.kv_cache_spec = cached_spec
        worker.vllm_config = MagicMock()

        result = worker._apply_kv_offload_decode_memory_constraints(8192)

        self.assertEqual(result, 4096)
        mock_plan_memory.assert_called_once_with(
            kv_cache_spec=cached_spec,
            vllm_config=worker.vllm_config,
            available_device_memory_bytes=8192,
            dram_limit_bytes=4 * GiB_bytes,
            keep_device_kv_cache=True,
        )

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_sparse_kv_offload_memory_constraints_fetch_kv_specs(
        self,
        mock_get_ascend_config,
    ):
        from vllm_ascend.worker.worker import NPUWorker

        mock_get_ascend_config.return_value.sparse_kv_offload_config = SimpleNamespace(
            enabled=True,
            dram_size_per_dp_GB=1,
            keep_device_kv_cache=False,
        )
        worker = NPUWorker.__new__(NPUWorker)
        worker.vllm_config = MagicMock()
        worker.get_kv_cache_spec = MagicMock(return_value={"layer": MagicMock()})

        with patch("vllm_ascend.worker.worker.plan_sparse_kv_offload_memory") as mock_plan_memory:
            mock_plan_memory.return_value = SimpleNamespace(
                npu_limit_blocks=1,
                dram_limit_blocks=1,
                workload_limit_blocks=1,
                final_num_blocks=1,
                final_planner_bytes=1024,
                planned_host_bytes=512,
                planned_device_bytes=512,
                host_alignment_reserve_bytes=0,
                limiting_factor="npu",
            )

            self.assertEqual(
                worker._apply_kv_offload_decode_memory_constraints(1024),
                1024,
            )

        worker.get_kv_cache_spec.assert_called_once_with()

    def test_explicit_kv_cache_memory_applies_sparse_offload_constraints(self):
        from vllm.config import get_current_vllm_config

        from vllm_ascend.worker.worker import NPUWorker

        worker = NPUWorker.__new__(NPUWorker)
        worker._kvpp_cache_allocation_plan = None
        worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=8192)
        worker.parallel_config = SimpleNamespace(data_parallel_size=2)
        worker.vllm_config = MagicMock(attention_config=AttentionConfig(), kv_transfer_config=None)
        worker.init_snapshot = SimpleNamespace(free_memory=16384)
        worker._scale_kv_cache_memory_for_multi_group = MagicMock(return_value=6144)
        worker._apply_kv_offload_decode_memory_constraints = MagicMock(return_value=4096)

        # Capture the active vLLM config while profile_run() executes, so we can
        # verify the fast path runs it inside set_current_vllm_config().
        profile_run_configs = []

        def record_active_config(*args, **kwargs):
            profile_run_configs.append(get_current_vllm_config())

        worker.model_runner = MagicMock()
        worker.model_runner.profile_run.side_effect = record_active_config

        with patch("vllm.envs.VLLM_RANDOMIZE_DP_DUMMY_INPUTS", True):
            result = worker.determine_available_memory()

        self.assertEqual(result, 4096)
        worker.model_runner.profile_run.assert_called_once_with(randomize_inputs=True)
        worker._scale_kv_cache_memory_for_multi_group.assert_called_once_with(8192)
        worker._apply_kv_offload_decode_memory_constraints.assert_called_once_with(6144)
        self.assertEqual(profile_run_configs, [worker.vllm_config])

    def test_explicit_kv_cache_memory_converts_kvpp_budget_after_offload(self):
        from vllm_ascend.worker.worker import NPUWorker

        worker = NPUWorker.__new__(NPUWorker)
        worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=8192)
        worker.vllm_config = MagicMock(attention_config=AttentionConfig(), kv_transfer_config=None)
        worker.init_snapshot = SimpleNamespace(free_memory=16384)
        worker.model_runner = MagicMock()
        worker._scale_kv_cache_memory_for_multi_group = MagicMock(return_value=6144)
        worker._apply_kv_offload_decode_memory_constraints = MagicMock(return_value=4096)
        # The KVPP plan consumes physical bytes and returns a block count;
        # the worker advertises the corresponding logical cache bytes.
        plan = SimpleNamespace(
            get_num_blocks=MagicMock(return_value=8),
            logical_cache_spec={
                "layer0": SimpleNamespace(page_size_bytes=64),
                "layer1": SimpleNamespace(page_size_bytes=32),
            },
        )
        worker._kvpp_cache_allocation_plan = plan

        self.assertEqual(worker.determine_available_memory(), 8 * (64 + 32))
        self.assertEqual(worker.available_kv_cache_memory_bytes, 4096)
        worker._scale_kv_cache_memory_for_multi_group.assert_called_once_with(8192)
        worker._apply_kv_offload_decode_memory_constraints.assert_called_once_with(6144)
        plan.get_num_blocks.assert_called_once_with(4096)

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.memory_profiling")
    @patch("vllm_ascend.worker.worker.torch.npu.reset_peak_memory_stats")
    @patch("vllm_ascend.worker.worker.torch.npu.empty_cache")
    @patch("vllm_ascend.worker.worker.torch.npu.memory_stats")
    @patch("vllm_ascend.worker.worker.torch.npu.mem_get_info")
    def test_determine_available_memory_profile_path(
        self,
        mock_torch_mem_get_info,
        mock_torch_memory_stats,
        mock_torch_empty_cache,
        mock_torch_reset_peak_memory_stats,
        mock_memory_profiling,
        mock_get_ascend_config,
    ):
        """determine_available_memory profile path: non_kv_cache_memory subtracts
        from requested memory, and a negative profile result is returned as-is."""
        from vllm_ascend.worker.worker import NPUWorker

        cases = (
            # (name, non_torch_increase, tracked_peak, raw_peak, gpu_memory_utilization,
            #  init_free_memory, after_profile_free_memory, expected_result)
            # non_kv = 1000 + (2000-0) + 500 = 3500; 8000 - 3500 = 4500
            ("normal", 1000, 2000, 2000, 0.8, 8000, 6500, int(10000 * 0.8 - 3500)),
            # non_kv = 4000 + (1500-0) + 500 = 6000; 9000 - 6000 = 3000
            ("non_torch_allocations", 4000, 1500, 1500, 0.9, 8500, 4000, int(10000 * 0.9 - 6000)),
            # non_kv = 1000 + (9000-0) + 500 = 10500; upstream no longer clamps to 0
            ("negative_result", 1000, 9000, 9000, 0.8, 8500, 2000, int(8000 - 10500)),
            # AOT compilation resets the raw peak on main, but the tracker retains the earlier peak.
            ("pre_compile_peak", 1000, 3200, 2000, 0.8, 8000, 6500, 4500 if vllm_version_is("0.35.0") else 3300),
        )
        for name, non_torch, tracked_peak, raw_peak, gpu_util, init_free, after_free, expected in cases:
            with self.subTest(case=name):
                mock_profile_result = MagicMock()
                mock_profile_result.non_torch_increase = non_torch
                mock_profile_result.torch_peak_increase = tracked_peak
                mock_profile_result.weights_memory = 500
                mock_profile_result.before_profile = MagicMock()
                mock_profile_result.before_profile.torch_peak = 0
                mock_profile_result.after_profile = MagicMock()
                mock_profile_result.after_profile.free_memory = after_free

                mock_context = MagicMock()
                mock_context.__enter__ = MagicMock(return_value=mock_profile_result)
                mock_context.__exit__ = MagicMock(return_value=False)
                mock_memory_profiling.return_value = mock_context
                mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False
                mock_torch_memory_stats.return_value = {"allocated_bytes.all.peak": raw_peak}

                with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
                    worker = NPUWorker()
                    worker._kvpp_cache_allocation_plan = None
                    worker.vllm_config = MagicMock(attention_config=AttentionConfig(), kv_transfer_config=None)
                    worker.init_snapshot = MagicMock(free_memory=init_free, total_memory=10000)
                    worker.requested_memory = 10000 * gpu_util
                    worker.model_runner = MagicMock()
                    worker.model_runner.get_kv_cache_layer_configs.return_value = {}
                    worker.model_runner.model_memory_usage = 500
                    worker.cache_config = MagicMock()
                    worker.cache_config.gpu_memory_utilization = gpu_util
                    worker.cache_config.kv_cache_memory_bytes = None
                    worker.device = "npu:0"
                    worker._apply_kv_offload_decode_memory_constraints = MagicMock(
                        wraps=worker._apply_kv_offload_decode_memory_constraints
                    )

                    result = worker.determine_available_memory()

                worker.model_runner.profile_run.assert_called_once()
                self.assertEqual(worker.peak_activation_memory, raw_peak if vllm_version_is("0.35.0") else tracked_peak)
                self.assertEqual(result, expected)
                worker._apply_kv_offload_decode_memory_constraints.assert_called_once_with(expected)

    def test_execute_model_first_rank(self):
        """Test execute_model method - first rank case"""
        from vllm.v1.outputs import ModelRunnerOutput

        from vllm_ascend.worker.worker import NPUWorker

        # Create worker mock
        with (
            patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
            patch("vllm_ascend.worker.worker.get_pp_group") as mock_get_pp_group,
            patch("vllm_ascend.worker.worker.get_ascend_config") as mock_get_ascend_config,
        ):
            mock_ascend_config = MagicMock()
            mock_ascend_config.msmonitor_use_daemon = False
            mock_get_ascend_config.return_value = mock_ascend_config

            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.vllm_config = MagicMock()
            worker.vllm_config.parallel_config = MagicMock()
            worker.vllm_config.parallel_config.distributed_executor_backend = "ray"
            worker.profiler = None
            worker._pp_send_work = []

            # Set as first rank
            mock_pp_group = MagicMock()
            mock_pp_group.is_first_rank = True
            mock_pp_group.is_last_rank = True
            mock_get_pp_group.return_value = mock_pp_group

            # Mock scheduler_output and return result
            mock_scheduler_output = MagicMock()
            mock_scheduler_output.total_num_scheduled_tokens = 1
            mock_model_output = MagicMock(spec=ModelRunnerOutput)
            worker.model_runner.execute_model.return_value = mock_model_output

            # Test execute_model
            result = worker.execute_model(mock_scheduler_output)

            # Verify call
            worker.model_runner.execute_model.assert_called_once_with(mock_scheduler_output, None)
            self.assertEqual(result, mock_model_output)

    def test_execute_model_calls_profiler_step_when_enabled(self):
        """Test execute_model steps the profiler before model execution."""
        from vllm.v1.outputs import ModelRunnerOutput

        from vllm_ascend.worker.worker import NPUWorker

        call_order = []

        # Create worker mock
        with (
            patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
            patch("vllm_ascend.worker.worker.get_pp_group") as mock_get_pp_group,
            patch("vllm_ascend.worker.worker.get_ascend_config") as mock_get_ascend_config,
        ):
            mock_ascend_config = MagicMock()
            mock_ascend_config.msmonitor_use_daemon = False
            mock_get_ascend_config.return_value = mock_ascend_config

            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.vllm_config = MagicMock()
            worker.vllm_config.parallel_config = MagicMock()
            worker.vllm_config.parallel_config.distributed_executor_backend = "ray"
            worker.profiler = MagicMock()
            worker.profiler.step.side_effect = lambda: call_order.append("step")
            worker._pp_send_work = []

            mock_pp_group = MagicMock()
            mock_pp_group.is_first_rank = True
            mock_pp_group.is_last_rank = True
            mock_get_pp_group.return_value = mock_pp_group

            mock_scheduler_output = MagicMock()
            mock_scheduler_output.total_num_scheduled_tokens = 1
            mock_model_output = MagicMock(spec=ModelRunnerOutput)

            def execute_model(*args):
                call_order.append("execute")
                return mock_model_output

            worker.model_runner.execute_model.side_effect = execute_model

            result = worker.execute_model(mock_scheduler_output)

            worker.profiler.step.assert_called_once()
            worker.model_runner.execute_model.assert_called_once_with(mock_scheduler_output, None)
            self.assertEqual(call_order, ["step", "execute"])
            self.assertEqual(result, mock_model_output)

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.enable_sp", return_value=False)
    @patch("vllm_ascend.worker.worker.get_pp_group")
    @patch("vllm_ascend.worker.worker.get_tp_group")
    def test_execute_model_middle_rank(
        self, mock_get_tp_group, mock_get_pp_group, mock_enable_sp, mock_get_ascend_config
    ):
        """Test execute_model method - middle rank case"""
        from vllm.sequence import IntermediateTensors

        mock_ascend_config = MagicMock()
        mock_ascend_config.msmonitor_use_daemon = False
        mock_get_ascend_config.return_value = mock_ascend_config

        from vllm_ascend.worker.worker import NPUWorker

        # Create worker mock
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.vllm_config = MagicMock()
            worker.vllm_config.parallel_config = MagicMock()
            worker.vllm_config.parallel_config.distributed_executor_backend = "ray"
            worker.profiler = None
            worker._pp_send_work = []

            # Set as middle rank (not first, not last)
            mock_pp_group = MagicMock()
            mock_pp_group.is_first_rank = False
            mock_pp_group.is_last_rank = False
            mock_get_pp_group.return_value = mock_pp_group

            # Setup tensor reception data
            mock_pp_group.irecv_tensor_dict.return_value = ({"tensor": "data"}, None, None)
            mock_pp_group.isend_tensor_dict.return_value = []

            # Mock return IntermediateTensors - use real type
            mock_intermediate_output = MagicMock(spec=IntermediateTensors)
            mock_intermediate_output.tensors = {"output_tensor": "data"}
            mock_intermediate_output.kv_connector_output = None  # Set to None to trigger return None
            worker.model_runner.execute_model.return_value = mock_intermediate_output

            mock_scheduler_output = MagicMock()
            mock_scheduler_output.total_num_scheduled_tokens = 1

            # Test execute_model
            result = worker.execute_model(mock_scheduler_output)

            # Verify tensor reception
            mock_pp_group.irecv_tensor_dict.assert_called_once()

            # Verify model execution with intermediate_tensors
            # Second parameter should be AsyncIntermediateTensors instance
            worker.model_runner.execute_model.assert_called_once()
            args, kwargs = worker.model_runner.execute_model.call_args
            self.assertEqual(args[0], mock_scheduler_output)

            # Verify tensor sending
            mock_pp_group.isend_tensor_dict.assert_called_once()

            # Middle rank without kv_transfer_group should return None
            self.assertIsNone(result)

    def test_execute_model_external_launcher(self):
        """Test execute_model method - external_launcher mode"""
        from vllm.v1.outputs import ModelRunnerOutput

        from vllm_ascend.worker.worker import NPUWorker

        # Create worker mock
        with (
            patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
            patch("vllm_ascend.worker.worker.get_pp_group") as mock_get_pp_group,
            patch("vllm_ascend.worker.worker.get_ascend_config") as mock_get_ascend_config,
        ):
            mock_ascend_config = MagicMock()
            mock_ascend_config.msmonitor_use_daemon = False
            mock_get_ascend_config.return_value = mock_ascend_config

            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.vllm_config = MagicMock()
            worker.vllm_config.parallel_config = MagicMock()
            worker.vllm_config.parallel_config.distributed_executor_backend = "external_launcher"
            worker.profiler = None
            worker._pp_send_work = []

            # Set as non-last rank
            mock_pp_group = MagicMock()
            mock_pp_group.is_first_rank = True
            mock_pp_group.is_last_rank = False
            mock_get_pp_group.return_value = mock_pp_group

            # Mock return result
            mock_scheduler_output = MagicMock()
            mock_scheduler_output.total_num_scheduled_tokens = 1
            mock_model_output = MagicMock(spec=ModelRunnerOutput)
            worker.model_runner.execute_model.return_value = mock_model_output

            # Test execute_model
            result = worker.execute_model(mock_scheduler_output)

            # In external_launcher mode, it doesn't enter middle processing logic, returns result directly
            self.assertEqual(result, mock_model_output)

    @patch("vllm_ascend.worker.worker.CaMemAllocator")
    @patch("vllm_ascend.worker.worker.shared_expert_tp_enable", return_value=False)
    def test_load_model_with_sleep_mode(self, _mock_shared_tp, mock_allocator_class):
        """Test load_model method - with sleep mode enabled"""
        from vllm_ascend.worker.worker import NPUWorker

        # Create worker mock
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.vllm_config = MagicMock()
            worker.vllm_config.model_config = MagicMock()
            worker.vllm_config.model_config.enable_sleep_mode = True
            worker.vllm_config.weight_transfer_config = None
            worker.vllm_config.kv_transfer_config = None
            worker.worker_sentinel = None

            # Setup allocator mock
            mock_allocator = MagicMock()
            mock_allocator.get_current_usage.return_value = 0
            mock_context = MagicMock()
            runtime_context = MagicMock()
            mock_allocator.use_memory_pool.side_effect = [mock_context, runtime_context]
            mock_allocator_class.get_instance.return_value = mock_allocator

            # Test load_model
            worker.load_model()

            # Verify calls
            mock_allocator_class.get_instance.assert_called_once()
            if vllm_version_is("0.35.0"):
                mock_allocator.use_memory_pool.assert_called_once_with(tag="weights")
                mock_context.__enter__.assert_called_once()
                worker.model_runner.load_model.assert_called_once_with()
            else:
                assert mock_allocator.use_memory_pool.call_args_list == [call(tag="weights"), call(tag="runtime")]
                mock_context.__enter__.assert_not_called()
                worker.model_runner.load_model.assert_called_once_with(
                    weights_allocation_context=mock_context, runtime_allocation_context=runtime_context
                )

    @patch("vllm_ascend.worker.worker.shared_expert_tp_enable", return_value=False)
    def test_load_model_leaves_prewarm_join_to_model_runner(self, _mock_shared_tp):
        """Joining prewarm threads belongs to the shared model load, not the worker."""
        from vllm_ascend.worker.worker import NPUWorker

        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.vllm_config = MagicMock()
            worker.vllm_config.model_config.enable_sleep_mode = False
            worker.vllm_config.weight_transfer_config = None
            worker.worker_sentinel = None

            with (
                patch("vllm_ascend.model_executor.warmup.nz_warmup.join_nz_warm_thread") as join_nz,
            ):
                worker.load_model()

            worker.model_runner.load_model.assert_called_once()
            join_nz.assert_not_called()

    @patch("vllm_ascend.worker.worker.set_random_seed")
    @patch("vllm_ascend.worker.worker.get_current_hardware_profile")
    @patch("vllm_ascend.worker.worker.CUDAGraphMode")
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.logger")
    @patch("vllm_ascend.worker.worker.NPUWorker._warm_up_atb")
    def test_compile_or_warm_up_model(
        self,
        mock_warm_up_atb,
        mock_logger,
        mock_get_ascend_config,
        mock_cudagraph_mode,
        mock_get_ascend_device_type,
        mock_set_random_seed,
    ):
        """compile_or_warm_up_model warms every compile size in eager mode and
        only the sizes outside cudagraph_capture_sizes when capturing graphs."""
        from vllm_ascend.worker.worker import NPUWorker

        mock_ascend_config = MagicMock()
        mock_ascend_config.ascend_compilation_config = MagicMock()
        mock_ascend_config.ascend_compilation_config.enable_npugraph_ex = False
        mock_ascend_config.enable_cpu_binding = False
        mock_get_ascend_config.return_value = mock_ascend_config
        mock_get_ascend_device_type.return_value = get_hardware_profile(AscendDeviceType.A2)
        mock_cudagraph_mode.NONE = mock_cudagraph_mode.NONE

        cases = (
            # (name, enforce_eager, expected_dummy_run_sizes, expect_capture, expected_log_count)
            ("eager_mode", True, [16, 8, 4, 1], False, 4),
            ("graph_capture", False, [16, 1], True, None),
        )
        for name, enforce_eager, expected_sizes, expect_capture, expected_log_count in cases:
            with self.subTest(case=name):
                # Reset decorator-level mocks per case: the asserts below
                # count calls within a single case only.
                mock_warm_up_atb.reset_mock()
                mock_logger.reset_mock()
                from vllm_ascend.worker.worker import NPUWorker

                with (
                    patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
                    patch.object(kw_module, "kernel_warmup") as mock_kernel_warmup,
                    patch("vllm_ascend.worker.worker.freeze_gc_heap"),
                ):
                    worker = NPUWorker()
                    worker.model_runner = MagicMock()
                    # Warmup would add one logger.info; this test counts them.
                    worker.model_runner.supports_v2_triton_warmup.return_value = False
                    worker.vllm_config = MagicMock(attention_config=AttentionConfig())
                    worker.model_config = MagicMock()
                    worker.model_config.enforce_eager = enforce_eager
                    worker.model_config.seed = 12345 if enforce_eager else 67890
                    worker.cache_config = MagicMock()
                    worker.cache_config.kv_cache_memory_bytes = 1024

                    worker.vllm_config.compilation_config = MagicMock()
                    worker.vllm_config.compilation_config.compile_sizes = [1, 4, 8, 16]
                    worker.vllm_config.compilation_config.cudagraph_capture_sizes = [4, 8]
                    worker.vllm_config.compilation_config.cudagraph_mode = mock_cudagraph_mode.FULL
                    worker.vllm_config.compilation_config.get_compile_ranges.return_value = []

                    worker.compile_or_warm_up_model()

                    # Warm-up runs by size descending, skipping capture sizes in graph mode
                    worker.model_runner._dummy_run.assert_has_calls(
                        [unittest.mock.call(size) for size in expected_sizes]
                    )

                    if expect_capture:
                        worker.model_runner.capture_model.assert_called_once()
                    else:
                        worker.model_runner.capture_model.assert_not_called()
                        self.assertEqual(mock_logger.info.call_count, expected_log_count)

                    mock_warm_up_atb.assert_called_once()
                    mock_kernel_warmup.assert_called_once_with(worker)

    def test_compile_or_warm_up_model_saves_startup_plan_after_graph_capture(self):
        """Use categorized-memory fallback when HiSparse profile metadata is absent."""
        from vllm_ascend.worker.worker import NPUWorker

        requested_memory = 10 << 30
        model_memory = 2 << 30
        peak_activation_memory = 1 << 30
        non_torch_memory = 512 << 20
        npugraph_memory = 256 << 20
        redundancy_buffer = 150 << 20
        expected_kv_cache_memory = (
            requested_memory
            - (model_memory + peak_activation_memory + non_torch_memory + npugraph_memory)
            - redundancy_buffer
        )

        with (
            patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
            patch.object(kw_module, "kernel_warmup") as mock_kernel_warmup,
            patch("vllm_ascend.worker.worker.freeze_gc_heap"),
            patch("vllm_ascend.worker.worker.maybe_save_startup_plan") as mock_save_startup_plan,
            patch("vllm_ascend.worker.worker.get_ascend_config") as mock_get_ascend_config,
            patch("vllm_ascend.worker.worker.get_current_hardware_profile") as mock_get_hardware_profile,
            patch("vllm_ascend.worker.worker.NPUWorker._warm_up_atb"),
            patch("vllm_ascend.worker.worker.set_random_seed"),
            patch("vllm_ascend.worker.worker.torch.npu.memory_reserved", return_value=0),
            patch("vllm_ascend.worker.worker.torch.npu.memory_allocated", return_value=0),
            patch("vllm_ascend.utils.lmhead_tp_enable", return_value=False),
        ):
            mock_get_ascend_config.return_value.enable_cpu_binding = False
            mock_get_hardware_profile.return_value.supports.return_value = False

            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.model_runner.model_memory_usage = model_memory
            worker.model_runner.capture_model.return_value = npugraph_memory
            worker.vllm_config = MagicMock(attention_config=SimpleNamespace(hisparse_config=object()))
            worker.vllm_config.compilation_config.compile_sizes = []
            worker.vllm_config.compilation_config.cudagraph_capture_sizes = []
            worker.vllm_config.compilation_config.get_compile_ranges.return_value = []
            worker.model_config = MagicMock(enforce_eager=False, seed=1234)
            worker.cache_config = MagicMock(kv_cache_memory_bytes=None, gpu_memory_utilization=0.9)
            worker.init_snapshot = MagicMock(free_memory=12 << 30, total_memory=16 << 30)
            worker.requested_memory = requested_memory
            worker.available_kv_cache_memory_bytes = requested_memory - model_memory
            worker.peak_activation_memory = peak_activation_memory
            worker.non_torch_memory = non_torch_memory

            self.assertFalse(hasattr(worker, "_hisparse_profiled_non_kv_memory"))
            worker.compile_or_warm_up_model()

            mock_kernel_warmup.assert_called_once_with(worker)
            worker.model_runner.capture_model.assert_called_once()
            mock_save_startup_plan.assert_called_once_with(worker, expected_kv_cache_memory)

    @patch("vllm_ascend.worker.worker.ensure_kv_transfer_initialized")
    @patch("vllm_ascend.worker.worker.CaMemAllocator")
    def test_initialize_from_config_with_sleep_mode(self, mock_allocator_class, mock_ensure_kv_transfer):
        """Test initialize_from_config method - with sleep mode enabled"""
        from vllm_ascend.worker.worker import NPUWorker

        # Create worker mock
        with (
            patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
            patch("vllm_ascend.worker.worker.ensure_kv_transfer_initialized"),
        ):
            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.vllm_config = MagicMock()
            worker.vllm_config.speculative_config = None
            worker.vllm_config.model_config = MagicMock()
            worker.vllm_config.model_config.enable_sleep_mode = True
            worker.vllm_config.kv_transfer_config = None

            # Setup allocator mock
            mock_allocator = MagicMock()
            kv_cache_context = MagicMock()
            runtime_context = MagicMock()
            mock_allocator.use_memory_pool.side_effect = [kv_cache_context, runtime_context]
            mock_allocator_class.get_instance.return_value = mock_allocator

            # Create mock kv_cache_config
            mock_kv_cache_config = MagicMock()
            mock_kv_cache_config.needs_kv_cache_zeroing = False

            # Test initialize_from_config
            worker.cache_config = worker.vllm_config.cache_config
            worker.initialize_from_config(mock_kv_cache_config)

            # KV backing stays in the inner kv_cache pool; init metadata uses
            # the outer runtime pool, matching upstream.
            assert mock_allocator_class.get_instance.call_count == 2
            assert mock_allocator.use_memory_pool.call_args_list == [
                call(tag="kv_cache"),
                call(tag="runtime"),
            ]
            kv_cache_context.__enter__.assert_not_called()
            kv_cache_context.__exit__.assert_not_called()
            runtime_context.__enter__.assert_called_once_with()
            runtime_context.__exit__.assert_called_once()
            worker.model_runner.initialize_kv_cache.assert_called_once_with(
                mock_kv_cache_config,
                kv_cache_allocation_context=kv_cache_context,
            )

    def test_acl_graph_sleep_wakeup_manager_sleep_resets_acl_graph_state(self):
        from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager

        graph_manager = MagicMock(spec=["release_graphs"])
        model_runner = SimpleNamespace(cudagraph_manager=graph_manager)
        saver = AclGraphSleepWakeupManager(MagicMock(), lambda: model_runner)
        with patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.AclGraphSleepWakeupManager.reset_graph"
        ) as mock_reset_graph:
            saver.sleep()
        mock_reset_graph.assert_called_once()
        graph_manager.release_graphs.assert_called_once_with()

    def test_hccl_sleep_wakeup_manager_sleep_waits_and_destroys(self):
        from vllm_ascend.device_allocator.sleep_mem_optimized import HcclSleepWakeupManager

        worker = MagicMock()
        handle = MagicMock()
        worker._pp_send_work = [handle]
        saver = HcclSleepWakeupManager(MagicMock(), worker)
        saver._destroyed = False

        with (
            patch("vllm_ascend.device_allocator.sleep_mem_optimized.torch.distributed.is_available", return_value=True),
            patch(
                "vllm_ascend.device_allocator.sleep_mem_optimized.torch.distributed.is_initialized",
                return_value=True,
            ),
            patch("vllm_ascend.device_allocator.sleep_mem_optimized.torch.npu.synchronize") as mock_synchronize,
            patch(
                "vllm_ascend.device_allocator.sleep_mem_optimized.HcclSleepWakeupManager.destroy_hccl",
                return_value=2,
            ) as mock_destroy,
        ):
            saver.sleep()

        handle.wait.assert_called_once()
        self.assertEqual(worker._pp_send_work, [])
        mock_synchronize.assert_called_once()
        mock_destroy.assert_called_once()

    @patch("vllm_ascend.worker.worker.ensure_kv_transfer_initialized")
    def test_initialize_from_config_without_sleep_mode(self, mock_ensure_kv_transfer):
        """Test initialize_from_config method - without sleep mode enabled"""
        from vllm_ascend.worker.worker import NPUWorker

        # Create worker mock
        with (
            patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
            patch("vllm_ascend.worker.worker.ensure_kv_transfer_initialized"),
        ):
            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.vllm_config = MagicMock()
            worker.vllm_config.speculative_config = None
            worker.vllm_config.model_config = MagicMock()
            worker.vllm_config.model_config.enable_sleep_mode = False
            worker.vllm_config.kv_transfer_config = None

            worker.cache_config = SimpleNamespace(hash_block_size=512, cache_hit_alignment_tokens=1024)
            worker.vllm_config.cache_config = worker.cache_config
            kv_cache_config = SimpleNamespace(
                needs_kv_cache_zeroing=False, hash_block_size=128, cache_hit_alignment_tokens=256
            )

            def check_resolved_metadata(*args, **kwargs):
                self.assertEqual(worker.cache_config.hash_block_size, 128)
                self.assertEqual(worker.cache_config.cache_hit_alignment_tokens, 256)

            initialize = worker.model_runner.initialize_kv_cache
            initialize.side_effect = check_resolved_metadata
            worker.initialize_from_config(kv_cache_config)
            initialize.assert_called_once_with(kv_cache_config, kv_cache_allocation_context=ANY)

    @patch("vllm_ascend.worker.worker.ensure_kv_transfer_initialized")
    def test_initialize_from_config_initializes_kv_block_zeroer_for_mrv2_mamba(self, mock_ensure_kv_transfer):
        """MRV2 KV-zero metadata follows the cache config without spec decode."""
        from vllm_ascend.worker.worker import NPUWorker

        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.model_runner = MagicMock(speculator=None)
            worker.vllm_config = MagicMock()
            worker.vllm_config.speculative_config = None
            worker.vllm_config.model_config.enable_sleep_mode = False

            mock_kv_cache_config = MagicMock()
            mock_kv_cache_config.needs_kv_cache_zeroing = True
            worker.cache_config = worker.vllm_config.cache_config

            worker.initialize_from_config(mock_kv_cache_config)

            worker.model_runner.initialize_kv_cache.assert_called_once_with(
                mock_kv_cache_config,
                kv_cache_allocation_context=ANY,
            )
            worker.model_runner._init_kv_zero_meta.assert_called_once_with()

    @patch("vllm_ascend.worker.worker.ensure_kv_transfer_initialized")
    def test_initialize_from_config_syncs_kv_cache_layout_to_draft_copies(self, mock_ensure_kv_transfer):
        """Detached draft CacheConfig copies receive the worker's resolved layout."""
        import vllm.envs as envs_vllm

        from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl
        from vllm_ascend.worker.worker import NPUWorker

        worker = object.__new__(NPUWorker)
        worker.cache_config = SimpleNamespace(
            kv_cache_layout=None,
            cache_dtype="auto",
            hash_block_size=128,
            cache_hit_alignment_tokens=128,
        )
        draft_speculator_cache_config = SimpleNamespace(kv_cache_layout=None, cache_dtype="auto")
        draft_layer_cache_config = SimpleNamespace(kv_cache_layout=None, cache_dtype="fp8")

        draft_impl = object.__new__(AscendAttentionBackendImpl)
        draft_impl.vllm_config = SimpleNamespace(cache_config=draft_layer_cache_config)
        target_impl = object.__new__(AscendAttentionBackendImpl)
        target_impl.vllm_config = SimpleNamespace(cache_config=worker.cache_config)

        speculator = SimpleNamespace(
            draft_vllm_config=SimpleNamespace(cache_config=draft_speculator_cache_config),
        )
        worker.model_runner = MagicMock(speculator=speculator)
        worker.vllm_config = SimpleNamespace(
            cache_config=worker.cache_config,
            speculative_config=None,
            kv_transfer_config=None,
            model_config=SimpleNamespace(enable_sleep_mode=False),
            compilation_config=SimpleNamespace(
                static_forward_context={
                    "model.layers.0.self_attn.attn": SimpleNamespace(impl=target_impl),
                    "draft.layers.0.self_attn.attn": SimpleNamespace(impl=draft_impl),
                }
            ),
        )
        kv_cache_config = SimpleNamespace(
            kv_cache_layout="LBHNC",
            needs_kv_cache_zeroing=False,
            hash_block_size=128,
            cache_hit_alignment_tokens=128,
        )

        with patch.object(envs_vllm, "VLLM_KV_CACHE_LAYOUT", None):
            worker.initialize_from_config(kv_cache_config)

            self.assertEqual(worker.cache_config.kv_cache_layout, "LBHNC")
            self.assertEqual(draft_speculator_cache_config.kv_cache_layout, "LBHNC")
            self.assertEqual(draft_layer_cache_config.kv_cache_layout, "LBHNC")
            self.assertEqual(draft_layer_cache_config.cache_dtype, "fp8")
            self.assertTrue(target_impl.use_bnsd_kv_cache)
            self.assertTrue(draft_impl.use_bnsd_kv_cache)


class TestNPUWorkerWeightUpdate(TestBase):
    def _make_worker(self, engine=None):
        from vllm_ascend.worker.worker import NPUWorker

        worker = object.__new__(NPUWorker)
        worker.weight_transfer_engine = engine
        worker._staging_future = None
        worker._weight_update_active = False
        worker._static_kernel_runtime_initialized = False
        worker._weight_update_is_draft = False
        worker._incomplete_weight_updates = set()
        worker._kv_cache_reclaimable = False
        worker._weight_update_kv_cache_loan = ExitStack()
        worker.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_index=0, world_size=1),
            # The inherited start hook reads this to gate draft updates.
            speculative_config=None,
        )
        worker.rank = 0
        worker.device = torch.device("cpu")
        worker.model_runner = MagicMock()
        worker.model_runner.extensible_kv_cache = None
        worker.model_runner.model = MagicMock()
        worker.model_config = MagicMock()
        return worker

    def _model_refresh_hook(self, worker):
        return worker.model_runner.on_target_weights_replaced

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_check_engine_raises_when_unconfigured(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.weight_nz_mode = 0
        worker = self._make_worker(engine=None)
        with self.assertRaises(RuntimeError):
            worker.init_weight_transfer_engine({})
        with self.assertRaises(RuntimeError):
            worker.start_weight_update()
        with self.assertRaises(RuntimeError):
            worker.update_weights({})
        with self.assertRaises(RuntimeError):
            worker.finish_weight_update()

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_start_weight_update_dispatches_to_engine(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.weight_nz_mode = 0
        engine = MagicMock()
        worker = self._make_worker(engine=engine)

        worker.start_weight_update()

        engine.start_weight_update.assert_called_once_with()
        self.assertTrue(worker._weight_update_active)

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_start_weight_update_validates_nested_model_before_dispatch(self, mock_get_ascend_config):
        from vllm.model_executor.model_loader.reload.types import WeightReloadValidator

        class UnsupportedReload(torch.nn.Module, WeightReloadValidator):
            def validate_weight_reload(self) -> None:
                raise NotImplementedError("unsupported weight reload")

        mock_get_ascend_config.return_value.weight_nz_mode = 0
        engine = MagicMock()
        worker = self._make_worker(engine=engine)
        model = torch.nn.Sequential(UnsupportedReload())
        worker.model_runner.model = model
        worker.model_runner.get_model.return_value = model

        with self.assertRaisesRegex(NotImplementedError, "unsupported weight reload"):
            worker.start_weight_update()

        engine.start_weight_update.assert_not_called()
        self.assertFalse(worker._weight_update_active)
        self.assertFalse(worker._incomplete_weight_updates)

    def _make_mxfp4_worker(self, mode):
        from vllm.config import set_current_vllm_config
        from vllm.model_executor.model_loader.reload import finish_reload, record_metadata_for_reloading, start_reload
        from vllm.model_executor.model_loader.reload.direct import track_loaded_params
        from vllm.model_executor.model_loader.utils import process_weights_after_loading

        from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
        from vllm_ascend.quantization.configs.modelslim_config import _make_modelslim_moe_weight_loader
        from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
        from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDynamicFusedMoEMethod

        layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
        torch.nn.Module.__init__(layer)
        layer.layer_name = "model.experts"
        layer.lora_base_layer_prefix = ""
        layer.local_num_experts = 2
        layer.quant_config = layer.shared_expert_online_loader = None
        layer.ckpt_gate_proj_name = "gate_proj"
        layer.ckpt_up_proj_name = "up_proj"
        layer.ckpt_down_proj_name = "down_proj"
        layer.is_fused_checkpoint_transposed = False
        layer.expert_map_manager = SimpleNamespace(
            num_fused_shared_experts=0, map_global_to_local=(-1, 0, -1, 1).__getitem__
        )
        layer.moe_config = SimpleNamespace(
            num_experts=4,
            num_logical_experts=4,
            ep_size=2,
            hidden_dim_unpadded=64,
            intermediate_size=64,
            intermediate_size_per_partition_unpadded=64,
            is_act_and_mul=True,
            tp_rank=0,
            tp_shard_with_padding=False,
            moe_parallel_config=SimpleNamespace(tp_size=1),
        )
        scheme = object.__new__(AscendW4A8MXFPDynamicFusedMoEMethod)
        scheme.group_size = 32
        scheme.use_expert_weight_list = False
        layer.quant_method = AscendFusedMoEMethod(scheme, layer.moe_config)
        layer.weight_loader = _make_modelslim_moe_weight_loader(layer.weight_loader)
        layer.quant_method.create_weights(layer, 2, 64, 64, torch.uint8, weight_loader=layer.weight_loader)
        model = torch.nn.Module()
        model.experts = layer
        model.load_weights = lambda pairs: {f"experts.{name}" for name in layer.load_weights(pairs)}
        engine = MagicMock()
        worker = self._make_worker(engine)
        worker.model_runner.get_model.return_value = worker.model_runner.model = model
        worker.model_config = SimpleNamespace(
            sleep_preserve_parameter_names=[], quantization="ascend", word_embeddings_untied_by_checkpoint=False
        )
        if mode == "layerwise":
            record_metadata_for_reloading(model)
        else:
            track_loaded_params(model)
        weights = {
            f"{expert}.{projection}.{suffix}": torch.full((64, cols), 17, dtype=torch.uint8)
            for expert in (1, 3)
            for projection in ("gate_proj", "up_proj", "down_proj")
            for suffix, cols in (("weight", 32), ("weight_scale", 2))
        }
        model.load_weights(weights.items())
        with set_current_vllm_config(worker.vllm_config):
            process_weights_after_loading(model, worker.model_config, worker.device)
        engine.start_weight_update.side_effect = lambda: start_reload(model)
        engine.update_weights.side_effect = lambda info: model.load_weights(info.items())
        engine.finish_weight_update.side_effect = lambda: finish_reload(model, worker.model_config, worker.device)
        return worker, layer, {key: torch.full_like(t, 93) for key, t in weights.items()}

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_mxfp4_reload_requires_all_local_shards(self, mock_get_ascend_config):
        from vllm import envs

        from vllm_ascend.quantization.methods.w4a8 import w4a8_mxfp4

        mock_get_ascend_config.return_value.weight_nz_mode = 0
        for mode in ("direct", "layerwise"):
            with (
                self.subTest(mode=mode),
                patch.object(envs, "VLLM_RELOAD_MODE", mode),
                patch.object(w4a8_mxfp4, "use_cann_megamoe", return_value=False),
                patch.object(w4a8_mxfp4.NzCastSpec, "cast", lambda spec, weight: weight.clone()),
            ):
                worker, layer, weights = self._make_mxfp4_worker(mode)
                original = dict(layer.named_parameters())
                addresses = {name: p.data_ptr() for name, p in original.items()}
                worker.model_config.sleep_preserve_parameter_names = ["experts.w2_weight_scale"]
                with self.assertRaisesRegex(ValueError, "cannot preserve experts.w2_weight_scale"):
                    worker.start_weight_update()
                worker.weight_transfer_engine.start_weight_update.assert_not_called()
                worker.model_config.sleep_preserve_parameter_names = ["*.embed_tokens.weight"]

                for key, shape in (
                    ("3.down_proj.weight", (64, 16)),
                    ("3.up_proj.weight_scale", (64, 1)),
                    ("3.gate_proj.weight", (1, 64, 32)),
                    ("3.down_proj.weight", (2, 64, 32)),
                ):
                    worker.start_weight_update()
                    worker.update_weights({k: v for k, v in weights.items() if k.startswith("1.")})
                    worker.update_weights({key: torch.full(shape, 54, dtype=torch.uint8)})
                    with self.assertRaisesRegex(ValueError, "expected"):
                        worker.finish_weight_update()
                    self.assertTrue(worker.has_incomplete_weight_update())
                    first_expert = original["w2_weight"][0]
                    self.assertTrue(torch.all(first_expert == (93 if mode == "direct" else 17)))

                for missing, duplicate in (
                    ("3.down_proj.weight", False),
                    ("3.down_proj.weight", True),
                    ("3.up_proj.weight", True),
                    ("3.gate_proj.weight_scale", True),
                    ("3.up_proj.weight_scale", False),
                ):
                    worker.start_weight_update()
                    worker.update_weights({k: v for k, v in weights.items() if k.startswith("1.")})
                    second = {k: v for k, v in weights.items() if k.startswith("3.") and k != missing}
                    if duplicate:
                        second["1" + missing[1:]] = weights[missing]
                    # A duplicate must not make one EP rank fail mid-transfer.
                    worker.update_weights(second)
                    with self.assertRaisesRegex(RuntimeError, "missing .* for local expert 1"):
                        worker.finish_weight_update()
                    self.assertTrue(worker.has_incomplete_weight_update())
                    self.assertFalse(worker._weight_update_active)
                    if mode == "layerwise":
                        self.assertTrue(all(torch.all(p == 17) for p in original.values()))

                worker.start_weight_update()
                with self.assertRaisesRegex(RuntimeError, "missing|did not load"):
                    worker.finish_weight_update()
                self.assertTrue(worker.has_incomplete_weight_update())
                worker.model_runner.on_target_weights_replaced.assert_not_called()

                worker.start_weight_update()
                worker.update_weights({k: v for k, v in weights.items() if not k.endswith("down_proj.weight")})
                with self.assertRaisesRegex(RuntimeError, "already active"):
                    worker.start_weight_update()
                # Unnumbered checkpoints are split upstream before the per-expert loader.
                fused = torch.full((4, 64, 32), 93, dtype=torch.uint8)
                fused[3].fill_(54)
                worker.update_weights({"down_proj": fused})
                worker.finish_weight_update()
                self.assertFalse(worker.has_incomplete_weight_update())
                self.assertEqual({name: p.data_ptr() for name, p in layer.named_parameters()}, addresses)
                torch.testing.assert_close(layer.w2_weight, fused[[1, 3]])
                for param in (layer.w13_weight, layer.w13_weight_scale, layer.w2_weight_scale):
                    self.assertTrue(torch.all(param == 93))

    def _start_mxfp4_test(self, mode="layerwise"):
        from vllm import envs

        from vllm_ascend.quantization.methods.w4a8 import w4a8_mxfp4

        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("vllm_ascend.worker.worker.get_ascend_config")).return_value.weight_nz_mode = 0
        stack.enter_context(patch.object(envs, "VLLM_RELOAD_MODE", mode))
        stack.enter_context(patch.object(w4a8_mxfp4, "maybe_trans_nz", lambda weight, **_: weight))
        stack.enter_context(patch.object(w4a8_mxfp4, "use_cann_megamoe", return_value=False))
        stack.enter_context(patch.object(w4a8_mxfp4.NzCastSpec, "cast", lambda spec, weight: weight.clone()))
        return self._make_mxfp4_worker(mode)

    def test_mxfp4_layerwise_rejects_late_local_writes(self):
        worker, layer, weights = self._start_mxfp4_test()
        for shape in ((64, 32), (2, 64, 32)):
            worker.start_weight_update()
            worker.update_weights(weights)
            worker.update_weights({"3.down_proj.weight": torch.full(shape, 54, dtype=torch.uint8)})
            with self.assertRaisesRegex(ValueError, "arrived after processing"):
                worker.finish_weight_update()
            self.assertTrue(torch.all(layer.w2_weight == 93))
            self.assertTrue(worker.has_incomplete_weight_update())

        worker.start_weight_update()
        worker.update_weights(weights)
        worker.update_weights({"2.down_proj.weight": torch.full((64, 32), 54, dtype=torch.uint8)})
        worker.finish_weight_update()
        self.assertFalse(worker.has_incomplete_weight_update())
        self.assertTrue(torch.all(layer.w2_weight == 93))

    def test_mxfp4_layerwise_retry_after_failed_cast(self):
        from vllm_ascend.quantization.nz import NzCastSpec

        worker, layer, weights = self._start_mxfp4_test()
        original = dict(layer.named_parameters())
        for omit in (True, False):
            worker.start_weight_update()
            with (
                patch.object(NzCastSpec, "cast", side_effect=RuntimeError("W13 cast failed")),
                self.assertRaisesRegex(RuntimeError, "W13 cast failed"),
            ):
                worker.update_weights(weights)
            worker.start_weight_update()
            if omit:
                with self.assertRaisesRegex(RuntimeError, "missing .* for local expert"):
                    worker.finish_weight_update()
                self.assertTrue(worker.has_incomplete_weight_update())
            else:
                worker.update_weights(weights)
                worker.finish_weight_update()
                self.assertFalse(worker.has_incomplete_weight_update())
            for name, param in original.items():
                self.assertIs(getattr(layer, name), param)
                self.assertTrue(torch.all(param == (17 if omit else 93)))

    def test_mxfp4_ep_bad_last_shard_allows_full_retry(self):
        for mode in ("direct", "layerwise"):
            left, first, weights = self._start_mxfp4_test(mode)
            right, second, _ = self._make_mxfp4_worker(mode)
            first.expert_map_manager.map_global_to_local = (0, 1, -1, -1).__getitem__
            second.expert_map_manager.map_global_to_local = (-1, -1, 0, 1).__getitem__
            packet = {str(i) + k[1:]: v for i in range(4) for k, v in weights.items() if k.startswith("1.")}
            last = "3.down_proj.weight_scale"
            for bad in ({"0.down_proj.weight_scale": packet[last]}, {last: packet[last][:, :1]}):
                with self.subTest(mode=mode, key=next(iter(bad))):
                    for worker in (left, right):
                        worker.start_weight_update()
                        worker.update_weights({k: v for k, v in packet.items() if k != last})
                        worker.update_weights(bad)
                        self.assertTrue(worker._weight_update_active)
                    if last in bad or mode == "direct":
                        left.finish_weight_update()
                    else:
                        with self.assertRaisesRegex(ValueError, "arrived after processing"):
                            left.finish_weight_update()
                    with self.assertRaisesRegex((ValueError, RuntimeError), "expected|missing"):
                        right.finish_weight_update()
                    for worker in (left, right):
                        self.assertFalse(worker._weight_update_active)
                        worker.start_weight_update()
                        worker.update_weights(packet)
                        worker.finish_weight_update()
                        self.assertFalse(worker.has_incomplete_weight_update())
                        self.assertTrue(all(torch.all(p == 93) for p in worker.get_model().parameters()))

    def _make_mxfp4_linear(self, *, dense=True, merged=False, input_size=64):
        from vllm.model_executor.layers.linear import MergedColumnParallelLinear, RowParallelLinear
        from vllm.model_executor.model_loader.reload import record_metadata_for_reloading
        from vllm.model_executor.models.utils import AutoWeightsLoader

        from vllm_ascend.quantization.method_adapters import AscendLinearMethod
        from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDynamicLinearMethod

        worker, _, weights = self._start_mxfp4_test()
        model = worker.get_model()
        if dense:
            del model.experts
        model.self_attn = torch.nn.Module()
        cls = MergedColumnParallelLinear if merged else RowParallelLinear
        linear = cls.__new__(cls)
        torch.nn.Module.__init__(linear)
        linear.tp_rank, linear.tp_size = 0, 1
        linear.prefix = "gate_up_proj" if merged else "self_attn.o_proj"
        if merged:
            model.gate_up_proj = linear
            linear.output_sizes, linear.padding_size = [64, 64], 0
            linear.shard_ids, linear.loaded_shard_ids = (0, 1), {}
        else:
            model.self_attn.o_proj = linear
        scheme = object.__new__(AscendW4A8MXFPDynamicLinearMethod)
        scheme.group_size = 32
        linear.quant_method = AscendLinearMethod(scheme)
        sizes = [64, 64] if merged else [64]
        linear.quant_method.create_weights(
            linear, input_size, sizes, input_size, sum(sizes), torch.bfloat16, weight_loader=linear.weight_loader
        )
        for param in linear.parameters():
            param.data.fill_(17)
        record_metadata_for_reloading(linear)
        linear.quant_method.process_weights_after_loading(linear)
        model.load_weights = lambda items: AutoWeightsLoader(model).load_weights(items)
        experts = {} if dense else {f"experts.{key}": value for key, value in weights.items()}
        return worker, linear, experts

    def test_mxfp4_layerwise_retry_drops_partial_linear(self):
        for dense in (False, True):
            worker, linear, experts = self._make_mxfp4_linear(dense=dense)
            weight = torch.full((64, 32), 93, dtype=torch.uint8)
            scale = torch.full((64, 2), 93, dtype=torch.uint8)
            worker.start_weight_update()
            with self.assertRaisesRegex(ValueError, "unknown_key"):
                worker.update_weights(
                    {"self_attn.o_proj.weight": torch.full_like(weight, 55), "self_attn.o_proj.unknown_key": scale}
                )
            worker.start_weight_update()
            worker.update_weights({"self_attn.o_proj.weight": weight})
            self.assertTrue(linear.weight_scale.is_meta)
            worker.update_weights(
                {"self_attn.o_proj.weight": weight, "self_attn.o_proj.weight_scale": scale, **experts}
            )
            worker.finish_weight_update()
            self.assertTrue(torch.all(linear.weight == 93))
            self.assertTrue(torch.all(linear.weight_scale == 93))

    def test_mxfp4_layerwise_late_square_linear_weight(self):
        worker, linear, experts = self._make_mxfp4_linear(dense=False, input_size=128)
        original = linear.weight
        for value in (93, 54):
            weight = torch.full((64, 64), value, dtype=torch.uint8)
            weight[0, 1], weight[1, 0] = 19, 27
            scale = torch.full((64, 4), value, dtype=torch.uint8)
            worker.start_weight_update()
            worker.update_weights({"self_attn.o_proj.weight": weight, "self_attn.o_proj.weight_scale": scale})
            worker.update_weights({"self_attn.o_proj.weight": weight})
            worker.update_weights(experts)
            worker.finish_weight_update()
            self.assertIs(linear.weight, original)
            torch.testing.assert_close(linear.weight, weight.T)
            self.assertTrue(torch.all(linear.weight_scale == value))

    def test_mxfp4_layerwise_preserves_whole_linear_only(self):
        worker, linear, experts = self._make_mxfp4_linear(dense=False)
        worker.model_config.sleep_preserve_parameter_names = ["*.o_proj.weight_scale"]
        with self.assertRaisesRegex(ValueError, "weight_scale"):
            worker.start_weight_update()
        worker.weight_transfer_engine.start_weight_update.assert_not_called()
        worker.model_config.sleep_preserve_parameter_names = ["*.o_proj.*"]
        worker.start_weight_update()
        worker.update_weights(experts)
        worker.finish_weight_update()
        self.assertTrue(all(torch.all(p == 17) for p in linear.parameters()))

    def test_mxfp4_layerwise_merged_linear_shards(self):
        worker, linear, _ = self._make_mxfp4_linear(merged=True)
        original = dict(linear.named_parameters())

        def load(parts):
            params = dict(linear.named_parameters())
            for name, shard in parts:
                param = params[name]
                width = 32 if name == "weight" else 2
                data = torch.full((64, width), 93 + shard, dtype=torch.uint8)
                param.weight_loader(param, data, shard)

        worker.weight_transfer_engine.update_weights.side_effect = load
        worker.start_weight_update()
        worker.update_weights((("weight", 0), ("weight", 1), ("weight_scale", 0), ("weight_scale", 0)))
        with self.assertRaisesRegex(ValueError, "missing weight_scale"):
            worker.finish_weight_update()
        self.assertTrue(all(torch.all(p == 17) for p in original.values()))

        worker.start_weight_update()
        worker.update_weights((("weight", 0), ("weight_scale", 1)))
        worker.update_weights((("weight", 0), ("weight", 1), ("weight_scale", 0)))
        worker.finish_weight_update()
        for name, param in original.items():
            self.assertIs(getattr(linear, name), param)
            for shard, part in enumerate(param.transpose(0, 1).chunk(2)):
                self.assertTrue(torch.all(part == 93 + shard))

    @staticmethod
    def _enable_inplace_reload(worker):
        from functools import partial

        from vllm.model_executor.model_loader.reload.inplace import reload_weights

        config = worker.vllm_config
        config.model_config = worker.model_config
        config.load_config = SimpleNamespace(device="cpu", release_weight_page_cache=False)
        config.lora_config = None
        worker.model_runner.reload_weights.side_effect = partial(reload_weights, config, worker.get_model())
        worker._refresh_after_weight_update = MagicMock()

    def test_mxfp4_layerwise_retry_after_inplace_failure(self):
        worker, linear, _ = self._make_mxfp4_linear()
        self._enable_inplace_reload(worker)
        weight_name = "self_attn.o_proj.weight"
        scale_name = "self_attn.o_proj.weight_scale"
        for retry_with_transfer, value in ((True, 93), (False, 82)):
            weight = torch.full((64, 32), value, dtype=torch.uint8)
            scale = torch.full((64, 2), value, dtype=torch.uint8)
            stale = torch.full_like(scale, 55)
            with self.assertRaisesRegex(ValueError, "unknown_key"):
                worker.reload_weights(iter([(scale_name, stale), ("self_attn.o_proj.unknown_key", stale)]))
            if retry_with_transfer:
                worker.start_weight_update()
                worker.update_weights({scale_name: scale})
                worker.update_weights({weight_name: weight})
                worker.finish_weight_update()
            else:
                worker.reload_weights(iter([(weight_name, weight), (scale_name, scale)]))
            self.assertTrue(torch.all(linear.weight == value))
            self.assertTrue(torch.all(linear.weight_scale == value))

    @unittest.skipIf(vllm_version_is("0.35.0"), "This runner only reloads the target from disk.")
    def test_mxfp4_draft_transfer_after_failed_disk_reload(self):
        from functools import partial

        from vllm.model_executor.model_loader.base_loader import BaseModelLoader
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        worker, linear, _ = self._make_mxfp4_linear()
        self._enable_inplace_reload(worker)
        runner = worker.model_runner
        # The existing transfer engine targets the draft. Disk reload also sees the target.
        draft = worker.get_model()
        runner.get_draft_model.return_value = draft
        runner.get_model.return_value = runner.model = torch.nn.Module()
        config = runner.vllm_config = worker.vllm_config
        config.model_config.model = "shared"
        worker.speculative_config = config.speculative_config = SimpleNamespace(
            prefill_context_kv_only=False,
            draft_model_config=SimpleNamespace(model="shared", quantization="ascend"),
            draft_load_config=config.load_config,
            apply_draft_overrides=lambda current: current,
        )
        runner.reload_weights.side_effect = partial(GPUModelRunner.reload_weights, runner)
        weight_name = "self_attn.o_proj.weight"
        stale = torch.full((64, 32), 55, dtype=torch.uint8)
        loader = MagicMock()
        loader.reload_model.side_effect = partial(BaseModelLoader.reload_model, loader)
        loader.get_all_weights.return_value = iter([(weight_name, stale), ("self_attn.o_proj.unknown_key", stale)])
        with (
            patch("vllm.model_executor.model_loader.reload.inplace._get_reload_loader", return_value=loader),
            self.assertRaisesRegex(ValueError, "unknown_key"),
        ):
            worker.reload_weights()
        loader.get_all_weights.assert_called_once_with(config.speculative_config.draft_model_config, draft)
        worker.start_draft_weight_update()
        worker.update_weights({weight_name: torch.full_like(stale, 93)})
        worker.update_weights({"self_attn.o_proj.weight_scale": torch.full((64, 2), 93, dtype=torch.uint8)})
        worker.finish_weight_update()
        self.assertTrue(torch.all(linear.weight == 93))
        self.assertTrue(torch.all(linear.weight_scale == 93))

    def test_mxfp4_reload_weights_sets_current_config(self):
        from vllm.config import get_current_vllm_config_or_none

        for mode in ("direct", "layerwise"):
            worker, layer, weights = self._start_mxfp4_test(mode)
            self._enable_inplace_reload(worker)
            previous = get_current_vllm_config_or_none()
            worker.reload_weights(iter(weights.items()))
            self.assertIs(get_current_vllm_config_or_none(), previous)
            worker._refresh_after_weight_update.assert_called_once_with()
            self.assertTrue(all(torch.all(p == 93) for p in layer.parameters()))

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_start_weight_update_rejects_reentry(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.weight_nz_mode = 0
        engine = MagicMock()
        worker = self._make_worker(engine=engine)
        worker.start_weight_update()

        with self.assertRaisesRegex(RuntimeError, "already active"):
            worker.start_weight_update()

        engine.start_weight_update.assert_called_once_with()

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_start_weight_update_rejects_nz(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.weight_nz_mode = 1
        engine = MagicMock()
        worker = self._make_worker(engine=engine)

        with self.assertRaises(ValueError):
            worker.start_weight_update()

        engine.start_weight_update.assert_not_called()
        self.assertFalse(worker._weight_update_active)

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_failed_start_can_be_restarted(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.weight_nz_mode = 0
        engine = MagicMock()
        engine.start_weight_update.side_effect = [RuntimeError("start failed"), None]
        worker = self._make_worker(engine=engine)
        has_incomplete_update = getattr(worker, "has_incomplete_weight_update", None)

        with self.assertRaisesRegex(RuntimeError, "start failed"):
            worker.start_weight_update()

        engine.reset_weight_update_target.assert_called_once_with()
        self.assertFalse(worker._weight_update_active)
        if has_incomplete_update is not None:
            self.assertTrue(has_incomplete_update())
        worker.start_weight_update()
        worker.finish_weight_update()
        if has_incomplete_update is not None:
            self.assertFalse(has_incomplete_update())

    def test_update_weights_requires_start(self):
        engine = MagicMock()
        worker = self._make_worker(engine=engine)
        with self.assertRaises(RuntimeError):
            worker.update_weights({"names": [], "dtype_names": [], "shapes": []})

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_update_weights_dispatches_to_engine(self, mock_get_ascend_config):
        from vllm.config import get_current_vllm_config

        mock_get_ascend_config.return_value.weight_nz_mode = 0
        engine = MagicMock()
        worker = self._make_worker(engine=engine)

        def check_config(_update_info):
            self.assertIs(get_current_vllm_config(), worker.vllm_config)

        engine.update_weights.side_effect = check_config
        worker.start_weight_update()
        worker.update_weights({"foo": "bar"})
        worker.finish_weight_update()

        engine.update_weights.assert_called_once_with({"foo": "bar"})
        engine.finish_weight_update.assert_called_once_with()
        self.assertFalse(worker._weight_update_active)

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_update_weights_selects_payload_by_global_rank(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.weight_nz_mode = 0
        engine = MagicMock()
        worker = self._make_worker(engine=engine)
        worker.vllm_config.parallel_config.data_parallel_index = 1
        worker.vllm_config.parallel_config.world_size = 2
        worker.rank = 1
        payloads = [{"worker_rank": rank} for rank in range(4)]

        worker.start_weight_update()
        worker.update_weights(payloads)
        worker.finish_weight_update()

        engine.update_weights.assert_called_once_with(payloads[3])

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_update_weights_resets_active_on_error(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.weight_nz_mode = 0
        engine = MagicMock()
        engine.update_weights.side_effect = [ValueError("boom"), None]
        worker = self._make_worker(engine=engine)
        worker.start_weight_update()

        with self.assertRaisesRegex(ValueError, "boom"):
            worker.update_weights({"foo": "bar"})

        self.assertFalse(worker._weight_update_active)
        engine.reset_weight_update_target.assert_called_once_with()
        worker.start_weight_update()
        worker.update_weights({"foo": "bar"})
        worker.finish_weight_update()
        engine.finish_weight_update.assert_called_once_with()

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_finish_weight_update_refreshes_model_after_base_weights(self, mock_get_ascend_config):
        from vllm.config import get_current_vllm_config

        mock_get_ascend_config.return_value.weight_nz_mode = 0
        engine = MagicMock()
        worker = self._make_worker(engine=engine)
        worker.start_weight_update()
        refresh = self._model_refresh_hook(worker)

        def check_finish_config():
            self.assertIs(get_current_vllm_config(), worker.vllm_config)
            refresh.assert_not_called()

        engine.finish_weight_update.side_effect = check_finish_config
        worker.finish_weight_update()

        engine.finish_weight_update.assert_called_once_with()
        engine.reset_weight_update_target.assert_called_once_with()
        refresh.assert_called_once_with()
        self.assertFalse(worker._weight_update_active)

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_failed_finish_can_recover(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.weight_nz_mode = 0
        for mode in ("layerwise", "direct"):
            with self.subTest(mode=mode), patch.dict("os.environ", {"VLLM_RELOAD_MODE": mode}):
                engine = MagicMock()
                engine.finish_weight_update.side_effect = [RuntimeError("finish failed"), None]
                worker = self._make_worker(engine=engine)
                worker.start_weight_update()
                refresh = self._model_refresh_hook(worker)

                with self.assertRaisesRegex(RuntimeError, "finish failed"):
                    worker.finish_weight_update()

                refresh.assert_not_called()
                # vLLM #68041 ends a failed update session in either reload mode.
                self.assertFalse(worker._weight_update_active)
                self.assertTrue(worker.has_incomplete_weight_update())
                worker.start_weight_update()
                worker.finish_weight_update()
                self.assertFalse(worker._weight_update_active)
                refresh.assert_called_once_with()

    def test_finish_without_start_raises(self):
        engine = MagicMock()
        worker = self._make_worker(engine=engine)

        with self.assertRaises(RuntimeError):
            worker.finish_weight_update()

    def test_double_finish_raises(self):
        engine = MagicMock()
        worker = self._make_worker(engine=engine)
        worker._weight_update_active = True

        worker.finish_weight_update()

        with self.assertRaises(RuntimeError):
            worker.finish_weight_update()

    def test_update_after_finish_requires_restart(self):
        engine = MagicMock()
        worker = self._make_worker(engine=engine)
        worker._weight_update_active = True
        worker.finish_weight_update()

        with self.assertRaises(RuntimeError):
            worker.update_weights({"names": [], "dtype_names": [], "shapes": []})

    @patch("vllm_ascend.worker.worker.ensure_ec_transfer_shutdown")
    @patch("vllm_ascend.worker.worker.ensure_kv_transfer_shutdown")
    def test_shutdown_releases_engine(self, mock_kv_shutdown, mock_ec_shutdown):
        engine = MagicMock()
        worker = self._make_worker(engine=engine)
        worker.profiler = None

        worker.shutdown()

        mock_kv_shutdown.assert_called_once_with()
        mock_ec_shutdown.assert_called_once_with()
        engine.shutdown.assert_called_once()

    @patch("vllm_ascend.worker.worker.ensure_kv_transfer_shutdown")
    def test_shutdown_closes_eplb_before_releasing_resources(self, _mock_kv_shutdown):
        engine = MagicMock()
        worker = self._make_worker(engine=engine)
        worker.profiler = None
        state = MagicMock(spec=AscendEplbState)
        worker.model_runner.eplb_state = state
        cleanup = MagicMock()
        cleanup.attach_mock(state.close, "close_eplb")
        cleanup.attach_mock(engine.shutdown, "shutdown_engine")
        cleanup.attach_mock(worker.model_runner.shutdown, "shutdown_runner")

        worker.shutdown()

        self.assertEqual([call[0] for call in cleanup.mock_calls], ["close_eplb", "shutdown_engine", "shutdown_runner"])

    @patch("vllm_ascend.worker.worker.ensure_kv_transfer_shutdown")
    def test_failed_eplb_close_blocks_resource_release(self, mock_kv_shutdown):
        engine = MagicMock()
        worker = self._make_worker(engine=engine)
        worker.profiler = MagicMock()
        state = MagicMock(spec=AscendEplbState)
        state.close.side_effect = SystemExit("EPLB cleanup failed")
        worker.model_runner.eplb_state = state

        with self.assertRaises(SystemExit):
            worker.shutdown()

        mock_kv_shutdown.assert_not_called()
        worker.profiler.shutdown.assert_not_called()
        engine.shutdown.assert_not_called()
        worker.model_runner.shutdown.assert_not_called()


class TestKVPPWorkerBudget(TestBase):
    def get_specs(self, config, specs, drafts, pcp_rank, tp_rank):
        # NPUWorker construction registers device operators. Start at its CPU
        # cache declaration boundary with the declarations a loaded runner returns.
        worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
        worker.vllm_config = config
        worker.model_runner = SimpleNamespace(
            get_kv_cache_spec=lambda: specs,
            get_kv_cache_layer_configs=lambda: make_layer_cache_configs(specs, drafts),
            speculator=SimpleNamespace(draft_attn_layer_names=set(drafts)),
        )
        worker._kvpp_cache_allocation_plan = None
        with (
            patch.object(worker_module, "get_tp_group", return_value=SimpleNamespace(rank_in_group=tp_rank)),
            patch.object(worker_module, "get_pcp_group", return_value=SimpleNamespace(rank_in_group=pcp_rank)),
            patch.object(worker_module, "get_pp_group", return_value=SimpleNamespace(is_last_rank=True)),
            patch.object(
                worker_module,
                "get_ascend_config",
                return_value=SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False)),
            ),
        ):
            return worker, worker.get_kv_cache_spec()

    def test_worker_converts_physical_budget_for_its_pcp_tp_owner(self):
        # Logical bytes include every layer. Physical bytes include two scratch
        # buffers, the MTP cache and only the target layers assigned to this rank.
        for tp, pcp, pcp_rank, tp_rank, cost in ((3, 1, 0, 1, 392), (2, 2, 1, 0, 360), (2, 2, 1, 1, 328)):
            with self.subTest(tp=tp, pcp=pcp, pcp_rank=pcp_rank, tp_rank=tp_rank):
                specs = make_kvpp_specs()
                worker, returned = self.get_specs(make_kvpp_config(tp, pcp), specs, [layer_name(17)], pcp_rank, tp_rank)
                self.assertEqual(returned, specs)
                self.assertEqual(worker._kvpp_cache_allocation_plan.logical_cache_spec, specs)
                for available, expected in ((cost * 3 - 1, 952), (cost * 3, 1428)):
                    self.assertEqual(worker._apply_kvpp_memory_budget(available), expected)
                    self.assertEqual(worker.available_kv_cache_memory_bytes, available)

    def test_dspark_windowed_drafts_use_full_layout_only_for_kvpp(self):
        for rank in range(3):
            for block_size in (1, 2):
                for enabled in (False, True):
                    with self.subTest(rank=rank, block_size=block_size, enabled=enabled):
                        config, specs, drafts = make_dspark_kvpp_case()
                        full = create_kvpp_cache_allocation_plan(config, specs, rank)
                        config.additional_config["enable_kvpp"] = enabled
                        for name in drafts:
                            specs[name] = SlidingWindowSpec(
                                block_size=block_size,
                                num_kv_heads=2,
                                head_size=8,
                                dtype=torch.float16,
                                sliding_window=4,
                            )
                        worker, returned = self.get_specs(config, specs, drafts, 0, rank)
                        for name in drafts:
                            self.assertIsInstance(specs[name], SlidingWindowSpec)
                            self.assertEqual((specs[name].block_size, specs[name].sliding_window), (block_size, 4))
                        plan = worker._kvpp_cache_allocation_plan
                        if not enabled:
                            self.assertIsNone(plan)
                            self.assertEqual(returned.keys(), specs.keys())
                            for name, spec in specs.items():
                                self.assertIs(returned[name], spec)
                            self.assertEqual(worker._apply_kvpp_memory_budget(1176), 1176)
                            self.assertEqual(worker.available_kv_cache_memory_bytes, 1176)
                            continue
                        self.assertIsNot(returned, specs)
                        self.assertEqual(plan.logical_cache_spec, returned)
                        self.assertEqual(plan.layer_owner_ranks, full.layer_owner_ranks)
                        self.assertEqual(plan.tensor_sizes, full.tensor_sizes)
                        self.assertEqual(plan.get_num_blocks(8192), full.get_num_blocks(8192))
                        for name, spec in returned.items():
                            if name in drafts:
                                self.assertIsInstance(spec, FullAttentionSpec)
                                self.assertEqual(spec.block_size, 2)
                                self.assertNotIn(name, plan.layer_owner_ranks)
                            else:
                                self.assertIs(spec, specs[name])
