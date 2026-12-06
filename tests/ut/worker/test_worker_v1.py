import importlib
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import torch
from vllm.config import CacheConfig, ModelConfig, ParallelConfig, ProfilerConfig, VllmConfig
from vllm.config.attention import AttentionConfig
from vllm.sequence import IntermediateTensors
from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

from tests.ut.base import TestBase
from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, UniformTypeKVCacheSpecs
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbState
from vllm_ascend.utils import vllm_version_is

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
    @patch(init_cached_hf_modules_path, create=True)
    @patch("vllm_ascend.worker.worker.TorchNPUProfilerWrapper")
    def test_init_npu_worker_normal_case(
        self,
        mock_profiler_wrapper,
        mock_init_cached_hf_modules,
        mock_check_ascend_device_type,
        mock_init_ascend_config,
        mock_get_ascend_config,
        mock_register_ascend_customop,
        mock_register_atb_extensions,
        mock_ops,
        mock_adapt_patch,
    ):
        """Test NPUWorker normal initialization"""
        # Setup mock behavior
        self.model_config_mock.enable_sleep_mode = False
        mock_ops.register_dummy_fusion_op.return_value = None
        mock_ascend_config = MagicMock()
        mock_ascend_config.enable_cpu_binding = True
        mock_get_ascend_config.return_value = mock_ascend_config

        # Import and create NPUWorker instance
        from vllm_ascend.worker.worker import NPUWorker

        worker = NPUWorker(
            vllm_config=self.vllm_config_mock,
            local_rank=self.local_rank,
            rank=self.rank,
            distributed_init_method=self.distributed_init_method,
            is_driver_worker=self.is_driver_worker,
        )

        # Verify initialization call order
        mock_adapt_patch.assert_called_once()
        mock_ops.register_dummy_fusion_op.assert_called_once()
        mock_register_atb_extensions.assert_called_once()
        mock_register_ascend_customop.assert_called_once()
        mock_init_ascend_config.assert_called_once_with(self.vllm_config_mock)
        mock_check_ascend_device_type.assert_called_once()

        # Verify cache_dtype setting
        self.assertEqual(worker.cache_dtype, torch.float16)
        # Profiler is lazily initialized - not created during __init__ (RFC #6954)
        mock_profiler_wrapper.assert_not_called()

        # Verify init_cached_hf_modules is not called (trust_remote_code=False)
        mock_init_cached_hf_modules.assert_not_called()

    @patch("vllm_ascend.utils.adapt_patch")
    @patch("vllm_ascend.ops")
    @patch("vllm_ascend.worker.worker._register_atb_extensions")
    @patch("vllm_ascend.worker.worker.register_ascend_customop")
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.init_ascend_config")
    @patch("vllm_ascend.worker.worker.check_ascend_device_type")
    @patch(init_cached_hf_modules_path, create=True)
    @patch("vllm_ascend.worker.worker.TorchNPUProfilerWrapper")
    def test_init_npu_worker_with_trust_remote_code(
        self,
        mock_profiler_wrapper,
        mock_init_cached_hf_modules,
        mock_check_ascend_device_type,
        mock_init_ascend_config,
        mock_get_ascend_config,
        mock_register_ascend_customop,
        mock_register_atb_extensions,
        mock_ops,
        mock_adapt_patch,
    ):
        """Test NPUWorker initialization with trust_remote_code=True"""
        # Set trust_remote_code=True
        self.model_config_mock.trust_remote_code = True
        mock_ops.register_dummy_fusion_op.return_value = None
        mock_ascend_config = MagicMock()
        mock_ascend_config.enable_cpu_binding = True
        mock_get_ascend_config.return_value = mock_ascend_config

        # Create NPUWorker instance
        from vllm_ascend.worker.worker import NPUWorker

        _ = NPUWorker(
            vllm_config=self.vllm_config_mock,
            local_rank=self.local_rank,
            rank=self.rank,
            distributed_init_method=self.distributed_init_method,
            is_driver_worker=self.is_driver_worker,
        )

        # Verify init_cached_hf_modules is called (trust_remote_code=True)
        mock_init_cached_hf_modules.assert_not_called()

    @patch("vllm_ascend.utils.adapt_patch")
    @patch("vllm_ascend.ops")
    @patch("vllm_ascend.worker.worker._register_atb_extensions")
    @patch("vllm_ascend.worker.worker.register_ascend_customop")
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.init_ascend_config")
    @patch("vllm_ascend.worker.worker.check_ascend_device_type")
    @patch(init_cached_hf_modules_path, create=True)
    @patch("vllm_ascend.worker.worker.TorchNPUProfilerWrapper")
    def test_init_npu_worker_with_custom_cache_dtype(
        self,
        mock_profiler_wrapper,
        mock_init_cached_hf_modules,
        mock_check_ascend_device_type,
        mock_init_ascend_config,
        mock_get_ascend_config,
        mock_register_ascend_customop,
        mock_register_atb_extensions,
        mock_ops,
        mock_adapt_patch,
    ):
        """Test NPUWorker initialization with custom cache_dtype"""
        # Set custom cache_dtype
        self.cache_config_mock.cache_dtype = "float32"
        self.model_config_mock.enable_sleep_mode = True
        mock_ops.register_dummy_fusion_op.return_value = None
        mock_ascend_config = MagicMock()
        mock_ascend_config.enable_cpu_binding = True
        mock_get_ascend_config.return_value = mock_ascend_config

        # Create NPUWorker instance
        from vllm_ascend.worker.worker import NPUWorker

        with patch("vllm.utils.torch_utils.STR_DTYPE_TO_TORCH_DTYPE", {"float32": torch.float32}):
            worker = NPUWorker(
                vllm_config=self.vllm_config_mock,
                local_rank=self.local_rank,
                rank=self.rank,
                distributed_init_method=self.distributed_init_method,
                is_driver_worker=self.is_driver_worker,
            )

        # Verify cache_dtype is set to custom value
        self.assertEqual(worker.cache_dtype, torch.float32)

    def test_initialize_cache(self):
        """Test initialize_cache method"""
        from vllm_ascend.worker.worker import NPUWorker

        # Create a simple worker mock
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.cache_config = MagicMock()

            # Test initialize_cache
            worker.initialize_cache(100, 50)

            # Verify parameter setting
            self.assertEqual(worker.cache_config.num_gpu_blocks, 100)
            self.assertEqual(worker.cache_config.num_cpu_blocks, 50)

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

    def test_synchronize_device_waits_for_npu_work(self):
        """The barrier must delegate to the NPU synchronize primitive.

        ``torch.npu`` is swapped out whole rather than patching its nested
        ``synchronize``: on some torch_npu builds ``torch.npu`` resolves to a
        lazily built proxy, so a nested patch never reaches the call site and the
        assertion silently sees zero calls.
        """
        from vllm_ascend.worker.worker import NPUWorker

        calls: list[str] = []
        fake_npu = SimpleNamespace(synchronize=lambda: calls.append("sync"))

        worker = NPUWorker.__new__(NPUWorker)
        with patch.object(torch, "npu", fake_npu, create=True):
            worker.synchronize_device()

        self.assertEqual(calls, ["sync"])

    def test_synchronize_device_is_defined_on_the_npu_worker(self):
        """Ascend must carry the barrier itself on vLLM releases without it.

        vLLM #52914 added ``WorkerBase.synchronize_device``, but ``wake_up`` calls
        the barrier unconditionally while vLLM releases predating #52914 (v0.28.0
        among them) define no ``WorkerBase.synchronize_device``, so the wake path
        cannot be left to inheritance.
        """
        from vllm_ascend.worker.worker import NPUWorker

        self.assertIn("synchronize_device", NPUWorker.__dict__)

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
            patch("vllm_ascend.worker.worker.init_workspace_manager"),
            patch("vllm_ascend.worker.worker.report_usage_stats") as report_usage_stats,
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
        report_usage_stats.assert_not_called()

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

    def test_profile_restart_reuses_existing_profiler(self):
        """[RFC #6954] Restarting profile reuses existing profiler."""
        from vllm_ascend.worker.worker import NPUWorker

        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
        )
        mock_profiler = MagicMock()

        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.profiler_config = profiler_config
            worker.profiler = None
            worker.rank = 0

        with (
            patch("vllm.distributed.utils.get_worker_rank_suffix", return_value="dp0_pp0_tp0_dcp0_ep0_rank0"),
            patch("vllm_ascend.worker.worker.TorchNPUProfilerWrapper", return_value=mock_profiler) as mock_wrapper,
        ):
            worker.profile(is_start=True, profile_prefix="session1")
            mock_wrapper.assert_called_once_with(
                profiler_config,
                "session1_dp0_pp0_tp0_dcp0_ep0_rank0",
            )

            worker.profile(is_start=False)
            worker.profile(is_start=True)  # Restart without new prefix
            # Should NOT create new profiler, just restart existing
            mock_wrapper.assert_called_once()
            self.assertEqual(mock_profiler.start.call_count, 2)
            mock_profiler.stop.assert_called_once()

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

    def test_lora_methods(self):
        """Test LoRA related methods"""
        from vllm_ascend.worker.worker import NPUWorker

        # Create worker mock
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            mock_model_runner = MagicMock()
            worker.model_runner = mock_model_runner

            # Set return values
            mock_model_runner.add_lora.return_value = True
            mock_model_runner.remove_lora.return_value = True
            mock_model_runner.list_loras.return_value = {1, 2, 3}
            mock_model_runner.pin_lora.return_value = True

            # Test each method
            mock_request = MagicMock()
            self.assertTrue(worker.add_lora(mock_request))
            mock_model_runner.add_lora.assert_called_once_with(mock_request)

            self.assertTrue(worker.remove_lora(1))
            mock_model_runner.remove_lora.assert_called_once_with(1)

            self.assertEqual(worker.list_loras(), {1, 2, 3})
            mock_model_runner.list_loras.assert_called_once()

            self.assertTrue(worker.pin_lora(2))
            mock_model_runner.pin_lora.assert_called_once_with(2)

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_get_methods(self, mock_get_ascend_config):
        """Test various get methods"""
        from vllm_ascend.worker.worker import NPUWorker

        # Create worker mock
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.vllm_config = MagicMock(kv_transfer_config=None)
            mock_model_runner = MagicMock()
            worker.model_runner = mock_model_runner

            # Set return values
            mock_model = MagicMock()
            mock_kv_cache_spec = {"test": "spec"}
            mock_pooling_tasks = ["task1", "task2"]
            mock_supported_tasks = ("task1", "task2")

            mock_model_runner.get_model.return_value = mock_model
            mock_model_runner.get_kv_cache_spec.return_value = mock_kv_cache_spec
            mock_model_runner.get_kv_cache_layer_configs.return_value = {
                name: SimpleNamespace(spec=spec) for name, spec in mock_kv_cache_spec.items()
            }
            mock_model_runner.get_supported_pooling_tasks.return_value = mock_pooling_tasks
            mock_model_runner.get_supported_tasks.return_value = mock_supported_tasks

            # Test each get method
            self.assertEqual(worker.get_model(), mock_model)
            self.assertEqual(worker.get_kv_cache_spec(), mock_kv_cache_spec)
            self.assertEqual(worker.get_supported_pooling_tasks(), mock_pooling_tasks)
            self.assertEqual(worker.get_supported_tasks(), mock_supported_tasks)

    def test_execute_dummy_batch(self):
        """Test execute_dummy_batch method"""
        from vllm_ascend.worker.worker import NPUWorker

        # Create worker mock
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.compilation_config = MagicMock()
            worker.compilation_config.cudagraph_mode = MagicMock()
            worker.vllm_config = MagicMock()
            mock_model_runner = MagicMock()
            mock_uniform_decode_query_len = mock_model_runner.uniform_decode_query_len
            mock_model_runner.decode_query_len = mock_uniform_decode_query_len
            worker.model_runner = mock_model_runner

            # Test execute_dummy_batch
            worker.execute_dummy_batch()

            # Verify call
            mock_model_runner._dummy_run.assert_called_once_with(
                mock_uniform_decode_query_len,
                uniform_decode=True,
                skip_gdn_state_update=True,
            )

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

        result = worker.determine_available_memory()

        self.assertEqual(result, 4096)
        worker.model_runner.profile_run.assert_called_once_with(randomize_inputs=False)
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
    @patch("vllm_ascend.worker.worker.logger")
    def test_determine_available_memory_normal_case(
        self,
        mock_logger,
        mock_torch_mem_get_info,
        mock_torch_memory_stats,
        mock_torch_empty_cache,
        mock_torch_reset_peak_memory_stats,
        mock_memory_profiling,
        mock_get_ascend_config,
    ):
        """Test determine_available_memory normal case (no non-torch memory allocation)"""
        from vllm_ascend.worker.worker import NPUWorker

        # Mock memory_profiling context manager
        mock_profile_result = MagicMock()
        mock_profile_result.non_torch_increase = 1000
        mock_profile_result.torch_peak_increase = 2000
        mock_profile_result.weights_memory = 500
        mock_profile_result.before_profile = MagicMock()
        mock_profile_result.before_profile.torch_peak = 0
        mock_profile_result.after_profile = MagicMock()
        mock_profile_result.after_profile.free_memory = 6500

        mock_context = MagicMock()
        mock_context.__enter__ = MagicMock(return_value=mock_profile_result)
        mock_context.__exit__ = MagicMock(return_value=False)
        mock_memory_profiling.return_value = mock_context
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False

        # Mock init_snapshot
        mock_init_snapshot = MagicMock()
        mock_init_snapshot.free_memory = 8000
        mock_init_snapshot.total_memory = 10000

        # Create worker mock
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker._kvpp_cache_allocation_plan = None
            worker.vllm_config = MagicMock(attention_config=AttentionConfig(), kv_transfer_config=None)
            worker.init_snapshot = mock_init_snapshot
            worker.requested_memory = 10000 * 0.8
            worker.model_runner = MagicMock()
            worker.model_runner.get_kv_cache_layer_configs.return_value = {}
            worker.model_runner.model_memory_usage = 500
            worker.cache_config = MagicMock()
            worker.cache_config.gpu_memory_utilization = 0.8
            worker.cache_config.kv_cache_memory_bytes = None
            worker.device = "npu:0"
            worker._apply_kv_offload_decode_memory_constraints = MagicMock(
                wraps=worker._apply_kv_offload_decode_memory_constraints
            )

            # Mock torch.npu.memory_stats for profile_torch_peak
            # profile_torch_peak = memory_stats()["allocated_bytes.all.peak"] = 2000
            mock_torch_memory_stats.return_value = {"allocated_bytes.all.peak": 2000}

            result = worker.determine_available_memory()

            worker.model_runner.profile_run.assert_called_once()

            # non_kv_cache_memory = non_torch_increase(1000) + torch_peak_increase(2000-0) + weights_memory(500) = 3500
            # result = requested_memory(8000) - non_kv_cache_memory(3500) = 4500
            expected_result = int(10000 * 0.8 - 3500)
            self.assertEqual(result, expected_result)
            worker._apply_kv_offload_decode_memory_constraints.assert_called_once_with(expected_result)

    @patch("vllm_ascend.worker.worker.maybe_apply_startup_plan")
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.memory_profiling")
    def test_determine_available_memory_applies_startup_plan_before_fast_path(
        self,
        mock_memory_profiling,
        mock_get_ascend_config,
        mock_apply_startup_plan,
    ):
        """A startup-plan hit must select the existing KV-cache fast path."""
        from vllm_ascend.worker.worker import NPUWorker

        planned_kv_cache_memory = 4 << 30
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False

        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker._kvpp_cache_allocation_plan = None
            worker.vllm_config = MagicMock(attention_config=AttentionConfig(), kv_transfer_config=None)
            worker.cache_config = MagicMock()
            worker.cache_config.kv_cache_memory_bytes = None
            worker.init_snapshot = MagicMock(free_memory=8 << 30)
            worker.model_runner = MagicMock()
            worker.model_runner.get_kv_cache_layer_configs.return_value = {}

            def apply_plan(target_worker):
                target_worker.cache_config.kv_cache_memory_bytes = planned_kv_cache_memory

            mock_apply_startup_plan.side_effect = apply_plan

            result = worker.determine_available_memory()

            mock_apply_startup_plan.assert_called_once_with(worker)
            mock_memory_profiling.assert_not_called()
            worker.model_runner.profile_run.assert_called_once()
            self.assertEqual(result, planned_kv_cache_memory)

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.memory_profiling")
    @patch("vllm_ascend.worker.worker.torch.npu.reset_peak_memory_stats")
    @patch("vllm_ascend.worker.worker.torch.npu.empty_cache")
    @patch("vllm_ascend.worker.worker.torch.npu.memory_stats")
    @patch("vllm_ascend.worker.worker.torch.npu.mem_get_info")
    def test_determine_available_memory_with_non_torch_allocations(
        self,
        mock_torch_mem_get_info,
        mock_torch_memory_stats,
        mock_torch_empty_cache,
        mock_torch_reset_peak_memory_stats,
        mock_memory_profiling,
        mock_get_ascend_config,
    ):
        """Test determine_available_memory with significant non-torch memory allocation"""
        from vllm_ascend.worker.worker import NPUWorker

        # Mock memory_profiling context manager with large non-torch allocation
        mock_profile_result = MagicMock()
        mock_profile_result.non_torch_increase = 4000
        mock_profile_result.torch_peak_increase = 1500
        mock_profile_result.weights_memory = 500
        mock_profile_result.before_profile = MagicMock()
        mock_profile_result.before_profile.torch_peak = 0
        mock_profile_result.after_profile = MagicMock()
        mock_profile_result.after_profile.free_memory = 4000

        mock_context = MagicMock()
        mock_context.__enter__ = MagicMock(return_value=mock_profile_result)
        mock_context.__exit__ = MagicMock(return_value=False)
        mock_memory_profiling.return_value = mock_context
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False

        # Mock init_snapshot
        mock_init_snapshot = MagicMock()
        mock_init_snapshot.free_memory = 8500
        mock_init_snapshot.total_memory = 10000

        # Create worker mock
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker._kvpp_cache_allocation_plan = None
            worker.vllm_config = MagicMock(attention_config=AttentionConfig(), kv_transfer_config=None)
            worker.init_snapshot = mock_init_snapshot
            worker.requested_memory = 10000 * 0.9
            worker.model_runner = MagicMock()
            worker.model_runner.get_kv_cache_layer_configs.return_value = {}
            worker.model_runner.model_memory_usage = 500
            worker.cache_config = MagicMock()
            worker.cache_config.gpu_memory_utilization = 0.9
            worker.cache_config.kv_cache_memory_bytes = None
            worker.device = "npu:0"

            mock_torch_memory_stats.return_value = {"allocated_bytes.all.peak": 1500}

            result = worker.determine_available_memory()

            # non_kv_cache_memory = non_torch_increase(4000) + torch_peak_increase(1500-0) + weights_memory(500) = 6000
            # result = requested_memory(9000) - non_kv_cache_memory(6000) = 3000
            expected_result = int(10000 * 0.9 - 6000)
            self.assertEqual(result, expected_result)

    @patch("vllm_ascend.worker.worker.memory_profiling")
    @patch("torch.npu.mem_get_info")
    @patch("torch.npu.reset_peak_memory_stats")
    @patch("torch.npu.empty_cache")
    def test_determine_available_memory_memory_profiling_error(
        self, mock_torch_empty_cache, mock_torch_reset_peak_memory_stats, mock_torch_mem_get_info, mock_memory_profiling
    ):
        """Test determine_available_memory throws exception on memory profiling error"""
        from vllm_ascend.worker.worker import NPUWorker

        # Mock memory_profiling where free memory after profile > init free memory (error case)
        mock_profile_result = MagicMock()
        mock_profile_result.non_kv_cache_memory = 2000
        mock_profile_result.after_profile = MagicMock()
        mock_profile_result.after_profile.free_memory = 9000  # More free than init!
        mock_profile_result.non_torch_increase = 0
        mock_profile_result.torch_peak_increase = 0
        mock_profile_result.weights_memory = 0

        mock_context = MagicMock()
        mock_context.__enter__ = MagicMock(return_value=mock_profile_result)
        mock_context.__exit__ = MagicMock(return_value=False)
        mock_memory_profiling.return_value = mock_context

        mock_init_snapshot = MagicMock()
        mock_init_snapshot.free_memory = 8500  # Less than after_profile free (9000)
        mock_init_snapshot.total_memory = 10000

        # Create worker mock
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker._kvpp_cache_allocation_plan = None
            worker.init_snapshot = mock_init_snapshot
            worker.requested_memory = 10000 * 0.8
            worker.model_runner = MagicMock()
            worker.vllm_config = MagicMock(attention_config=AttentionConfig(), kv_transfer_config=None)
            worker.cache_config = MagicMock()
            worker.cache_config.gpu_memory_utilization = 0.8
            worker.cache_config.kv_cache_memory_bytes = None
            worker.device = "npu:0"

            # Test should throw assertion error
            with self.assertRaises(AssertionError) as cm:
                worker.determine_available_memory()

            self.assertIn("Error in memory profiling", str(cm.exception))

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.memory_profiling")
    @patch("vllm_ascend.worker.worker.torch.npu.reset_peak_memory_stats")
    @patch("vllm_ascend.worker.worker.torch.npu.empty_cache")
    @patch("vllm_ascend.worker.worker.torch.npu.memory_stats")
    @patch("vllm_ascend.worker.worker.torch.npu.mem_get_info")
    def test_determine_available_memory_negative_result(
        self,
        mock_torch_mem_get_info,
        mock_torch_memory_stats,
        mock_torch_empty_cache,
        mock_torch_reset_peak_memory_stats,
        mock_memory_profiling,
        mock_get_ascend_config,
    ):
        """Test determine_available_memory returns 0 when result is negative"""
        from vllm_ascend.worker.worker import NPUWorker

        # Mock memory_profiling where non_kv_cache_memory > requested_memory
        mock_profile_result = MagicMock()
        mock_profile_result.non_torch_increase = 1000
        mock_profile_result.torch_peak_increase = 9000
        mock_profile_result.weights_memory = 500
        mock_profile_result.before_profile = MagicMock()
        mock_profile_result.before_profile.torch_peak = 0
        mock_profile_result.after_profile = MagicMock()
        mock_profile_result.after_profile.free_memory = 2000

        mock_context = MagicMock()
        mock_context.__enter__ = MagicMock(return_value=mock_profile_result)
        mock_context.__exit__ = MagicMock(return_value=False)
        mock_memory_profiling.return_value = mock_context
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False

        # Mock init_snapshot
        mock_init_snapshot = MagicMock()
        mock_init_snapshot.free_memory = 8500
        mock_init_snapshot.total_memory = 10000

        # Create worker mock
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker._kvpp_cache_allocation_plan = None
            worker.vllm_config = MagicMock(attention_config=AttentionConfig(), kv_transfer_config=None)
            worker.init_snapshot = mock_init_snapshot
            worker.requested_memory = 10000 * 0.8
            worker.model_runner = MagicMock()
            worker.model_runner.get_kv_cache_layer_configs.return_value = {}
            worker.model_runner.model_memory_usage = 500
            worker.cache_config = MagicMock()
            worker.cache_config.gpu_memory_utilization = 0.8
            worker.cache_config.kv_cache_memory_bytes = None
            worker.device = "npu:0"

            mock_torch_memory_stats.return_value = {"allocated_bytes.all.peak": 9000}

            result = worker.determine_available_memory()

            # non_kv_cache_memory = 1000 + 9000 + 500 = 10500
            # available = requested(8000) - non_kv_cache(10500) = -2500
            # upstream no longer clamps to 0, returns int(negative)
            self.assertEqual(result, int(8000 - 10500))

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
            mock_allocator.use_memory_pool.return_value = mock_context
            mock_allocator_class.get_instance.return_value = mock_allocator

            # Test load_model
            worker.load_model()

            # Verify calls
            mock_allocator_class.get_instance.assert_called_once()
            mock_allocator.get_current_usage.assert_called_once()
            mock_allocator.use_memory_pool.assert_called_once_with(tag="weights")
            worker.model_runner.load_model.assert_called_once()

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

    @patch("vllm_ascend.worker.worker.CaMemAllocator")
    def test_load_model_sleep_mode_assertion_error(self, mock_allocator_class):
        """Test load_model method - assertion error in sleep mode"""
        from vllm_ascend.worker.worker import NPUWorker

        # Create worker mock
        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.vllm_config = MagicMock()
            worker.vllm_config.model_config = MagicMock()
            worker.vllm_config.model_config.enable_sleep_mode = True

            # Setup allocator mock - current usage is not 0
            mock_allocator = MagicMock()
            mock_allocator.get_current_usage.return_value = 100  # Non-zero value
            mock_allocator_class.get_instance.return_value = mock_allocator

            # Test should throw assertion error
            with self.assertRaises(AssertionError) as cm:
                worker.load_model()

            self.assertIn("Sleep mode can only be", str(cm.exception))

    @patch("vllm_ascend.worker.worker.set_random_seed")
    @patch("vllm_ascend.worker.worker.get_current_hardware_profile")
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.logger")
    @patch("vllm_ascend.worker.worker.NPUWorker._warm_up_atb")
    def test_compile_or_warm_up_model_with_eager_mode(
        self,
        mock_warm_up_atb,
        mock_logger,
        mock_get_ascend_config,
        mock_get_ascend_device_type,
        mock_set_random_seed,
    ):
        """Test compile_or_warm_up_model method - eager mode"""
        mock_ascend_config = MagicMock()
        mock_ascend_config.ascend_compilation_config = MagicMock()
        mock_ascend_config.ascend_compilation_config.enable_npugraph_ex = False
        mock_ascend_config.enable_cpu_binding = False
        mock_get_ascend_config.return_value = mock_ascend_config
        mock_get_ascend_device_type.return_value = get_hardware_profile(AscendDeviceType.A2)
        from vllm_ascend.worker.worker import NPUWorker

        # Create worker mock
        with (
            patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
            patch.object(kw_module, "kernel_warmup") as mock_kernel_warmup,
        ):
            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.vllm_config = MagicMock(attention_config=AttentionConfig())
            worker.model_config = MagicMock()
            worker.model_config.enforce_eager = True
            worker.model_config.seed = 12345
            worker.cache_config = MagicMock()
            worker.cache_config.kv_cache_memory_bytes = 1024

            # Setup compilation config
            worker.vllm_config.compilation_config = MagicMock()
            worker.vllm_config.compilation_config.compile_sizes = [1, 4, 8, 16]
            worker.vllm_config.compilation_config.cudagraph_capture_sizes = [4, 8]

            # Test compile_or_warm_up_model
            worker.compile_or_warm_up_model()

            # Verify _dummy_run call count and order (by size descending)
            expected_calls = [
                unittest.mock.call(16),
                unittest.mock.call(8),
                unittest.mock.call(4),
                unittest.mock.call(1),
            ]
            worker.model_runner._dummy_run.assert_has_calls(expected_calls)

            # Should not call capture_model in eager mode
            worker.model_runner.capture_model.assert_not_called()

            # Verify log output
            self.assertEqual(mock_logger.info.call_count, 4)

            # Verify atb warm up
            mock_warm_up_atb.assert_called_once()
            mock_kernel_warmup.assert_called_once_with(worker)

    @patch("vllm_ascend.worker.worker.set_random_seed")
    @patch("vllm_ascend.worker.worker.get_current_hardware_profile")
    @patch("vllm_ascend.worker.worker.CUDAGraphMode")
    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.logger")
    @patch("vllm_ascend.worker.worker.NPUWorker._warm_up_atb")
    def test_compile_or_warm_up_model_with_graph_capture(
        self,
        mock_warm_up_atb,
        mock_logger,
        mock_get_ascend_config,
        mock_cudagraph_mode,
        mock_get_ascend_device_type,
        mock_set_random_seed,
    ):
        """Test compile_or_warm_up_model method - with graph capture enabled"""
        mock_ascend_config = MagicMock()
        mock_ascend_config.ascend_compilation_config = MagicMock()
        mock_ascend_config.ascend_compilation_config.enable_npugraph_ex = False
        mock_ascend_config.enable_cpu_binding = False
        mock_get_ascend_config.return_value = mock_ascend_config
        mock_get_ascend_device_type.return_value = get_hardware_profile(AscendDeviceType.A2)
        mock_cudagraph_mode.NONE = mock_cudagraph_mode.NONE
        from vllm_ascend.worker.worker import NPUWorker

        # Create worker mock
        with (
            patch.object(NPUWorker, "__init__", lambda x, **kwargs: None),
            patch.object(kw_module, "kernel_warmup") as mock_kernel_warmup,
        ):
            worker = NPUWorker()
            worker.model_runner = MagicMock()
            worker.vllm_config = MagicMock(attention_config=AttentionConfig())
            worker.model_config = MagicMock()
            worker.model_config.enforce_eager = False  # Enable graph capture
            worker.model_config.seed = 67890
            worker.cache_config = MagicMock()
            worker.cache_config.kv_cache_memory_bytes = 1024

            # Setup compilation config
            worker.vllm_config.compilation_config = MagicMock()
            worker.vllm_config.compilation_config.compile_sizes = [1, 4, 8, 16]
            worker.vllm_config.compilation_config.cudagraph_capture_sizes = [4, 8]
            worker.vllm_config.compilation_config.cudagraph_mode = mock_cudagraph_mode.FULL
            worker.vllm_config.compilation_config.get_compile_ranges.return_value = []

            # Test compile_or_warm_up_model
            worker.compile_or_warm_up_model()

            # Verify only call _dummy_run for sizes not in cudagraph_capture_sizes
            expected_calls = [unittest.mock.call(16), unittest.mock.call(1)]
            worker.model_runner._dummy_run.assert_has_calls(expected_calls)

            # Should call capture_model in non-eager mode
            worker.model_runner.capture_model.assert_called_once()

            # Verify atb warm up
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
            patch("vllm_ascend.worker.worker.maybe_save_startup_plan") as mock_save_startup_plan,
            patch("vllm_ascend.worker.worker.get_ascend_config") as mock_get_ascend_config,
            patch("vllm_ascend.worker.worker.get_current_hardware_profile") as mock_get_hardware_profile,
            patch("vllm_ascend.worker.worker.NPUWorker._warm_up_atb"),
            patch("vllm_ascend.worker.worker.set_random_seed"),
            patch("vllm_ascend.worker.worker.torch.npu.memory_reserved", return_value=0),
            patch("vllm_ascend.worker.worker.torch.npu.memory_allocated", return_value=0),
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
            mock_context = MagicMock()
            mock_allocator.use_memory_pool.return_value = mock_context
            mock_allocator_class.get_instance.return_value = mock_allocator

            # Create mock kv_cache_config
            mock_kv_cache_config = MagicMock()
            mock_kv_cache_config.needs_kv_cache_zeroing = False

            # Test initialize_from_config
            worker.cache_config = worker.vllm_config.cache_config
            worker.initialize_from_config(mock_kv_cache_config)

            # Verify the kv_cache pool is created but not entered by the worker.
            # Model runners enter it only around backing cache allocation.
            mock_allocator_class.get_instance.assert_called_once()
            mock_allocator.use_memory_pool.assert_called_once_with(tag="kv_cache")
            mock_context.__enter__.assert_not_called()
            mock_context.__exit__.assert_not_called()
            worker.model_runner.initialize_kv_cache.assert_called_once_with(
                mock_kv_cache_config,
                kv_cache_allocation_context=mock_context,
            )

    def test_acl_graph_sleep_wakeup_manager_sleep_resets_acl_graph_state(self):
        from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager

        model_runner = MagicMock()
        model_runner.use_aclgraph = True
        graph_manager = MagicMock()
        graph_manager.graphs = MagicMock()
        graph_manager.pool = None
        model_runner.cudagraph_manager = graph_manager
        saver = AclGraphSleepWakeupManager(MagicMock(), lambda: model_runner)
        with (
            patch(
                "vllm_ascend.device_allocator.sleep_mem_optimized.AclGraphSleepWakeupManager"
                ".clear_all_attention_workspaces"
            ) as mock_clear,
            patch(
                "vllm_ascend.device_allocator.sleep_mem_optimized.AclGraphSleepWakeupManager.reset_all_graph_params"
            ) as mock_reset,
        ):
            saver.sleep()
        mock_clear.assert_called_once()
        mock_reset.assert_called_once()
        graph_manager.graphs.clear.assert_called_once()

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

    def test_update_config(self):
        """Test update_config delegates to model_runner.update_config"""
        from vllm_ascend.worker.worker import NPUWorker

        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.model_runner = MagicMock()

            overrides = {"load_config": {"load_format": "dummy"}}
            worker.update_config(overrides)

            worker.model_runner.update_config.assert_called_once_with(overrides)

    def test_reload_weights(self):
        """Test reload_weights delegates to model_runner.reload_weights"""
        from vllm_ascend.worker.worker import NPUWorker

        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()
            worker.model_runner = MagicMock()

            worker.reload_weights(weights_path="/tmp/weights", is_checkpoint_format=True)

            worker.model_runner.reload_weights.assert_called_once_with(
                weights_path="/tmp/weights", is_checkpoint_format=True
            )


class TestNPUWorkerWeightUpdate(TestBase):
    def _make_worker(self, engine=None):
        from vllm_ascend.worker.worker import NPUWorker

        worker = object.__new__(NPUWorker)
        worker.weight_transfer_engine = engine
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
        # The inherited finish hook refreshes the model runner after the base
        # weights land: the release install resets LoRA state, vLLM main
        # notifies the runner that the target weights were replaced.
        if vllm_version_is("0.34.0"):
            return worker.model_runner.reset_lora_state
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

    def test_init_weight_transfer_engine_dispatches_to_engine(self):
        engine = MagicMock()
        engine.parse_init_info.return_value = "typed_init"
        worker = self._make_worker(engine=engine)

        init_info = {"master_address": "127.0.0.1", "master_port": 12345}
        worker.init_weight_transfer_engine(init_info)

        engine.parse_init_info.assert_called_once_with(init_info)
        engine.init_transfer_engine.assert_called_once_with("typed_init")

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_start_weight_update_dispatches_to_engine(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.weight_nz_mode = 0
        engine = MagicMock()
        worker = self._make_worker(engine=engine)

        worker.start_weight_update()

        engine.start_weight_update.assert_called_once_with()
        self.assertTrue(worker._weight_update_active)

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
        from vllm.v1.worker import gpu_worker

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
                if not vllm_version_is("0.34.0") or (mode == "direct" and hasattr(gpu_worker, "direct_reload_enabled")):
                    self.assertFalse(worker._weight_update_active)
                    self.assertTrue(worker.has_incomplete_weight_update())
                    worker.start_weight_update()
                else:
                    self.assertTrue(worker._weight_update_active)
                worker.finish_weight_update()
                self.assertFalse(worker._weight_update_active)
                refresh.assert_called_once_with()

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_direct_checkpoint_hooks_span_multiple_chunks(self, mock_config):
        mock_config.return_value.weight_nz_mode = 0
        engine = MagicMock()
        worker = self._make_worker(engine)
        model = worker.model_runner.get_model.return_value
        events = []
        engine.start_weight_update.side_effect = lambda: events.append("start")
        model.begin_checkpoint_weight_update.side_effect = lambda: events.append("begin")
        engine.update_weights.side_effect = lambda _: events.append("chunk")
        model.validate_checkpoint_weight_update.side_effect = lambda: events.append("validate")
        engine.finish_weight_update.side_effect = lambda: events.append("finish")
        with patch.dict("os.environ", VLLM_RELOAD_MODE="direct"):
            worker.start_weight_update()
            worker.update_weights({"chunk": 1})
            worker.update_weights({"chunk": 2})
            worker.finish_weight_update()
        self.assertEqual(events, ["start", "begin", "chunk", "chunk", "validate", "finish"])
        self._model_refresh_hook(worker).assert_called_once_with()

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_direct_checkpoint_failure_allows_full_repair(self, mock_config):
        mock_config.return_value.weight_nz_mode = 0
        engine = MagicMock()
        worker = self._make_worker(engine)
        model = worker.model_runner.get_model.return_value
        model.validate_checkpoint_weight_update.side_effect = [ValueError("missing index_z"), None]
        with patch.dict("os.environ", VLLM_RELOAD_MODE="direct"):
            worker.start_weight_update()
            with self.assertRaisesRegex(ValueError, "missing index_z"):
                worker.finish_weight_update()
            engine.finish_weight_update.assert_not_called()
            self._model_refresh_hook(worker).assert_not_called()
            self.assertFalse(worker._weight_update_active)
            self.assertTrue(worker.has_incomplete_weight_update())
            engine.reset_weight_update_target.assert_called_once_with()
            worker.start_weight_update()
            worker.update_weights({"repair": True})
            worker.finish_weight_update()
        self.assertEqual(model.begin_checkpoint_weight_update.call_count, 2)
        self.assertFalse(worker.has_incomplete_weight_update())
        engine.finish_weight_update.assert_called_once_with()

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_direct_checkpoint_begin_failure_ends_session(self, mock_config):
        mock_config.return_value.weight_nz_mode = 0
        engine = MagicMock()
        worker = self._make_worker(engine)
        model = worker.model_runner.get_model.return_value
        model.begin_checkpoint_weight_update.side_effect = [ValueError("reset failed"), None]
        with patch.dict("os.environ", VLLM_RELOAD_MODE="direct"):
            with self.assertRaisesRegex(ValueError, "reset failed"):
                worker.start_weight_update()
            self.assertFalse(worker._weight_update_active)
            engine.reset_weight_update_target.assert_called_once_with()
            self.assertTrue(worker.has_incomplete_weight_update())
            worker.start_weight_update()
            worker.finish_weight_update()
        self.assertFalse(worker.has_incomplete_weight_update())

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_direct_checkpoint_reentry_does_not_reset_shards(self, mock_config):
        mock_config.return_value.weight_nz_mode = 0
        worker = self._make_worker(MagicMock())
        model = worker.model_runner.get_model.return_value
        with patch.dict("os.environ", VLLM_RELOAD_MODE="direct"):
            worker.start_weight_update()
            with self.assertRaisesRegex(RuntimeError, "already active"):
                worker.start_weight_update()
            model.begin_checkpoint_weight_update.assert_called_once_with()
            worker.finish_weight_update()

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_layerwise_update_does_not_invoke_checkpoint_hooks(self, mock_config):
        mock_config.return_value.weight_nz_mode = 0
        worker = self._make_worker(MagicMock())
        model = worker.model_runner.get_model.return_value
        with patch.dict("os.environ", VLLM_RELOAD_MODE="layerwise"):
            worker.start_weight_update()
            worker.finish_weight_update()
        model.begin_checkpoint_weight_update.assert_not_called()
        model.validate_checkpoint_weight_update.assert_not_called()

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_draft_update_does_not_invoke_target_checkpoint_hooks(self, mock_config):
        mock_config.return_value.weight_nz_mode = 0
        worker = self._make_worker(MagicMock())
        model = worker.model_runner.get_model.return_value
        with (
            patch.dict("os.environ", VLLM_RELOAD_MODE="direct"),
            patch("vllm_ascend.worker.worker.GPUWorker._start_weight_update") as start,
            patch("vllm_ascend.worker.worker.GPUWorker.finish_weight_update") as finish,
        ):
            worker._start_weight_update(is_draft=True)
            worker._weight_update_active = True
            worker._weight_update_is_draft = True
            worker.finish_weight_update()
        start.assert_called_once_with(is_draft=True)
        finish.assert_called_once_with()
        model.begin_checkpoint_weight_update.assert_not_called()
        model.validate_checkpoint_weight_update.assert_not_called()

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    def test_direct_update_without_model_hooks_keeps_inherited_behavior(self, mock_config):
        mock_config.return_value.weight_nz_mode = 0
        engine = MagicMock()
        worker = self._make_worker(engine)
        worker.model_runner.get_model.return_value = torch.nn.Linear(2, 2)
        with patch.dict("os.environ", VLLM_RELOAD_MODE="direct"):
            worker.start_weight_update()
            worker.update_weights({"chunk": 1})
            worker.finish_weight_update()
        engine.start_weight_update.assert_called_once_with()
        engine.update_weights.assert_called_once_with({"chunk": 1})
        engine.finish_weight_update.assert_called_once_with()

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
    def test_complete_spec_and_logical_planner_budget(self):
        from tests.ut.kvpp_utils import layer_name, make_kvpp_config, make_kvpp_specs
        from vllm_ascend.worker import worker as worker_module

        specs = make_kvpp_specs()
        worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
        worker.vllm_config = make_kvpp_config()
        worker.model_runner = SimpleNamespace(
            get_kv_cache_spec=lambda: specs,
            get_kv_cache_layer_configs=lambda: make_layer_cache_configs(specs),
            speculator=SimpleNamespace(draft_attn_layer_names={layer_name(17)}),
        )
        worker._kvpp_cache_allocation_plan = None
        ascend_config = SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False))
        with (
            patch.object(worker_module, "get_tp_group", return_value=SimpleNamespace(rank_in_group=1)),
            patch.object(worker_module, "get_pp_group", return_value=SimpleNamespace(is_last_rank=True)),
            patch.object(worker_module, "get_pcp_group", return_value=SimpleNamespace(rank_in_group=0)),
            patch.object(worker_module, "get_ascend_config", return_value=ascend_config),
        ):
            self.assertEqual(worker.get_kv_cache_spec(), specs)
        plan = worker._kvpp_cache_allocation_plan
        assert plan is not None
        self.assertEqual(plan.logical_cache_spec, specs)
        for available, expected in ((1175, 952), (1176, 1428)):
            with self.subTest(available=available):
                self.assertEqual(worker._apply_kvpp_memory_budget(available), expected)
                self.assertEqual(worker.available_kv_cache_memory_bytes, available)
        worker._kvpp_cache_allocation_plan = None
        self.assertEqual(worker._apply_kvpp_memory_budget(1176), 1176)
        self.assertEqual(worker.available_kv_cache_memory_bytes, 1176)

    def test_allocation_plan_uses_pcp_tp_kvpp_rank(self):
        from tests.ut.kvpp_utils import layer_name, make_kvpp_config, make_kvpp_specs
        from vllm_ascend.worker import worker as worker_module

        specs = make_kvpp_specs()
        worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
        worker.vllm_config = make_kvpp_config(tp=2, pcp=2)
        worker.model_runner = SimpleNamespace(
            get_kv_cache_spec=lambda: specs,
            get_kv_cache_layer_configs=lambda: make_layer_cache_configs(specs),
            speculator=SimpleNamespace(draft_attn_layer_names={layer_name(17)}),
        )
        worker._kvpp_cache_allocation_plan = None
        ascend_config = SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False))
        allocation_plan = MagicMock()
        with (
            patch.object(worker_module, "get_tp_group", return_value=SimpleNamespace(rank_in_group=0)),
            patch.object(worker_module, "get_pp_group", return_value=SimpleNamespace(is_last_rank=True)),
            patch.object(worker_module, "get_pcp_group", return_value=SimpleNamespace(rank_in_group=1)),
            patch.object(worker_module, "get_ascend_config", return_value=ascend_config),
            patch.object(
                worker_module, "create_kvpp_cache_allocation_plan", return_value=allocation_plan
            ) as create_plan,
        ):
            self.assertEqual(worker.get_kv_cache_spec(), specs)

        create_plan.assert_called_once_with(worker.vllm_config, specs, 2)
        self.assertIs(worker._kvpp_cache_allocation_plan, allocation_plan)
