import gc
import weakref
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import torch
from vllm.config.attention import HiSparseConfig
from vllm_ascend.hisparse.avsg import runner
from vllm_ascend.hisparse.avsg import worker

class TestLifecycle(unittest.TestCase):
    def test_unpatched_core_selects_native_hisparse(self):
        from vllm_ascend.attention import sfa_v1
        from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl, AscendHiSparseMetadataBuilder

        cfg = NS(attention_config=NS(hisparse_config=NS()))
        with patch.object(sfa_v1, "get_current_vllm_config", return_value=cfg):
            self.assertIs(sfa_v1.AscendSFABackend.get_builder_cls(), AscendHiSparseMetadataBuilder)
            self.assertIs(sfa_v1.AscendSFABackend.get_impl_cls(), AscendHiSparseImpl)

    def test_opt_in(self):
        self.assertFalse(HiSparseConfig().enable_avsg)
        self.assertTrue(HiSparseConfig(enable_avsg=True).enable_avsg)

    def test_selected_implementation(self):
        from vllm_ascend.attention import sfa_v1
        from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl, AscendHiSparseMetadataBuilder
        from vllm_ascend.hisparse.avsg.attention import AVSGImpl
        from vllm_ascend.attention.sfa_hisparse import SparseRowMetadataBuilder
        cfg=NS(attention_config=NS(hisparse_config=HiSparseConfig()))
        with patch.object(sfa_v1, "get_current_vllm_config", return_value=cfg):
            self.assertIs(sfa_v1.AscendSFABackend.get_impl_cls(), AscendHiSparseImpl)
            self.assertIs(sfa_v1.AscendSFABackend.get_builder_cls(), AscendHiSparseMetadataBuilder)
            cfg.attention_config.hisparse_config = HiSparseConfig(enable_avsg=True)
            self.assertIs(sfa_v1.AscendSFABackend.get_impl_cls(), AVSGImpl)
            self.assertIs(sfa_v1.AscendSFABackend.get_builder_cls(), SparseRowMetadataBuilder)
            self.assertIs(AVSGImpl.forward,sfa_v1.AscendSFAImpl.forward)

    def test_native_registration_keeps_the_live_pool_on_duplicate(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as core
        from vllm.v1.kv_cache_interface import HiSparseHotSpec

        pool = NS(shared_region=None, pinned=[])
        runtime = NS(host_pool=pool, hot_backing=torch.empty(1))
        handle = Mock(runtime=runtime)
        context = {"x": NS(hisparse_cache=handle)}
        group = NS(kv_cache_spec=Mock(spec=HiSparseHotSpec),
                   layer_names=["x" + core.HISPARSE_HOT_SUFFIX])
        cfg = NS(compilation_config=NS(static_forward_context=context), scheduler_config=NS(max_num_seqs=1))
        with patch.object(core, "get_hisparse_backend"), patch.object(core, "release_pinned_state") as release, \
                patch.object(core, "drop_hisparse_host_pool") as drop:
            w = core.HiSparseConnectorWorker(cfg, NS(kv_cache_groups=[group], hisparse_host_num_blocks=1))
            w._initialized = True
            with self.assertRaisesRegex(RuntimeError, "already initialized"):
                w.register_kv_caches({})
            release.assert_not_called()
            handle.unbind_cache.assert_not_called()
            drop.assert_not_called()

            # Ascend temporarily passes None to native DMA setup on a shared pool.
            w._initialized = False
            original_region = pool.shared_region = object()

            def fail_setup(*args, **kwargs):
                w.shared_host_region = None
                raise ValueError("DMA setup")

            with patch.object(core, "get_tensor_model_parallel_rank", return_value=0), \
                    patch.object(w, "initialize", side_effect=fail_setup):
                with self.assertRaisesRegex(ValueError, "DMA setup"):
                    w.register_kv_caches({})
            release.assert_called_once_with(pool.pinned, original_region)
            handle.unbind_cache.assert_called_once_with()
            drop.assert_called_once_with(cfg)
            self.assertFalse(w._initialized)

    def test_retry_and_rebuild(self):
        cfg = NS(parallel_config=NS(tensor_parallel_size=1), speculative_config=None,
                 scheduler_config=NS(max_num_seqs=1), model_config=NS(enforce_eager=True))
        cfg.cache_config=NS(block_size=2)
        cfg.compilation_config = NS(static_forward_context={})
        impl = NS(enable_sparse_sfa_c8=True, preprocess_type=runner.PreprocessType.PROLOG_V3,
                  pcp_enabled=False, topk=4)
        h = runner.DirectLayer(object(), True, 1, 8, 4, torch.int8, torch.device("cpu"), 2)
        layer = NS(impl=impl)
        impl.avsg_layer = h
        def bind():
            h.hot = torch.empty(5, 2, 4, dtype=torch.int8)
            h.hot_block_table = torch.arange(1, 5, dtype=torch.int32).view(1, 4)
            h.bind_source_cache(torch.empty(4, 2, 4, dtype=torch.int8), registered_host_pool=None)
            h.host_pool=NS(shared_region=None,pinned=[],fixed_hot_bindings={"x": (layer,h)})
            h.avsg_host_rows=torch.zeros(8,4,dtype=torch.int8)
            h.source_block_table=torch.zeros(1,4,dtype=torch.int32)
            h.request_state_indices=torch.zeros(1,dtype=torch.int32)
        kv=NS(host_group_ids=[0],kv_cache_groups=[NS(layer_names=["x"])],hisparse_host_num_blocks=4)
        with patch.object(worker, "get_hisparse_host_pool", side_effect=lambda *_: h.host_pool), patch("vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker.get_hisparse_backend"), patch("vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker.release_pinned_state") as release, patch("vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker.drop_hisparse_host_pool"), patch.object(torch.accelerator,"synchronize"), patch.object(runner,"max_decode_query_len",return_value=4):
            w=worker.AVSGConnectorWorker(cfg,kv)
            bind()
            impl.topk=0
            with self.assertRaisesRegex(ValueError,"Host/TopK"):
                w.register_kv_caches({})
            self.assertFalse(w._initialized)
            self.assertEqual(release.call_count,1)
            impl.topk=2
            bind()
            w.register_kv_caches({})
            self.assertEqual(h.host_pool.fixed_hot_bindings, {})
            hot=weakref.ref(h.hot)
            runtime_ref=weakref.ref(h.runtime)
            h.binding=NS(hot=h.hot)
            release.side_effect=lambda *args: self.assertIsNone(h.binding)
            w.shutdown()
            w.shutdown()
            gc.collect()
            self.assertIsNone(hot())
            self.assertIsNone(runtime_ref())
            self.assertEqual(release.call_count,2)
            bind()
            w.register_kv_caches({})
            self.assertIsNone(h.binding)
            self.assertEqual(h.runtime.groups,{})
            w.shutdown()
if __name__=="__main__":
    unittest.main()
