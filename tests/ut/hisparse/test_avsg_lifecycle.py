import gc
import weakref
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from vllm.config.attention import HiSparseConfig
from vllm_ascend.hisparse.avsg import runner
from vllm_ascend.hisparse.avsg import worker

class TestLifecycle(unittest.TestCase):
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

    def test_retry_and_rebuild(self):
        cfg = NS(parallel_config=NS(tensor_parallel_size=1), speculative_config=None,
                 scheduler_config=NS(max_num_seqs=1), model_config=NS(enforce_eager=True))
        cfg.cache_config=NS(block_size=2)
        cfg.compilation_config = NS(static_forward_context={})
        impl = NS(enable_sparse_sfa_c8=True, preprocess_type=runner.PreprocessType.PROLOG_V3,
                  pcp_enabled=False, topk=4)
        h = runner.DirectLayer(object(), True, 1, 8, 4, torch.int8, torch.device("cpu"))
        cfg.compilation_config.static_forward_context["x"] = NS(impl=impl)
        impl.avsg_layer = h
        def bind():
            if not hasattr(impl,"avsg_hot"):
                impl.avsg_hot = runner.allocate_hot(1,8,2,4,torch.int8,"cpu")
            h.host_pool=NS(shared_region=None,pinned=[])
            h.avsg_host_rows=torch.zeros(8,4,dtype=torch.int8)
            h.source_block_table=torch.zeros(1,4,dtype=torch.int32)
            h.request_state_indices=torch.zeros(1,dtype=torch.int32)
        kv=NS(host_group_ids=[0],kv_cache_groups=[NS(layer_names=["x"])],hisparse_host_num_blocks=4)
        with patch.object(worker,"get_hisparse_backend"), patch.object(worker,"get_tensor_model_parallel_rank",return_value=0), patch.object(worker,"release_pinned_state") as release, patch.object(worker,"drop_hisparse_host_pool"), patch.object(torch.accelerator,"synchronize"), patch.object(runner,"max_decode_query_len",return_value=4):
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
            hot=weakref.ref(impl.avsg_hot)
            h.runtime.layers[h]=NS(hot=impl.avsg_hot)
            w.shutdown()
            w.shutdown()
            gc.collect()
            self.assertIsNone(hot())
            self.assertEqual(release.call_count,2)
            bind()
            w.register_kv_caches({})
            self.assertEqual(h.runtime.layers,{})
            w.shutdown()
if __name__=="__main__":
    unittest.main()
