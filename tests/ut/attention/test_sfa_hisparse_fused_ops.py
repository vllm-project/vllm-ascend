"""AscendHiSparseImpl._fused_ops must resolve the host-table helper on every call.

Regression test: the one-shot availability check used to import
``host_block_table`` inside the ``if not self._fused_checked`` block, so the
name was function-local and bound only in that first frame. From the second
call on, ``_fused_ops`` raised ``UnboundLocalError``, which killed every decode
rank during acl-graph warmup right after the memory-profiling dummy run.
"""

import types
import unittest
from unittest import mock

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.hisparse import fused_ops
from vllm_ascend.hisparse.fused_ops import LIM_TOPK


def _table(rows, cols):
    return types.SimpleNamespace(shape=(rows, cols))


def _stub_impl():
    """A minimal stand-in carrying only the attributes ``_fused_ops`` reads."""
    runtime = types.SimpleNamespace(
        cache_ops=None,
        kv_dtype=mock.sentinel.kv_dtype,
        hot_block_table=_table(4, 256),
    )
    cache = types.SimpleNamespace(
        runtime=runtime,
        block_table=_table(4, 128),
        # host_block_table() reads one of these depending on the vLLM version.
        source_block_table=_table(4, 64),
        host_block_table=_table(4, 64),
    )
    return types.SimpleNamespace(
        _mtp_last_token_indices=None,
        vllm_config=types.SimpleNamespace(model_config=types.SimpleNamespace(dtype=mock.sentinel.dtype)),
        _fused_checked=False,
        _fused_enabled=False,
        enable_sparse_sfa_c8=True,
        topk=LIM_TOPK,
        num_heads=16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        hisparse_cache=cache,
    )


class TestFusedOpsHostTable(unittest.TestCase):
    def test_host_table_helper_resolves_on_every_call(self):
        fused = mock.Mock()
        impl = _stub_impl()
        with mock.patch.object(fused_ops, "fused_ops_enabled", return_value=True):
            # Memory-profiling dummy run: the KV caches are not bound yet.
            self.assertIsNone(AscendHiSparseImpl._fused_ops(impl))
            # First bound call (acl-graph warmup) and every later forward must
            # resolve the helper and return the bound fused ops.
            impl.hisparse_cache.runtime.cache_ops = types.SimpleNamespace(fused=fused)
            self.assertIs(AscendHiSparseImpl._fused_ops(impl), fused)
            self.assertIs(AscendHiSparseImpl._fused_ops(impl), fused)
        self.assertEqual(fused.configure_payload.call_count, 2)
        self.assertEqual(fused.bind_block_tables.call_count, 2)
        fused.bind_block_tables.assert_called_with(128, 64, 256)


if __name__ == "__main__":
    unittest.main()
