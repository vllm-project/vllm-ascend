import importlib.util
import logging
import math
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace


def _load_layerwise_utils():
    # Load utils.py directly so the test does not need the full vllm runtime.
    saved_modules = {}
    stubs = {}

    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        # CPU-only environments may not have torch; supply annotation attributes.
        torch = types.ModuleType("torch")
        torch.Tensor = object
        torch.TensorType = object
        torch.dtype = object
        torch.distributed = types.ModuleType("torch.distributed")
        stubs["torch"] = torch
        stubs["torch.distributed"] = torch.distributed

    # utils.py only needs vllm.logger and parallel_state; stub those boundaries.
    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    vllm_logger = types.ModuleType("vllm.logger")
    vllm_logger.logger = logging.getLogger("test_layerwise_block_index")
    stubs["vllm"] = vllm
    stubs["vllm.logger"] = vllm_logger

    for name in ("vllm_ascend", "vllm_ascend.distributed"):
        package = types.ModuleType(name)
        package.__path__ = []
        stubs[name] = package
    parallel_state = types.ModuleType("vllm_ascend.distributed.parallel_state")
    parallel_state.get_p_tp_group = lambda: None
    stubs["vllm_ascend.distributed.parallel_state"] = parallel_state

    for name, module in stubs.items():
        saved_modules[name] = sys.modules.get(name)
        sys.modules[name] = module

    try:
        utils_path = (
            Path(__file__).resolve().parents[3] / "vllm_ascend" / "distributed" / "kv_transfer" / "utils" / "utils.py"
        )
        spec = importlib.util.spec_from_file_location("_layerwise_utils_under_test", utils_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        # Restore modules so other tests in the same pytest session are unaffected.
        for name, module in saved_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


_utils = _load_layerwise_utils()
get_local_remote_block_port_mappings = _utils.get_local_remote_block_port_mappings
get_transfer_mappings = _utils.get_transfer_mappings
parallel_info = _utils.parallel_info
RemoteBlockMappingError = _utils.RemoteBlockMappingError


class TestLayerwiseRemoteBlockIndex(unittest.TestCase):
    block_size = 128

    def _parallel_info(self, tp_size=1, pcp_size=1, dcp_size=1):
        # Minimal parallel_info for the pure mapping functions.
        return parallel_info(
            tp_size=tp_size,
            pcp_size=pcp_size,
            dcp_size=dcp_size,
            use_mla=True,
            pd_head_ratio=1,
        )

    def _req_meta(self, local_block_ids, remote_block_ids, remote_cache_tokens, local_transed_tokens=None):
        # Set only the fields read by the mapping functions.
        if local_transed_tokens is None:
            local_transed_tokens = remote_cache_tokens
        return SimpleNamespace(
            local_block_ids=[local_block_ids],
            remote_block_ids=[remote_block_ids],
            remote_cache_tokens=remote_cache_tokens,
            local_transed_tokens=local_transed_tokens,
        )

    def _transfer_mappings(
        self,
        req_meta,
        to_trans_idx,
        transed_idx,
        pcp_size=1,
        dcp_size=1,
        d_pcp_size=None,
        d_dcp_size=None,
        total_num_kv_heads=1,
        p_tp_rank=0,
        p_dcp_rank=0,
        selected_p_group=0,
        selected_d_group=0,
        fail_on_missing=False,
    ):
        # Exercise the real mapping functions with one D host/port.
        d_pcp_size = pcp_size if d_pcp_size is None else d_pcp_size
        d_dcp_size = dcp_size if d_dcp_size is None else d_dcp_size
        p_tp_size = pcp_size * dcp_size
        d_tp_size = d_pcp_size * d_dcp_size
        p_parallel_info = self._parallel_info(tp_size=p_tp_size, pcp_size=pcp_size, dcp_size=dcp_size)
        d_parallel_info = self._parallel_info(tp_size=d_tp_size, pcp_size=d_pcp_size, dcp_size=d_dcp_size)
        p_rank_block_mapping, d_block_rank_mapping, pd_head_mapping, d_trans_count_mapping = (
            get_local_remote_block_port_mappings(
                to_trans_idx,
                p_parallel_info,
                d_parallel_info,
                d_hosts=["d"],
                d_port=1000,
                selected_p_cp_group=[selected_p_group],
                selected_d_cp_group=[selected_d_group],
                prompt_len=to_trans_idx * self.block_size,
                block_size=self.block_size,
                req_meta=req_meta,
                total_num_kv_heads=total_num_kv_heads,
                req_id="req",
            )
        )
        return get_transfer_mappings(
            p_rank_block_mapping,
            d_block_rank_mapping,
            pd_head_mapping,
            d_trans_count_mapping,
            req_meta,
            0,
            p_parallel_info,
            "req",
            transed_idx,
            to_trans_idx,
            p_tp_rank,
            0,
            p_dcp_rank,
            fail_on_missing=fail_on_missing,
        )

    def _remote_ids(self, transfer_mappings):
        return transfer_mappings[("d", 1000)]["remote_block_ids"]

    def test_suffix_remote_block_ids_use_suffix_index(self):
        # D returns only blocks after the cached prefix: [11, 12, 13].
        req_meta = self._req_meta([0, 1, 2, 3], [11, 12, 13], remote_cache_tokens=self.block_size)
        mappings = self._transfer_mappings(req_meta, to_trans_idx=4, transed_idx=1)
        self.assertEqual(self._remote_ids(mappings), [11, 12, 13])

    def test_full_remote_block_ids_keep_absolute_index(self):
        # A full remote list keeps the absolute index.
        req_meta = self._req_meta([0, 1, 2, 3], [10, 11, 12, 13], remote_cache_tokens=self.block_size)
        mappings = self._transfer_mappings(req_meta, to_trans_idx=4, transed_idx=1)
        self.assertEqual(self._remote_ids(mappings), [11, 12, 13])

    def test_truncated_remote_block_ids_skip_missing_tail(self):
        # D is missing the last planned block; skip it instead of raising IndexError.
        req_meta = self._req_meta([0, 1, 2, 3], [10, 11, 12], remote_cache_tokens=0, local_transed_tokens=0)
        mappings = self._transfer_mappings(req_meta, to_trans_idx=4, transed_idx=0)
        self.assertEqual(self._remote_ids(mappings), [10, 11, 12])

    def test_suffix_offset_is_per_dcp_rank(self):
        # DCP rank 0 and rank 1 omit different numbers of prefix blocks.
        block_size = self.block_size
        local_ids = [0, 1, 2, 3, 4, 5, 6, 7]
        rank0_meta = self._req_meta(
            local_ids,
            [14, 16],
            remote_cache_tokens=3 * block_size,
            local_transed_tokens=3 * block_size,
        )
        rank1_meta = self._req_meta(
            local_ids,
            [13, 15, 17],
            remote_cache_tokens=3 * block_size,
            local_transed_tokens=3 * block_size,
        )
        rank0_mappings = self._transfer_mappings(
            rank0_meta, to_trans_idx=8, transed_idx=3, dcp_size=2, p_tp_rank=0, p_dcp_rank=0
        )
        rank1_mappings = self._transfer_mappings(
            rank1_meta, to_trans_idx=8, transed_idx=3, dcp_size=2, p_tp_rank=1, p_dcp_rank=1
        )
        self.assertEqual(rank0_mappings[("d", 1000)]["remote_block_ids"], [14, 16])
        self.assertEqual(rank1_mappings[("d", 1001)]["remote_block_ids"], [13, 15, 17])

    def test_full_remote_block_ids_keep_absolute_index_with_cp(self):
        # With CP the full remote list only holds this rank's local blocks.
        block_size = self.block_size
        req_meta = self._req_meta(
            [0, 1, 2, 3, 4, 5, 6, 7],
            [10, 12, 14, 16],
            remote_cache_tokens=3 * block_size,
            local_transed_tokens=3 * block_size,
        )
        mappings = self._transfer_mappings(
            req_meta, to_trans_idx=8, transed_idx=3, dcp_size=2, p_tp_rank=0, p_dcp_rank=0
        )
        self.assertEqual(mappings[("d", 1000)]["remote_block_ids"], [14, 16])

    def test_full_remote_block_ids_with_pcp_rank_use_rank_local_index(self):
        # PCP rank 1 owns logic blocks 1, 3, ... and indexes its own list from zero.
        req_meta = self._req_meta([0, 1, 2, 3], [11, 13], remote_cache_tokens=0, local_transed_tokens=0)
        mappings = self._transfer_mappings(
            req_meta,
            to_trans_idx=4,
            transed_idx=0,
            pcp_size=2,
            dcp_size=1,
            p_tp_rank=1,
            p_dcp_rank=0,
            selected_p_group=1,
            selected_d_group=1,
        )
        self.assertEqual(next(iter(mappings.values()))["remote_block_ids"], [11, 13])

    def test_short_remote_block_list_does_not_raise_index_error(self):
        # #13474 shape: P plans 73 blocks while D advertises 72.
        prompt_len = 9248
        to_trans_idx = math.ceil(prompt_len / self.block_size)
        req_meta = self._req_meta(
            list(range(to_trans_idx)),
            list(range(74, 146)),
            remote_cache_tokens=0,
            local_transed_tokens=0,
        )
        mappings = self._transfer_mappings(req_meta, to_trans_idx=to_trans_idx, transed_idx=0)
        self.assertEqual(len(self._remote_ids(mappings)), 72)

    def test_missing_remote_block_raises_for_recompute(self):
        # In strict mode, missing blocks must raise so the connector can recompute.
        prompt_len = 9248
        to_trans_idx = math.ceil(prompt_len / self.block_size)
        req_meta = self._req_meta(
            list(range(to_trans_idx)),
            list(range(74, 146)),
            remote_cache_tokens=0,
            local_transed_tokens=0,
        )
        with self.assertRaises(RemoteBlockMappingError):
            self._transfer_mappings(
                req_meta,
                to_trans_idx=to_trans_idx,
                transed_idx=0,
                fail_on_missing=True,
            )

    def test_prefix_block_count_matches_floor_transed_index(self):
        # transed_idx uses floor even when cached tokens cross a block boundary.
        block_size = self.block_size
        req_meta = self._req_meta(
            [0, 1, 2, 3],
            [11, 12, 13],
            remote_cache_tokens=block_size + 1,
            local_transed_tokens=block_size + 1,
        )
        transed_idx = math.floor((block_size + 1) / block_size)
        mappings = self._transfer_mappings(req_meta, to_trans_idx=4, transed_idx=transed_idx)
        self.assertEqual(self._remote_ids(mappings), [11, 12, 13])


if __name__ == "__main__":
    unittest.main()
