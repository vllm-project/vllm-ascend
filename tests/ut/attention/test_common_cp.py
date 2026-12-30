import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.config import ParallelConfig

from vllm_ascend.attention.context_parallel import common_cp
from vllm_ascend.attention.context_parallel.common_cp import (
    DCPImplMixin,
    DCPMetadataBuilderMixin,
    use_dcp_q_replicate,
)
from vllm_ascend.attention.mla_v1 import AscendMLADecodeMetadata, AscendMLAMetadata
from vllm_ascend.utils import vllm_version_is


class TestCommonCP(unittest.TestCase):
    def test_ordered_slots_reject_incomplete_layout_before_writing(self):
        slots = torch.tensor([100, 101])
        idx, mask = torch.tensor([1, 0]), torch.tensor([True, False])
        for gather, writers, capacity, error in (
            (None, mask, 2, "gathered-token layout"),
            (idx, None, 2, "gathered-token layout"),
            (idx, mask, 1, "capacity=1, required=2"),
        ):
            with self.subTest(error=error, gather=gather):
                context = SimpleNamespace(padded_gather_idx=gather, gathered_kv_write_mask=writers)
                out = slots.new_full((capacity,), -7)
                with self.assertRaisesRegex(RuntimeError, error):
                    common_cp.build_pcp_ordered_slot_mapping(slots, context, out)
                self.assertEqual(out.tolist(), [-7] * capacity)

    def test_decode_history_split_respects_causality_and_query_boundaries(self):
        for ends, causal, options, expected in (
            (None, True, {}, False),
            ([1, 2], True, {}, False),
            ([1, 3, 3], True, {}, True),
            ([2, 3], False, {"use_spec_decode": True}, False),
            ([1, 2], True, {"use_spec_decode": True}, True),
            ([1, 2], True, {"use_spec_decode": True, "is_draft_model": True}, False),
            ([1, 2], True, {"is_draft_model_prefill": True}, True),
        ):
            with self.subTest(ends=ends, causal=causal, options=options):
                rows = len(ends or [])
                tokens = ends[-1] if ends else 0
                lengths = torch.full((rows,), 8, dtype=torch.int32)
                tables = torch.arange(rows, dtype=torch.int32).view(rows, 1)
                decode = (
                    AscendMLADecodeMetadata(torch.arange(tokens), tables, lengths, 8, lengths.tolist(), ends)
                    if ends
                    else None
                )
                metadata = AscendMLAMetadata(
                    num_actual_tokens=tokens,
                    slot_mapping=torch.arange(tokens),
                    query_start_loc=torch.tensor([0] + (ends or [])),
                    seq_lens=lengths,
                    seq_lens_cpu=lengths,
                    block_tables=tables,
                    num_decodes=rows,
                    num_decode_tokens=tokens,
                    num_prefills=0,
                    causal=causal,
                    decode=decode,
                )
                self.assertIs(common_cp.use_history_current_split_decode(metadata, **options), expected)

    def test_dcp_groups_gather_kv_tokens_and_distinct_query_heads(self):
        fragments = torch.arange(12).view(2, 2, 3).split([1, 2], dim=-1)

        def group(size):
            def gather(tensor, dim):
                self.assertTrue(tensor.is_contiguous())
                return torch.cat([tensor + 100 * rank for rank in range(size)], dim=dim)

            return SimpleNamespace(rank_in_group=size - 1, world_size=size, device_group=object(), all_gather=gather)

        for pcp, dcp, tp in ((1, 1, 1), (1, 2, 2), (2, 2, 1), (2, 4, 2)):
            dcp_group = group(dcp)
            with (
                self.subTest(pcp=pcp, dcp=dcp, tp=tp),
                patch.object(common_cp, "get_dcp_group", return_value=dcp_group),
                patch.object(common_cp, "get_tp_group", return_value=group(tp)),
                patch.object(common_cp, "get_pcp_group", return_value=group(pcp)),
            ):
                builder, impl = DCPMetadataBuilderMixin(), DCPImplMixin()
                self.assertEqual((builder.dcp_size, builder.dcp_rank), (dcp, dcp - 1))
                self.assertIs(impl.dcp_device_group, dcp_group.device_group if dcp > 1 else None)
                self.assertEqual(impl._dcp_all_gather_fragments(dim=0), ())
                for dim, size in ((0, dcp), (1, tp)):
                    result = impl._dcp_all_gather_fragments(*fragments, dim=dim)
                    for actual, part in zip(result, fragments, strict=True):
                        torch.testing.assert_close(actual, torch.cat([part + 100 * i for i in range(size)], dim=dim))
                    if dim == 1:
                        local = impl._local_decode_query(*result, num_heads=2)
                        for actual, part in zip(local, fragments, strict=True):
                            torch.testing.assert_close(actual, part + 100 * (tp - 1))


class TestDCPQReplicationConfig(unittest.TestCase):
    def test_replication_respects_request_precedence_and_model_support(self):
        # The legacy environment setting overrides the request, never eligibility.
        for requested, legacy, pcp, dcp, model, expected in (
            (False, None, 1, 2, "dense", False),
            (True, None, 1, 2, "dense", True),
            (False, True, 1, 2, "dense", True),
            (True, False, 1, 2, "dense", False),
            (True, None, 1, 1, "dense", False),
            (True, None, 2, 2, "dense", False),
            (True, None, 1, 2, "compressed", True),
            (False, None, 1, 2, "sparse", False),
            (False, None, 1, 2, "lora", False),
            *((True, legacy, 1, 2, model, False) for legacy in (None, True) for model in ("sparse", "lora")),
        ):
            with (
                self.subTest(requested=requested, legacy=legacy, pcp=pcp, dcp=dcp, model=model),
                patch.object(common_cp.envs, "is_set", return_value=legacy is not None),
                patch.object(common_cp.envs, "VLLM_DCP_Q_REPLICATE", legacy, create=True),
            ):
                parallel = ParallelConfig(
                    tensor_parallel_size=2, decode_context_parallel_size=dcp, prefill_context_parallel_size=pcp
                )
                parallel.dcp_q_replicate = requested
                text = SimpleNamespace()
                if model in ("sparse", "compressed"):
                    text.index_topk = 2048
                if model == "compressed":
                    text.compress_ratios = [1, 4]
                config = SimpleNamespace(
                    parallel_config=parallel,
                    model_config=SimpleNamespace(hf_text_config=text),
                    lora_config=object() if model == "lora" else None,
                )
                self.assertIs(use_dcp_q_replicate(config), expected)
                if not vllm_version_is("0.36.0") and dcp == 2 and pcp == 1:
                    from vllm.config import ParallelGroup

                    for q_tp in (1, 2):
                        parallel.tensor_parallel_group_sizes[ParallelGroup.Q_PROJ] = q_tp
                        with patch.object(
                            common_cp, "get_tp_group", return_value=SimpleNamespace(world_size=q_tp)
                        ) as get_tp:
                            if model in ("sparse", "lora"):
                                self.assertFalse(use_dcp_q_replicate(config))
                                get_tp.assert_not_called()
                            else:
                                self.assertIs(use_dcp_q_replicate(config), q_tp == 1)
                                if q_tp == 1:
                                    get_tp.assert_called_once_with(ParallelGroup.Q_PROJ)
                                else:
                                    get_tp.assert_not_called()
                        self.assertEqual(parallel.tensor_parallel_group_sizes[ParallelGroup.Q_PROJ], q_tp)
