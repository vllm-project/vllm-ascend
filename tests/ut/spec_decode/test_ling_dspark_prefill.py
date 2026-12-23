# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ling producers must keep draft context KV on every chunk, including skipped queries."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.config.kv_transfer import KVTransferConfig
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from vllm_ascend.worker.v2.spec_decode.dflash import speculator as dflash
from vllm_ascend.worker.v2.spec_decode.dspark import speculator as dspark
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


@pytest.fixture
def producer(monkeypatch):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.vllm_config = SimpleNamespace(
        kv_transfer_config=KVTransferConfig(kv_role="kv_producer", kv_connector="MooncakeConnectorV2"),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        model_config=SimpleNamespace(enforce_eager=True),
    )
    spec.draft_model_config = SimpleNamespace(architectures=["LingV3ForCausalLMDSparkMLA"])
    spec.speculative_config = SimpleNamespace(enforce_eager=True)
    spec.attn_architecture = "MLA"
    spec.max_num_reqs = spec.dp_size = spec.dcp_size = 1
    spec.replicated_pcp = spec.use_dcp = spec.enable_adaptive_verification = False
    spec.eplb_state = spec.draft_logits = spec.draft_watermarker = None
    monkeypatch.setattr(dspark, "lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    monkeypatch.setattr(dspark, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(dspark, "build_attn_metadata_factory", lambda *args, **kwargs: nullcontext())
    return spec


@pytest.fixture
def chunk():
    return SimpleNamespace(
        num_reqs=1,
        num_tokens=3,
        num_draft_tokens=0,
        num_scheduled_tokens=np.array([3]),
        is_prefilling_np=np.array([True]),
        num_computed_prefill_tokens_np=np.array([640]),
        num_computed_tokens_np=np.array([640]),
        prefill_len_np=np.array([644]),
        seq_lens_cpu_upper_bound=torch.tensor([643]),
        has_prefill=True,
        has_structured_output_reqs=False,
    )


def test_prefill_with_kvpool(producer, chunk):
    cfg = producer.vllm_config.kv_transfer_config
    cfg.kv_connector = "MultiConnector"
    cfg.kv_connector_extra_config = {"connectors": [{"kv_connector": "AscendStoreConnector"}]}
    assert not producer._can_skip_draft_query(chunk)
    cfg.kv_connector_extra_config["connectors"].append({"kv_connector": "MooncakeConnectorV2"})
    assert producer._can_skip_draft_query(chunk)


@pytest.mark.parametrize(
    "path,value",
    [
        ("vllm_config.kv_transfer_config.kv_role", "kv_consumer"),
        ("vllm_config.kv_transfer_config.kv_role", "kv_both"),
        ("vllm_config.kv_transfer_config.kv_connector", "SfaRemoteD2HConnector"),
        ("speculative_config.enforce_eager", False),
        ("draft_model_config.architectures", ["K3DSparkModel"]),
        ("attn_architecture", "GQA"),
        ("dp_size", 2),
        ("vllm_config.parallel_config.pipeline_parallel_size", 2),
        ("replicated_pcp", True),
        ("use_dcp", True),
        ("enable_adaptive_verification", True),
        ("eplb_state", object()),
        ("draft_logits", object()),
        ("draft_watermarker", object()),
    ],
)
def test_other_configurations_keep_queries(producer, chunk, path, value):
    assert producer._can_skip_draft_query(chunk)
    *parents, name = path.split(".")
    obj = producer
    for parent in parents:
        obj = getattr(obj, parent)
    setattr(obj, name, value)
    assert not producer._can_skip_draft_query(chunk)


@pytest.mark.parametrize(
    "changes",
    [
        {"num_reqs": 0},
        {"num_draft_tokens": 1},
        {"has_prefill": False},
        {"has_structured_output_reqs": True},
        {"num_tokens": 0},
        {"num_scheduled_tokens": np.array([4])},
        {"num_computed_tokens_np": np.array([641])},
        {"prefill_len_np": np.array([643])},
        {"prefill_len_np": np.array([642])},
    ],
)
def test_final_partial_or_mixed_batch_keeps_queries(producer, chunk, changes):
    vars(chunk).update(changes)
    assert not producer._can_skip_draft_query(chunk)


def test_eager_draft_can_skip_with_graphed_target(producer, chunk):
    producer.vllm_config.model_config.enforce_eager = False
    assert producer._can_skip_draft_query(chunk)


@pytest.mark.parametrize(
    "kwargs",
    [{"dummy_run": True}, {"is_profile": True}, {"dp_sync_state": object()}, {"mm_inputs": ([], object())}, {}],
)
def test_scope_restored_on_failure(monkeypatch, producer, chunk, kwargs):
    producer.input_buffers = SimpleNamespace(positions=None)
    producer.max_num_tokens = 8

    def fail(self, *args, **unused):
        assert self._context_only_prefill == (not kwargs)
        raise RuntimeError("proposal failed")

    monkeypatch.setattr(DSparkSpeculator, "propose", fail)
    with pytest.raises(RuntimeError, match="proposal failed"):
        producer.propose(chunk, *([None] * 10), **kwargs)
    assert not producer._context_only_prefill


@pytest.mark.parametrize("num_reqs", [1, 2])
def test_intermediate_and_final_chunk_share_context_path(monkeypatch, producer, chunk, num_reqs):
    """Run upstream DFlash.propose with CPU buffers and mock only device work."""
    spec = producer
    spec.max_num_reqs = 4
    spec.max_num_tokens, spec.max_model_len = 24, 8192
    spec.num_speculative_steps = spec.num_query_per_req = 5
    chunk.num_reqs = num_reqs
    chunk.num_scheduled_tokens = np.array([3, 2][:num_reqs])
    chunk.num_tokens = int(chunk.num_scheduled_tokens.sum())
    chunk.is_prefilling_np = np.ones(num_reqs, dtype=bool)
    chunk.num_computed_prefill_tokens_np = np.array([640, 896][:num_reqs])
    chunk.num_computed_tokens_np = chunk.num_computed_prefill_tokens_np.copy()
    chunk.prefill_len_np = np.array([644, 900][:num_reqs])
    chunk.seq_lens_cpu_upper_bound = torch.tensor(chunk.num_computed_tokens_np + chunk.num_scheduled_tokens)
    context_positions = torch.tensor([640, 641, 642, 896, 897][: chunk.num_tokens])
    query_tokens = num_reqs * spec.num_query_per_req
    spec.sample_from_anchor = True
    spec.parallel_drafting_token_id = spec.dp_rank = 0
    spec.pcp_manager = spec.query_cudagraph_manager = None
    spec.sample_indices = spec.sample_pos = spec.sample_idx_mapping = spec.temperature = spec.seeds = None
    spec.input_buffers = SimpleNamespace(positions=None)
    spec.arange_np = np.arange(spec.max_num_reqs + 1, dtype=np.int32)
    spec.hidden_states = torch.zeros(spec.max_num_tokens, 2)
    spec.context_positions = torch.zeros(spec.max_num_tokens, dtype=torch.long)
    spec.draft_tokens = torch.full((spec.max_num_reqs, 5), 42, dtype=torch.long)
    spec.draft_kv_cache_group_id, spec.draft_kv_cache_group_ids = 0, [0, 1]
    spec._group_causal, spec._layer_group_idx = False, [1, 0, 1]
    spec._context_slot_mappings = torch.full((2, spec.max_num_tokens), -1, dtype=torch.int32)
    spec.block_tables = SimpleNamespace(
        slot_mappings=torch.full((2, spec.max_num_tokens), -1, dtype=torch.int32),
        block_sizes=[640, 640],
        kernel_block_sizes=[128, 64],
        input_block_tables=[object(), object()],
        cp_rank=0,
        cp_interleave=1,
    )
    spec.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=[f"layer{i}"]) for i in range(2)]
    )
    spec.model = SimpleNamespace(combine_hidden_states=lambda x: x * 2, precompute_and_store_context_kv=MagicMock())
    spec._prepare_draft_dcp_metadata_inputs = MagicMock(return_value=(None, None))
    spec._run_model = MagicMock()
    spec._sample_sequential = MagicMock(side_effect=lambda *_: spec.draft_tokens[:num_reqs].fill_(17))
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", MagicMock(return_value={}))
    desc = SimpleNamespace(cg_mode=CUDAGraphMode.NONE, num_tokens=query_tokens, num_reqs=num_reqs)
    monkeypatch.setattr(dspark.dflash_speculator, "dispatch_cg_and_sync_dp", lambda *args, **kwargs: (desc, None))

    def prepare(buffers, query_slots, positions, slots, *args, kv_cache_block_size, **kwargs):
        assert kv_cache_block_size == 640
        kernel_size = args[13]
        positions[: chunk.num_tokens] = context_positions
        slots[: chunk.num_tokens] = kernel_size + torch.arange(chunk.num_tokens)
        slots[1] = -1
        query_slots[:query_tokens] = kernel_size + chunk.num_tokens

    monkeypatch.setattr(dflash, "prepare_dflash_inputs", prepare)
    monkeypatch.setattr(
        dspark.dflash_speculator, "prepare_dflash_inputs", dflash.prepare_dflash_inputs_factory(640, spec.block_tables)
    )
    aux = [torch.ones(chunk.num_tokens, 1), torch.zeros(chunk.num_tokens, 1)]
    for final in (False, True):
        chunk.prefill_len_np[0] = 643 if final else 644
        spec._context_slot_mappings.fill_(-1)
        result = spec.propose(chunk, {}, {}, None, aux, *([None] * 6))
        states, positions, slots = spec.model.precompute_and_store_context_kv.call_args.args
        torch.testing.assert_close(states, torch.cat(aux, dim=-1) * 2)
        torch.testing.assert_close(positions, context_positions)
        expected_slots = [torch.arange(chunk.num_tokens, dtype=torch.int32) + k for k in (64, 128, 64)]
        for expected, actual in zip(expected_slots, slots):
            expected[1] = -1
            torch.testing.assert_close(actual, expected)
        assert spec.block_tables.slot_mappings[:, query_tokens:].eq(-1).all()
        assert spec.model.precompute_and_store_context_kv.call_count == 1 + int(final)
        assert spec._prepare_draft_dcp_metadata_inputs.call_count == int(final)
        assert spec._run_model.call_count == spec._sample_sequential.call_count == int(final)
        assert result.tolist() == [[17 if final else -1] * 5] * num_reqs
        assert spec.draft_tokens[num_reqs:].eq(42).all()
        assert not spec._context_only_prefill
