# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.distributed import parallel_state
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from tests.ut.models.test_glm54_model import attention_update, config
from tests.ut.worker.test_pcp_manager_v2 import (
    _make_factory_pcp_manager,
    _make_pcp_config,
    _make_policy_batch,
    _mock_async_copy_to_cpu,
)
from vllm_ascend.attention import sfa_v1
from vllm_ascend.attention.context_parallel import sfa_cp
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPMetadata
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata
from vllm_ascend.attention.utils import PreprocessType
from vllm_ascend.models.glm54 import attention as glm54_attention
from vllm_ascend.models.glm54.attention import Glm54SFADCPImpl, Glm54SFAImpl
from vllm_ascend.models.glm54.config import validate_glm54_config
from vllm_ascend.models.glm54.layout import Glm54Layout
from vllm_ascend.models.glm54.loop import Glm54WindowBackend, LoopKVCache
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.36.0") or vllm_version_is("0.35.0"):
    from vllm.v1.worker import cp_utils
else:
    from vllm.v1.worker.gpu import cp_utils


@pytest.mark.parametrize(("pcp", "interleave"), [(1, 1), (2, 128)])
def test_registered_window_passes_core_cp_check(monkeypatch, pcp, interleave):
    value = config()
    value.parallel_config.prefill_context_parallel_size = pcp
    value.parallel_config.tensor_parallel_size = value.parallel_config.decode_context_parallel_size = 2
    value.parallel_config.cp_kv_cache_interleave_size = interleave
    if interleave > 1:
        value.speculative_config = SimpleNamespace(method="mtp")

    monkeypatch.setattr(parallel_state, "get_dcp_world_size_and_rank", lambda *_: (2, 0))
    monkeypatch.setattr(sfa_v1.AscendSFABackend, "get_impl_cls", staticmethod(lambda: glm54_attention.AscendSFADCPImpl))
    impl = Glm54SFADCPImpl.__new__(Glm54SFADCPImpl)
    source = SimpleNamespace(impl=impl, kv_lora_rank=512, qk_rope_head_dim=64)
    window = LoopKVCache(source, "model.layers.1.attn", 128, value)
    assert window.impl.dcp_world_size == 2
    cp_utils.check_attention_cp_compatibility(value, {window.layer_name})


def test_dp8_allows_decode_context_parallelism_with_expert_parallel():
    value = config()
    value.parallel_config.data_parallel_size = 8
    value.parallel_config.tensor_parallel_size = 8
    value.parallel_config.decode_context_parallel_size = 8
    value.parallel_config.enable_expert_parallel = True
    assert validate_glm54_config(value) == Glm54Layout(2, 2, 2, 6)


@pytest.mark.parametrize(
    ("tp", "pcp", "dcp", "dp", "pp"),
    [(1, 8, 1, 2, 1), (2, 2, 2, 2, 1), (1, 8, 1, 1, 4), (1, 16, 1, 1, 2)],
)
def test_pcp_config_allows_sfa_topologies(tp, pcp, dcp, dp, pp):
    value = config()
    value.parallel_config.tensor_parallel_size = tp
    value.parallel_config.prefill_context_parallel_size = pcp
    value.parallel_config.decode_context_parallel_size = dcp
    value.parallel_config.data_parallel_size = dp
    value.parallel_config.pipeline_parallel_size = pp
    assert validate_glm54_config(value) == Glm54Layout(2, 2, 2, 6)


@pytest.mark.parametrize(("num_actual", "prefill"), [(2, True), (0, True), (2, False)])
def test_stacked_loop_uses_window_slots_and_gathers_main_history(monkeypatch, num_actual, prefill):
    impl = Glm54SFADCPImpl.__new__(Glm54SFADCPImpl)
    impl.is_pcp_decode_sharded = False
    impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = False
    impl.qk_rope_head_dim = 2
    impl.preprocess_type = PreprocessType.NATIVE
    impl.topk_indices_buffer = torch.zeros(2, 1, dtype=torch.int32)
    hidden = torch.ones(2, 4)
    query = hidden.view(2, 1, 4)
    impl.q_lora_rank, impl.kv_lora_rank = 4, 2
    impl.fused_qkv_a_proj = Mock(return_value=(torch.cat((hidden, hidden), dim=-1), None))
    impl.q_a_layernorm = torch.nn.Identity()
    impl._q_proj_and_k_up_proj = Mock(return_value=(query, query))
    impl.rope_single = Mock(return_value=query)
    impl._exec_kv_local = Mock(return_value=(None, None))
    operations = []
    projection = Mock(uses_full_weight=prefill)
    projection.batch.return_value = nullcontext()
    projection.all_gather_weights.side_effect = lambda: operations.append("weight")
    impl._parallel_o_proj = projection
    impl._v_up_proj = lambda value: value.flatten(1)
    impl._finalize_o_proj = lambda value, out: out.copy_(value)

    def start_history(cache, metadata):
        operations.append("history")
        metadata.dcp_context.gather_context = Mock()
        metadata.dcp_context.gather_context.wait.side_effect = lambda: operations.append("wait")

    impl._record_dcp_kv_gather_context = Mock(side_effect=start_history)
    main_cache = (torch.empty(1),)
    source = Mock(impl=impl, layer_name="main", kv_cache=main_cache)
    cache = LoopKVCache(
        source, "window", 128, SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    )
    cache.kv_cache = (torch.empty(1),)
    main = AscendSFADCPMetadata.__new__(AscendSFADCPMetadata)
    main.num_actual_tokens, main.num_input_tokens = num_actual, 2
    main.pcp_partitioned = True
    main.num_prefills = int(prefill and num_actual > 0)
    main.pcp_has_global_prefill = prefill
    main.dcp_context = SimpleNamespace(kv_gather_block_ids=torch.tensor([1]) if prefill else None)
    # Mixed step: decode row 0 is replicated, the two prefill rows have different owners.
    slots = torch.tensor([8, 11, -1, 15] if num_actual else [-1, -1, 11, 15])
    window = AscendSFAMetadata.__new__(AscendSFAMetadata)
    window.slot_mapping, window.pcp_slot_mapping = slots[:2], slots
    window.num_input_tokens = 2
    window.num_decode_tokens = min(num_actual, 1) if prefill else 2
    window.pcp_partitioned = True
    window.num_prefills, window.pcp_has_global_prefill = main.num_prefills, prefill
    window.cos = window.sin = hidden
    context = SimpleNamespace(attn_metadata={"main": main, "window": window})
    monkeypatch.setattr(glm54_attention, "get_forward_context", lambda: context)
    monkeypatch.setattr(sfa_v1, "get_pcp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(sfa_v1, "all_gather_async", lambda value, _: (torch.cat([value, value]), None))
    attend = Mock(return_value=query)
    monkeypatch.setattr(impl, "_attend_window", attend)
    output = torch.empty_like(hidden)
    cache.impl.forward("window", hidden, cache.kv_cache, window, output)
    projection.batch.assert_called_once_with(needs_global_metadata=prefill, has_prefill=prefill)
    assert operations == (["history", "wait", "weight"] if prefill else [])
    _, _, _, written_cache, written_slots, written_metadata = impl._exec_kv_local.call_args.args
    assert written_cache is cache.kv_cache and written_metadata is window
    expected_slots = slots[[0, 1, 3]] if prefill and num_actual else slots
    torch.testing.assert_close(written_slots, expected_slots if prefill else slots[:2])
    if prefill:
        impl._record_dcp_kv_gather_context.assert_called_once()
        assert impl._record_dcp_kv_gather_context.call_args.args[0] is main_cache
    else:
        impl._record_dcp_kv_gather_context.assert_not_called()
    if num_actual:
        attend.assert_called_once()
        assert attend.call_args.args[2] is main_cache
        assert attend.call_args.args[3] is cache.kv_cache
        assert attend.call_args.args[4].dcp_context is main.dcp_context
        assert attend.call_args.args[5] is window
    else:
        attend.assert_not_called()
    torch.testing.assert_close(output, hidden if num_actual else torch.zeros_like(hidden))


def test_loop_prolog_gathers_window_kv_with_window_slot_mapping():
    impl = Glm54SFAImpl.__new__(Glm54SFAImpl)
    impl.is_pcp_decode_sharded = True
    impl.preprocess_type = PreprocessType.PROLOG_V3
    hidden = torch.randn(4, 8)
    window = (torch.empty(3, 4, 1, 8),)
    metadata = SimpleNamespace(
        pcp_partitioned=True,
        slot_mapping=torch.arange(4),
        pcp_slot_mapping=torch.arange(32),
        pcp_prolog_local_slots=torch.tensor([8, 9, -1, -1]),
        cos=hidden,
        sin=hidden,
    )
    impl._sfa_preprocess_prolog_v3 = Mock(return_value=(None, hidden, hidden, None))
    impl._sync_pcp_kv_cache = Mock()
    impl._preprocess_window(hidden, window, metadata)
    args = impl._sfa_preprocess_prolog_v3.call_args.args
    assert args[1] is window and args[4] is metadata.pcp_prolog_local_slots
    impl._sync_pcp_kv_cache.assert_called_once_with(window, metadata)


def test_empty_pcp_rank_still_gathers_window_kv_and_projects_output():
    impl = Glm54SFAImpl.__new__(Glm54SFAImpl)
    impl.is_pcp_decode_sharded = True
    impl._preprocess_window = Mock(return_value=(torch.zeros(4, 2, 8), torch.zeros(4, 2, 4)))
    impl._prefetch_o_proj_in_preprocess = Mock()
    impl._prefetch_o_proj_before_attention = Mock()
    impl._v_up_proj = Mock(side_effect=lambda value: value.flatten(1))
    impl._finalize_o_proj = Mock(side_effect=lambda value, output: output.copy_(value))
    window_cache = (torch.empty(3, 4, 1, 8),)
    main = SimpleNamespace(num_actual_tokens=0, num_input_tokens=4, pcp_partitioned=True)
    window = AscendSFAMetadata.__new__(AscendSFAMetadata)
    output = torch.full((4, 16), float("nan"))
    impl.forward_window(
        torch.zeros(4, 16), window_cache, window, output, main_cache=(), main_metadata=main, window_size=128
    )
    impl._preprocess_window.assert_called_once()
    assert impl._preprocess_window.call_args.args[1] is window_cache
    assert impl._preprocess_window.call_args.args[2] is window
    impl._finalize_o_proj.assert_called_once()
    torch.testing.assert_close(output, torch.zeros_like(output))


def test_loop_pcp_full_graph_discards_stale_rows_before_sampling(monkeypatch):
    cfg = _make_pcp_config(CUDAGraphMode.FULL_DECODE_ONLY)
    managers = [_make_factory_pcp_manager(cfg, rank) for rank in range(2)]
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 4, 4, 1)
    monkeypatch.setattr(torch_npu, "npu_attention_update", attention_update, raising=False)
    monkeypatch.setattr("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", _mock_async_copy_to_cpu)
    monkeypatch.setattr("vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d", _mock_async_copy_to_cpu)

    # Reuse the captured buffers. Rank 1 has four, two, then zero live rows.
    values = torch.empty(2, 4, 1, 1)
    for count in (8, 5, 1):
        batch = _make_policy_batch([1] * count, [False] * count)
        batch.input_ids.add_(100 * count)
        outputs = []
        for rank, manager in enumerate(managers):
            local = manager.partition_batch(batch, desc)
            assert local.num_tokens == (count + 1 - rank) // 2
            assert local.query_start_loc.tolist() == [0, 1, 2, 3, 4]
            values[rank, : local.num_tokens, 0, 0] = local.input_ids[: local.num_tokens]
            # Both banks retain finite statistics for the unwritten padding.
            bank = (values[rank], torch.zeros(4, 1))
            merged = glm54_attention._merge_banks(bank, bank, local.query_start_loc[1:])
            outputs.append(merged.flatten(1))

        with patch("vllm.v1.worker.gpu.pcp_manager.get_pcp_group") as group:
            group.return_value.all_gather.return_value = torch.cat(outputs)
            for manager, output in zip(managers, outputs, strict=True):
                restored, _, _ = manager.restore_for_sampling(output, None)
                torch.testing.assert_close(restored.flatten(), batch.input_ids.float())


def test_loop_dcp_counts_the_replicated_window_once(monkeypatch):
    # Two local keys, one remote key and one replicated window key. Zeros mask keys.
    scores = torch.tensor([[2.0, 1, 5, 4], [0, 0, 3, 1], [1, 2, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [1, 1, 1, 1]]).log()
    values = torch.tensor([1.0, 4.0, 8.0, 12.0])
    rows = len(scores)
    query = torch.zeros(rows, 1, 1, dtype=torch.bfloat16)
    impl = Glm54SFADCPImpl.__new__(Glm54SFADCPImpl)
    impl.dcp_size, impl.dcp_group = 2, SimpleNamespace(unique_name="dcp")
    impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = False
    impl.qk_rope_head_dim, impl._local_topk = 1, True
    impl.topk_indices_buffer = torch.zeros(rows, 2, dtype=torch.int32)
    gather = sfa_cp.DCPGatherContext(query.expand(-1, 2, 2), None, None, (1, 1))
    ends = torch.tensor([rows - 1], dtype=torch.int32)
    context = Mock(kv_gather_block_ids=None, gather_context=gather)
    main = SimpleNamespace(cum_query_lens=ends, seq_lens=ends, dcp_context=context)
    window = SimpleNamespace(cum_query_lens=ends, seq_lens=ends, positions=torch.arange(rows), num_actual_tokens=rows)

    def attend(_, q, rope, cache, *args, **kwargs):
        logits, v = cache
        peak = logits.amax(1, keepdim=True)
        mass = (logits - peak).exp().nan_to_num().sum(1, keepdim=True)
        out = logits.softmax(1).nan_to_num() @ v
        out = out[:, None, None].to(q.dtype).expand_as(q)
        return out, peak.expand(q.shape[:2])[None], mass.expand(q.shape[:2])[None]

    def exchange(out, peak, size, dim, group, *, softmax_sum, return_lse):
        # Emulate the fused all-to-all for the first head. The remote shard has at most one key.
        assert size == 2 and return_lse and out.dtype == torch.float32
        local_lse = peak[:, :1] + softmax_sum[:, :1].log()
        lse = torch.cat((local_lse, scores[:, 2, None, None]), dim=1)
        partials = torch.cat((out[:, :1], values[2].expand_as(local_lse)), dim=1)
        return torch.stack(((partials * lse.softmax(1)).sum(1), lse.logsumexp(1)), dim=-1)

    monkeypatch.setattr(sfa_cp, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(sfa_cp, "enable_sfa_dcp_force_tmajor_restore", lambda: False)
    monkeypatch.setattr(sfa_cp.DeviceOperator, "execute_sparse_flash_attention_process", attend)
    monkeypatch.setattr(torch.ops.vllm, "dcp_a2a_fused", exchange, raising=False)
    monkeypatch.setattr(torch_npu, "npu_attention_update", attention_update, raising=False)
    history_cache, window_cache = (scores[:, :2], values[:2]), (scores[:, 3:], values[3:])
    result = impl._attend_window(query, query, history_cache, window_cache, main, window, 1)

    expected = scores.softmax(1).nan_to_num() @ values
    expected[-1] = 0  # Padded graph row with stale statistics.
    torch.testing.assert_close(result.flatten(), expected.to(query.dtype))


@pytest.mark.parametrize(
    ("base_builder", "expected"),
    [
        (glm54_attention.AscendSFADCPMetadataBuilder, glm54_attention.Glm54SFADCPMetadataBuilder),
        (glm54_attention.AscendSFAPCPDCPMetadataBuilder, glm54_attention.Glm54SFAPCPDCPMetadataBuilder),
    ],
)
def test_only_history_is_sharded(monkeypatch, base_builder, expected):
    monkeypatch.setattr(sfa_v1.AscendSFABackend, "get_builder_cls", staticmethod(lambda: base_builder))
    assert glm54_attention.Glm54SFABackend.get_builder_cls() is expected
    assert Glm54WindowBackend.get_builder_cls() is glm54_attention.Glm54SFAMetadataBuilder
