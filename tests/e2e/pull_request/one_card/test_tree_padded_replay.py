# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
import torch_npu
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from vllm_ascend.attention.tree_attention.gdn_tree import AscendGdnTreeMetadataBuilder
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, LegacyMambaSpec
from vllm_ascend.ops.gdn_tree_triton import npu_recurrent_gated_delta_rule_tree_triton
from vllm_ascend.ops.triton.spec_decode.tree.tree_conv import tree_causal_conv1d_triton
from vllm_ascend.worker.v2.model_states.tree_mamba_hybrid import AscendTreeMambaHybridModelState
from vllm_ascend.worker.v2.spec_decode.tree.commit import TreeCommitCoordinator
from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeAcceptance

_DRAFT_DEPTH = 15
_PATH_BUFFER_WIDTH = 16  # Power-of-two backing width for the fused commit kernel.
_LIVE_ROWS = 2
_GRAPH_ROWS = 3
_TREE_WIDTH = 4  # Root and three sibling candidates.
_CONV_WIDTH = 2
_HEAD_DIM = 64
_REUSED_PAGE = 3


def _padded_metadata(builder, state_pages, kv_slots, model_state, prefix):
    device = state_pages.device
    starts = torch.tensor([0, _TREE_WIDTH, _LIVE_ROWS * _TREE_WIDTH, _LIVE_ROWS * _TREE_WIDTH], dtype=torch.int32)
    seq_lens = torch.tensor([prefix + _TREE_WIDTH, prefix + _TREE_WIDTH, 0], dtype=torch.int32)
    computed = torch.tensor([prefix, prefix, 0], dtype=torch.int32)
    common = AscendCommonAttentionMetadata(
        query_start_loc=starts.to(device),
        query_start_loc_cpu=starts,
        seq_lens=seq_lens.to(device),
        _seq_lens_cpu=seq_lens,
        seq_lens_cpu=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        _num_computed_tokens_cpu=computed,
        num_computed_tokens_cpu=computed,
        num_reqs=_GRAPH_ROWS,
        num_actual_tokens=_LIVE_ROWS * _TREE_WIDTH,
        max_query_len=_TREE_WIDTH,
        max_seq_len=prefix + _TREE_WIDTH,
        block_table_tensor=state_pages,
        slot_mapping=kv_slots.flatten(),
        causal=True,
        is_prefilling=torch.zeros(_GRAPH_ROWS, dtype=torch.bool),
    )
    prev_path, prev_sampled = model_state._tree_buffers(device)
    metadata = builder.build(
        0,
        common,
        num_actual_reqs=_LIVE_ROWS,
        num_accepted_tokens=model_state.num_accepted_tokens_gpu,
        num_decode_draft_tokens_cpu=torch.tensor([_TREE_WIDTH - 1, _TREE_WIDTH - 1, -1]),
        tree_parents=torch.zeros((_GRAPH_ROWS, _TREE_WIDTH - 1), dtype=torch.int32, device=device),
        tree_num_nodes=torch.tensor([_TREE_WIDTH - 1, _TREE_WIDTH - 1, 0], dtype=torch.int32, device=device),
        prev_path_node_ids=prev_path,
        prev_num_sampled=prev_sampled,
    )
    assert metadata.num_spec_decodes == _LIVE_ROWS
    spec = metadata.spec_decode_metadata
    assert spec.spec_causal_conv1d.query_start_loc.cpu().tolist() == starts.tolist()
    assert spec.actual_seq_lengths.cpu().tolist() == [0, _TREE_WIDTH, _TREE_WIDTH, 0]
    return spec


def _greedy_token(keys, values, recurrent_output):
    # The small deterministic readout uses both the attention cache and GDN.
    return (keys.float().sum(0) * 0.25 + values.float().sum(0) + recurrent_output.float() * 4).argmax().item()


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="spec_decode,aclgraph",
    parallel="",
    deploy="",
    hardware="A2",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@torch.inference_mode()
def test_padded_full_decode_tree_commit_survives_cross_request_slot_reuse():
    device = torch.device("npu")
    dtype = torch.bfloat16
    width = _TREE_WIDTH
    tokens_per_replay = _LIVE_ROWS * width
    config = SimpleNamespace(
        additional_config={"tree_spec_config": {"budget": width - 1}},
        cache_config=SimpleNamespace(mamba_cache_mode="none", enable_prefix_caching=False, use_replayssm=False),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            max_cudagraph_capture_size=_GRAPH_ROWS * width,
        ),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(), enforce_eager=False),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, prefill_context_parallel_size=1, tensor_parallel_size=1
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=_GRAPH_ROWS, max_num_batched_tokens=64),
        speculative_config=SimpleNamespace(
            method="dflash",
            num_speculative_tokens=_DRAFT_DEPTH,
            max_num_new_slots_for_drafting=0,
            parallel_drafting=False,
            enable_adaptive_verification=False,
            enforce_eager=False,
            use_eagle_block_drop=lambda: False,
        ),
        num_speculative_tokens=_DRAFT_DEPTH,
        num_spec_tokens_for_verification=_DRAFT_DEPTH,
        num_scheduled_spec_tokens=_DRAFT_DEPTH,
        use_replayssm_trackers=False,
        num_hash_lookahead_tokens=0,
        use_v2_model_runner=True,
    )
    conv_columns = _DRAFT_DEPTH + _CONV_WIDTH - 1
    conv_shape = (_HEAD_DIM, conv_columns) if is_conv_state_dim_first() else (conv_columns, _HEAD_DIM)
    cache_spec = LegacyMambaSpec(
        block_size=16,
        shapes=(conv_shape, (1, _HEAD_DIM, _HEAD_DIM)),
        dtypes=(dtype, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        num_speculative_blocks=width - 1,
    )
    builder = AscendGdnTreeMetadataBuilder(cache_spec, ["gdn"], config, device)

    # Provide the persistent buffers normally initialized by the full model runner.
    model_state = AscendTreeMambaHybridModelState.__new__(AscendTreeMambaHybridModelState)
    model_state.vllm_config = config
    model_state._tree_slots = width
    model_state._align_mode = False
    model_state._use_replayssm_trackers = False
    model_state.recoverssm = None
    model_state.num_accepted_tokens_gpu = torch.ones(_GRAPH_ROWS, dtype=torch.int32, device=device)
    prev_path = torch.zeros((_GRAPH_ROWS, _PATH_BUFFER_WIDTH), dtype=torch.int32, device=device)
    prev_sampled = torch.zeros(_GRAPH_ROWS, dtype=torch.int32, device=device)
    model_state._tree_buffers = lambda _: (prev_path, prev_sampled)
    computed = torch.zeros(_GRAPH_ROWS, dtype=torch.int32, device=device)
    block_table = torch.zeros((_GRAPH_ROWS, 2 + width), dtype=torch.int32, device=device)
    keys = torch.zeros((16, 1, _HEAD_DIM), dtype=dtype, device=device)
    values = torch.zeros_like(keys)
    # One token per physical KV page lets the test force exact reuse.
    config.compilation_config.static_forward_context = {"attention": SimpleNamespace(kv_cache=(keys, values))}
    kv_cache_group = SimpleNamespace(
        layer_names=["attention"],
        kv_cache_spec=FullAttentionSpec(block_size=1, num_kv_heads=1, head_size=_HEAD_DIM, dtype=dtype),
    )
    # The fixture supplies graph-backed outputs and the persistent path buffers.
    positions = torch.zeros(tokens_per_replay, dtype=torch.int64, device=device)
    runner = SimpleNamespace(
        num_speculative_steps=_DRAFT_DEPTH,
        max_model_len=block_table.shape[1],
        kernel_block_sizes=[1],
        compilation_config=config.compilation_config,
        req_states=SimpleNamespace(num_computed_tokens=SimpleNamespace(gpu=computed)),
        speculator=SimpleNamespace(draft_attn_layer_names=()),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[kv_cache_group]),
        block_tables=SimpleNamespace(
            block_tables=[SimpleNamespace(gpu=block_table)],
            block_sizes=[1],
        ),
        cudagraph_manager=SimpleNamespace(hidden_states=None, aux_hidden_states=[]),
    )
    input_batch = SimpleNamespace(
        tree_target_graph_desc=SimpleNamespace(cg_mode=CUDAGraphMode.FULL),
        query_start_loc=None,
        positions=positions,
        num_tokens=tokens_per_replay,
    )
    committer = TreeCommitCoordinator(runner, model_state)

    conv_state = torch.zeros((16, *conv_shape), dtype=dtype, device=device)
    state = torch.zeros((16, 1, _HEAD_DIM, _HEAD_DIM), dtype=torch.float32, device=device)
    embedding = torch.eye(_HEAD_DIM, dtype=dtype)
    x = torch.zeros((tokens_per_replay, _HEAD_DIM), dtype=dtype, device=device)
    weight = torch.ones((_HEAD_DIM, _CONV_WIDTH), dtype=dtype, device=device)
    query = x.new_zeros((tokens_per_replay, 1, _HEAD_DIM))
    query[..., 0] = 1
    beta = x.new_full((tokens_per_replay, 1), 0.5)
    kv_slots = torch.zeros((tokens_per_replay, 1), dtype=torch.long, device=device)

    def verify(spec):
        conv = spec.spec_causal_conv1d
        activations = tree_causal_conv1d_triton(
            x,
            weight,
            conv_state,
            conv.cache_indices,
            conv.query_start_loc,
            spec.conv_window_rows,
            spec.conv_prefix_src,
            bias=None,
            activation=False,
        )
        torch_npu.npu_scatter_nd_update_(keys, kv_slots, x.unsqueeze(1))
        torch_npu.npu_scatter_nd_update_(values, kv_slots, activations.unsqueeze(1))
        return npu_recurrent_gated_delta_rule_tree_triton(
            query,
            query,
            activations.unsqueeze(1),
            state,
            beta=beta,
            scale=1.0,
            actual_seq_lengths=spec.actual_seq_lengths,
            ssm_state_indices=conv.cache_indices.flatten(),
            init_state_indices=spec.init_state_indices.flatten(),
        )

    idx_mapping = torch.arange(_LIVE_ROWS, dtype=torch.int32, device=device)
    next_tokens = torch.tensor([7, 12])
    previous = embedding[torch.tensor([17, 19])].float()
    linear_state = torch.zeros_like(previous)
    linear_keys = [[], []]
    linear_values = [[], []]
    graph = torch.npu.NPUGraph()
    captured_metadata = None
    for step, (kv_pages, gdn_pages, candidates, accepted) in enumerate(
        (
            (
                [[1, 2, 3, 4, 0, 0], [5, 6, 7, 8, 0, 0]],
                [[1, 2, 3, 4], [5, 6, 7, 8]],
                [[8, 9, 10], [13, 14, 15]],
                [3, 1],
            ),
            (
                [[1, 2, 9, 10, 11, 12], [5, 6, 13, 14, 3, 15]],
                [[1, 2, 9, 4], [5, 6, 3, 8]],
                [[21, 22, 23], [25, 26, 27]],
                [3, 2],
            ),
        )
    ):
        prefix = 2 * step
        block_table[:_LIVE_ROWS].copy_(torch.tensor(kv_pages, dtype=torch.int32))
        computed.fill_(prefix)
        state_pages = torch.tensor([*gdn_pages, [0] * width], dtype=torch.int32, device=device)
        # Only the physical page tables change. The graph keeps its metadata addresses.
        slot_table = block_table[:_LIVE_ROWS, prefix : prefix + width]
        kv_slots.copy_(slot_table.reshape(-1, 1))
        token_ids = torch.cat((next_tokens[:, None], torch.tensor(candidates)), dim=1)
        x.copy_(embedding[token_ids.flatten()])
        spec = _padded_metadata(builder, state_pages, kv_slots, model_state, prefix)
        input_batch.query_start_loc = spec.spec_causal_conv1d.query_start_loc
        positions.fill_(-1)
        positions[::width] = prefix
        metadata_addresses = tuple(
            tensor.data_ptr()
            for tensor in (
                spec.spec_causal_conv1d.query_start_loc,
                spec.spec_causal_conv1d.cache_indices,
                spec.init_state_indices,
                spec.actual_seq_lengths,
                spec.conv_window_rows,
                spec.conv_prefix_src,
            )
        )
        if step == 0:
            captured_metadata = metadata_addresses
            verify(spec)  # Compile the kernels before capture.
            torch.npu.synchronize()
            with torch.npu.graph(graph):
                output = verify(spec)
            runner.cudagraph_manager.hidden_states = output.view(tokens_per_replay, _HEAD_DIM)
            conv_state.zero_()
            state.zero_()
            keys.zero_()
            values.zero_()
            conv_history = conv_state[:, :, 0] if is_conv_state_dim_first() else conv_state[:, 0, :]
            conv_history[state_pages[:_LIVE_ROWS, 0].long()] = previous.to(device=device, dtype=dtype)
        else:
            assert metadata_addresses == captured_metadata
            assert slot_table[1, accepted[1]].item() == state_pages[1, accepted[1]].item() == _REUSED_PAGE
            assert spec.init_state_indices[:_LIVE_ROWS, 0].cpu().tolist() == [4, 6]

        graph.replay()
        if step == 0:
            assert slot_table[0, 2].item() == state_pages[0, 2].item() == _REUSED_PAGE
            assert not torch.equal(keys[_REUSED_PAGE], keys[4])
            assert not torch.equal(values[_REUSED_PAGE], values[4])
            assert not torch.equal(state[_REUSED_PAGE], state[4])

        last_node = torch.tensor(accepted, dtype=torch.int64, device=device)
        path = torch.full((_LIVE_ROWS, _DRAFT_DEPTH), -1, dtype=torch.int64, device=device)
        path[:, 0] = last_node
        sampled = torch.full_like(last_node, 2, dtype=torch.int32)
        acceptance = TreeAcceptance(path, sampled, last_node, torch.ones_like(last_node, dtype=torch.bool))
        with model_state.tree_sampling(SimpleNamespace(input_batch=input_batch)):
            input_batch.tree_acceptance = acceptance
            committer.commit(idx_mapping, acceptance, num_rejected=width - sampled, input_batch=input_batch)
            model_state.postprocess_state(idx_mapping, sampled)
        assert input_batch.tree_acceptance is None
        cursor = model_state.num_accepted_tokens_gpu[:_LIVE_ROWS].cpu()
        assert cursor.tolist() == [node + 1 for node in accepted]
        assert prev_sampled.cpu().tolist() == [2, 2, 0]
        torch.testing.assert_close(prev_path[:_LIVE_ROWS, :_DRAFT_DEPTH].cpu(), path.cpu().to(torch.int32))
        assert positions.view(_LIVE_ROWS, width).cpu().tolist() == [[prefix, prefix + 1, -1, -1]] * _LIVE_ROWS

        for request, node in enumerate(accepted):
            # Independent linear decode forced through the root and accepted sibling.
            for token in token_ids[request, [0, node]]:
                current = embedding[token].float()
                value = previous[request] + current
                linear_state[request] += 0.5 * (value - linear_state[request])
                previous[request] = current
                linear_keys[request].append(current.to(dtype))
                linear_values[request].append(value.to(dtype))

            pages = block_table[request, : prefix + 2].long()
            actual_k = keys[pages, 0].cpu()
            actual_v = values[pages, 0].cpu()
            expected_k = torch.stack(linear_keys[request])
            expected_v = torch.stack(linear_values[request])
            torch.testing.assert_close(actual_k, expected_k, rtol=0, atol=0)
            torch.testing.assert_close(actual_v, expected_v, rtol=0, atol=0)

            page = gdn_pages[request][cursor[request].item() - 1]
            expected_state = torch.zeros((1, _HEAD_DIM, _HEAD_DIM))
            expected_state[0, :, 0] = linear_state[request]
            torch.testing.assert_close(state[page].cpu(), expected_state, rtol=0, atol=0)
            accepted_output = output[request * width + 1, 0].cpu()
            torch.testing.assert_close(accepted_output, linear_state[request].to(dtype), rtol=0, atol=0)
            next_token = _greedy_token(actual_k, actual_v, accepted_output)
            assert next_token == _greedy_token(expected_k, expected_v, linear_state[request])
            next_tokens[request] = next_token
