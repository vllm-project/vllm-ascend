# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 history preparation must not perform context-dependent lookups."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_ascend.attention import dsa_v41
from vllm_ascend.models.deepseek_v41.engram import model_state as deepseek_v41
from vllm_ascend.ops.triton import engram_lookback
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.model_states.default import AscendModelState


class EngramModel(torch.nn.Module):
    token_lookback_depth = 3

    def __init__(self):
        super().__init__()
        self.buffers_for_graph = {
            "engram_lookups": {0: torch.zeros(8, 9)},
            "engram_mask": torch.zeros(8, dtype=torch.bool),
        }
        self.prepare_engram_inputs = Mock(return_value=self.buffers_for_graph)

    def prime_engram_v2_graph_inputs(self, num_tokens):
        return self.buffers_for_graph

    def prepare_engram_graph_inputs(self, num_tokens):
        return self.buffers_for_graph

    def forward(self, **kwargs):
        return kwargs


@pytest.fixture
def state(monkeypatch, request):
    def init(self, config, model, encoder_cache, device):
        self.vllm_config = config
        self.model = model
        self.max_num_reqs = 4

    monkeypatch.setattr(AscendModelState, "__init__", init)
    monkeypatch.setattr(DefaultModelState, "prepare_inputs", lambda *args: {})
    monkeypatch.setattr(DefaultModelState, "prepare_dummy_inputs", lambda *args: {})
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=getattr(request, "param", 1))
    )
    return deepseek_v41.EngramModelState(config, EngramModel(), None, torch.device("cpu"))


def batch():
    return SimpleNamespace(
        num_tokens=3,
        is_dummy=False,
        num_tokens_after_padding=8,
        num_reqs=2,
        input_ids=torch.arange(8, dtype=torch.int32),
        positions=torch.arange(8),
        idx_mapping=torch.tensor([2, 0]),
        query_start_loc=torch.tensor([0, 1, 3, 8, 8], dtype=torch.int32),
    )


def test_history_preparation_defers_lookup_and_excludes_padding(state, monkeypatch):
    # CPU-only CI uses a Triton stub without numeric helpers.
    monkeypatch.setattr(deepseek_v41, "triton", SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()))
    launch = Mock()
    kernel = Mock()
    kernel.__getitem__ = Mock(return_value=launch)
    monkeypatch.setattr(engram_lookback, "_gather_lookback_kernel", kernel)
    reqs = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=torch.arange(32).reshape(4, 8)),
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([5, 0, 2, 0])),
    )
    inputs = state.prepare_inputs(batch(), reqs)
    state.model.prepare_engram_inputs.assert_not_called()
    assert inputs["lookback_token_ids"] is state.lookback_token_ids
    assert state.lookback_token_ids.shape == (4, 3)
    assert state.lookback_token_ids.dtype == torch.int32
    args, kwargs = launch.call_args
    assert args[0] is state.lookback_token_ids
    assert args[2] is reqs.num_computed_tokens.gpu
    assert args[3] is reqs.all_token_ids.gpu
    assert args[5] == 2
    assert kwargs == {"DEPTH": 3, "BLOCK_DEPTH": 4}

    # Eager model entry is inside the runner's forward context.
    state.model(**inputs)
    call = state.model.prepare_engram_inputs.call_args
    assert call.kwargs["input_ids"].numel() == 3
    assert call.kwargs["positions"].numel() == 3
    assert call.kwargs["padded_tokens"] == 8
    torch.testing.assert_close(call.kwargs["query_start_loc"], torch.tensor([0, 1, 3], dtype=torch.int32))
    assert call.kwargs["lookback_token_ids"] is state.lookback_token_ids
    assert "block_table" not in call.kwargs
    # The eager hook consumes the pending preparation before any subsequent forward.
    assert not state.has_pending_engram
    state.model(**inputs)
    state.model.prepare_engram_inputs.assert_called_once()


def test_idle_rank_defers_collective_without_reading_request_history(state, monkeypatch):
    from vllm_ascend.worker.v2 import aclgraph_utils as graph_mod

    kernel = Mock()
    monkeypatch.setattr(engram_lookback, "_gather_lookback_kernel", kernel)
    state.kvpp_is_dummy_run = True
    state.lookback_token_ids.fill_(42)
    inputs = state.prepare_inputs(batch(), None)
    state.model.prepare_engram_inputs.assert_not_called()
    assert torch.all(state.lookback_token_ids == -1)
    assert state.has_pending_engram
    assert state._engram_inputs["force_dummy"] is True

    parent_replay = Mock()

    def replay(_self, model, model_inputs):
        assert model_inputs["engram_mask"] is state.model.buffers_for_graph["engram_mask"]
        parent_replay()

    manager = graph_mod.ModelAclGraphManager.__new__(graph_mod.ModelAclGraphManager)
    manager.use_breakable_cg = True
    manager.model_runner = SimpleNamespace(model_state=state, device_metadata=Mock())
    monkeypatch.setattr(graph_mod.ModelCudaGraphManager, "run_pw_graph", replay)

    manager.run_pw_graph(state.model, inputs)

    state.model.prepare_engram_inputs.assert_called_once()
    assert state.model.prepare_engram_inputs.call_args.kwargs["query_start_loc"] is None
    assert state.model.prepare_engram_inputs.call_args.kwargs["force_dummy"] is True
    assert not state.has_pending_engram
    parent_replay.assert_called_once_with()
    assert inputs["engram_mask"] is state.model.buffers_for_graph["engram_mask"]


def test_capture_discards_pending_lookup_and_resets_history(state):
    state.kvpp_is_dummy_run = True
    state.prepare_inputs(batch(), None)
    state.lookback_token_ids.fill_(42)
    result = state.prepare_dummy_inputs(2, 8)
    state.model(**result)
    state.model.prepare_engram_inputs.assert_not_called()
    assert torch.all(state.lookback_token_ids == -1)
    assert result["lookback_token_ids"] is state.lookback_token_ids


def test_model_selects_ascend_state():
    from vllm_ascend.models.deepseek_v41.model import AscendDeepseekV41LLMForCausalLM

    model = AscendDeepseekV41LLMForCausalLM.__new__(AscendDeepseekV41LLMForCausalLM)
    assert model.get_model_state_cls() is deepseek_v41.EngramModelState


def test_eager_hook_forwards_lookup_events(state):
    state.kvpp_is_dummy_run = True
    events = {0: object()}
    state.model.prepare_engram_inputs.return_value = dict(state.model.buffers_for_graph, engram_pending=events)
    inputs = state.prepare_inputs(batch(), None)
    result = state.model(**inputs)
    assert result["engram_pending"] is events
    assert not state.has_pending_engram
    assert "engram_pending" not in state.model(**inputs)
    state.model.prepare_engram_inputs.assert_called_once()


@pytest.mark.parametrize("state", [1, 2, 4], indirect=True)
@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
def test_replay_metadata_follows_local_segments_and_preserves_global_history(state, mode, monkeypatch):
    state._replay_start_np[:] = [11, 22, 33, 44]
    state._replay_groups = (128, torch.empty(0, dtype=torch.int32))
    pcp_enabled = state.vllm_config.parallel_config.prefill_context_parallel_size > 1
    local_capacity = 8 if pcp_enabled else 4
    # Reordered, duplicated global indices model PCP's local segments.
    mapping = np.array([3, 1, 3, 1, 0, 2, 0, 2] if pcp_enabled else [3, 1, 0])
    if pcp_enabled and mode == CUDAGraphMode.FULL:
        mapping = np.array([3, 1, 3, 1, 0, 0, 2])
    is_prefilling = np.ones(mapping.size, dtype=np.bool_)
    if not pcp_enabled or mode == CUDAGraphMode.FULL:
        is_prefilling[-1] = False
    batch = SimpleNamespace(
        num_reqs=mapping.size,
        num_reqs_after_padding=local_capacity,
        is_prefilling_np=is_prefilling,
        idx_mapping_np=mapping,
    )

    def prepare_attn(self, *args, model_specific_attn_metadata=None, **kwargs):
        return {"replay_start": model_specific_attn_metadata.replay_start}

    monkeypatch.setattr(AscendModelState, "prepare_attn", prepare_attn)
    # Stale metadata and FULL padding must be cleared on every preparation.
    state._replay_start.np.fill(-1)
    result = state.prepare_attn(batch, mode, (), torch.empty((0, 1), dtype=torch.int32), [], None)
    expected = np.where(is_prefilling, state._replay_start_np[mapping], 0)
    if mode == CUDAGraphMode.FULL:
        expected = np.pad(expected, (0, local_capacity - mapping.size))
    torch.testing.assert_close(result["replay_start"], torch.from_numpy(expected))
    assert state._replay_start_np.tolist() == [11, 22, 33, 44]
    assert state.lookback_token_ids.shape == (4, 3)


def _build_replay_swa_env(state, monkeypatch, *, backend, bounded_replay=True):
    config = state.vllm_config
    config.attention_config = SimpleNamespace(backend=backend)
    config.parallel_config.tensor_parallel_size = 1
    config.scheduler_config = SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=4)
    config.cache_config = SimpleNamespace(cache_dtype="auto", swa_bounded_replay=bounded_replay)
    config.model_config = SimpleNamespace(
        architectures=["DeepseekV41ForCausalLM"],
        max_model_len=384,
        hf_text_config=SimpleNamespace(sliding_window=128, num_attention_heads=64, head_dim=512, index_topk=512),
    )
    state.model_config = config.model_config
    if not isinstance(getattr(type(state), "max_model_len", None), property):
        state.max_model_len = 384
    state.decoder_replay = None
    state.device = torch.device("cpu")
    monkeypatch.setattr("vllm_ascend.worker.v2.model_states.default.get_ascend_config", SimpleNamespace)
    monkeypatch.setattr(dsa_v41, "get_cos_and_sin_dsa", lambda positions, use_cache: (positions, None))
    params = dsa_v41.SlidingWindowManager.Params(sliding_window=128, bounded_replay=bounded_replay)
    layer = SimpleNamespace(
        layer_config=SimpleNamespace(
            manager_cls=dsa_v41.SlidingWindowManager, manager_config=SimpleNamespace(params=params)
        )
    )
    monkeypatch.setattr(dsa_v41.AscendDSAV41SWAMetadataBuilder, "_resolve_cache_layer", lambda self: layer)
    spec = SimpleNamespace(tokens_per_state=1, num_states=128, block_size=128)
    builder = dsa_v41.AscendDSAV41SWAMetadataBuilder(spec, [], config, torch.device("cpu"))
    group = SimpleNamespace(
        layer_names=["swa"],
        metadata_builders=[builder],
        get_metadata_builder=lambda i: builder,
        build_metadata=builder.build,
    )
    cache = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_specs={"swa": spec},
                prefix_cacheable=not bounded_replay,
                prefix_replay_tokens=128 if bounded_replay else 0,
            ),
            SimpleNamespace(kv_cache_specs={}, prefix_cacheable=True, prefix_replay_tokens=0),
        ],
        global_kv_cache_groups=None,
    )

    def pad_slots(slots, stride, groups, offsets, positions, starts, window, pad, **kwargs):
        for i in range(2):
            row = offsets[i]
            if starts[i] > 0 and starts[i] <= positions[row] < starts[i] + window:
                slots[groups, row] = pad

    monkeypatch.setattr(deepseek_v41, "_pad_v2_replayed_slots_kernel", {(2,): pad_slots})
    return builder, group, cache


def _make_replay_swa_step_inputs(computed: int, mode: CUDAGraphMode, *, replaying: bool = True):
    offsets = np.array([0, 1, 2, 2, 2], dtype=np.int32)
    padded = 2
    if mode == CUDAGraphMode.FULL:
        runner = object.__new__(NPUModelRunner)
        runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
        offsets, padded = runner._pad_query_start_loc_for_fia(4, 4, 2, offsets, mode, 4, uniform_query_len=1)
        assert offsets.tolist() == [0, 1, 2, 3, 4]
    seq_lens = torch.tensor([computed + 1, 129, 0, 0], dtype=torch.int32)
    inputs = SimpleNamespace(
        num_reqs=2,
        num_tokens=2,
        num_reqs_after_padding=padded,
        num_tokens_after_padding=4 if mode != CUDAGraphMode.NONE else 2,
        idx_mapping_np=np.array([1, 0]),
        is_prefilling_np=np.array([replaying, False]),
        prefill_runs_as_decode_np=np.array([replaying, False]),
        max_query_len=1,
        query_start_loc_np=offsets,
        query_start_loc=torch.from_numpy(offsets),
        seq_lens=seq_lens,
        seq_lens_np=seq_lens.numpy(),
        positions=torch.tensor([computed, 128, 0, 0]),
        dcp_local_seq_lens=None,
        attn_state=None,
        is_dummy=False,
    )
    slots = torch.tensor([[4, 5, -1, -1], [6, 7, -1, -1]])
    return inputs, slots, padded


@pytest.mark.parametrize(
    "backend,computed,mode,visible",
    [
        (AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41, 255, CUDAGraphMode.FULL, [[128], [128], [128], [128]]),
        (AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41, 128, CUDAGraphMode.FULL, [[1], [128], [128], [128]]),
        (None, 255, CUDAGraphMode.FULL, [[128], [128]]),
        (None, 128, CUDAGraphMode.FULL, [[1], [128]]),
        (AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41, 128, CUDAGraphMode.NONE, [[1], [128]]),
        (AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41, 128, CUDAGraphMode.PIECEWISE, [[1], [128]]),
    ],
)
def test_replay_swa_metadata_and_cacheable_slots(state, monkeypatch, backend, computed, mode, visible):
    builder, group, cache = _build_replay_swa_env(state, monkeypatch, backend=backend, bounded_replay=True)
    state._replay_start_np[:2] = [77, 128]  # Only the prompt still replays.
    inputs, slots, padded = _make_replay_swa_step_inputs(computed, mode, replaying=True)
    swa = state.prepare_attn(inputs, mode, (torch.ones(4, 3),), slots, [[group], []], cache)["swa"]
    assert (swa.num_actual_reqs, swa.num_actual_tokens, swa.num_reqs, swa.num_input_tokens) == (2, 2, padded, padded)
    assert (swa.num_prefills, swa.num_decodes) == (0, 2)
    assert swa.flat_slot_mapping.tolist() == [4, 5, -1, -1][:padded]
    assert slots[1].tolist() == [-1, 7, -1, -1]
    assert (None if swa.ori_topk_length is None else swa.ori_topk_length.tolist()) == visible
    if backend is AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41 and mode == CUDAGraphMode.FULL:
        assert builder._replay_window_lengths is not None
        assert swa.ori_topk_length is not None
        assert swa.ori_topk_length.data_ptr() == builder._replay_window_lengths.data_ptr()
    elif backend is None:
        assert builder._replay_window_lengths is None


def test_flashinfer_full_graph_replay_window_buffer_lifecycle(state, monkeypatch):
    from vllm_ascend.models.deepseek_v41.flashinfer import mla as flashinfer_mla

    backend = AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41
    builder, group, cache = _build_replay_swa_env(state, monkeypatch, backend=backend, bounded_replay=True)
    assert builder._replay_window_lengths is not None
    expected_ptr = builder._replay_window_lengths.data_ptr()

    # 1. Ordinary FULL step (or capture step) without active replay exposes the
    #    persistent fixed-address buffer filled with the full window.
    state._replay_start_np[:] = 0
    inputs, slots, _ = _make_replay_swa_step_inputs(200, CUDAGraphMode.FULL, replaying=False)
    swa = state.prepare_attn(inputs, CUDAGraphMode.FULL, (torch.ones(4, 3),), slots, [[group], []], cache)["swa"]
    assert swa.ori_topk_length is not None
    assert swa.ori_topk_length.data_ptr() == expected_ptr
    assert swa.ori_topk_length.tolist() == [[128], [128], [128], [128]]

    # 2. Short-window replay FULL step updates the same fixed address in place
    #    and preserves that exact data_ptr() through FlashInferPackedCacheOps.
    state._replay_start_np[:2] = [77, 128]
    inputs, slots, _ = _make_replay_swa_step_inputs(128, CUDAGraphMode.FULL, replaying=True)
    swa = state.prepare_attn(inputs, CUDAGraphMode.FULL, (torch.ones(4, 3),), slots, [[group], []], cache)["swa"]
    assert swa.ori_topk_length is not None
    assert swa.ori_topk_length.data_ptr() == expected_ptr
    assert swa.ori_topk_length.tolist() == [[1], [128], [128], [128]]
    assert slots[1].tolist() == [-1, 7, -1, -1]

    ops = flashinfer_mla.FlashInferPackedCacheOps(state.vllm_config)
    q = torch.zeros(4, 64, 512, dtype=torch.bfloat16)
    ori_kv = torch.empty(2, 128, 1, 528, dtype=torch.uint8)
    op = Mock(return_value=(torch.ones_like(q), None))
    monkeypatch.setattr(flashinfer_mla, "load_sparse_mla", Mock(return_value=op))
    layer_meta = SimpleNamespace(swa=swa, attention=None, positions=swa.positions)
    ops.run_sparse_mla(
        q,
        ori_kv,
        None,
        layer_meta,
        None,
        window_size=128,
        sinks=torch.zeros(64),
        softmax_scale=512**-0.5,
    )
    op_lengths = op.call_args.kwargs["ori_topk_length"]
    assert op_lengths.data_ptr() == expected_ptr
    assert op_lengths.tolist() == [[1], [128], [128], [128]]

    # 3. Full-window replay FULL step keeps the same fixed address and protects
    #    replayed cacheable slots from overwrite.
    inputs, slots, _ = _make_replay_swa_step_inputs(255, CUDAGraphMode.FULL, replaying=True)
    swa = state.prepare_attn(inputs, CUDAGraphMode.FULL, (torch.ones(4, 3),), slots, [[group], []], cache)["swa"]
    assert swa.ori_topk_length is not None
    assert swa.ori_topk_length.data_ptr() == expected_ptr
    assert swa.ori_topk_length.tolist() == [[128], [128], [128], [128]]
    assert slots[1].tolist() == [-1, 7, -1, -1]

    # 4. After a short-window replay, the next ordinary FULL step resets stale
    #    short lengths back to the full window at the same fixed address.
    inputs, slots, _ = _make_replay_swa_step_inputs(128, CUDAGraphMode.FULL, replaying=True)
    swa = state.prepare_attn(inputs, CUDAGraphMode.FULL, (torch.ones(4, 3),), slots, [[group], []], cache)["swa"]
    assert swa.ori_topk_length.tolist() == [[1], [128], [128], [128]]
    state._replay_start_np[:] = 0
    inputs, slots, _ = _make_replay_swa_step_inputs(200, CUDAGraphMode.FULL, replaying=False)
    swa = state.prepare_attn(inputs, CUDAGraphMode.FULL, (torch.ones(4, 3),), slots, [[group], []], cache)["swa"]
    assert swa.ori_topk_length is not None
    assert swa.ori_topk_length.data_ptr() == expected_ptr
    assert swa.ori_topk_length.tolist() == [[128], [128], [128], [128]]

    # 5. Ordinary eager/piecewise steps without replay leave ori_topk_length as None.
    for eager_mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE):
        inputs, slots, _ = _make_replay_swa_step_inputs(200, eager_mode, replaying=False)
        swa = state.prepare_attn(inputs, eager_mode, (torch.ones(4, 3),), slots, [[group], []], cache)["swa"]
        assert swa.ori_topk_length is None

    # 6. Disabling bounded_replay skips buffer allocation and leaves FULL steps at None.
    state._replay_groups = None
    disabled_builder, disabled_group, disabled_cache = _build_replay_swa_env(
        state, monkeypatch, backend=backend, bounded_replay=False
    )
    assert disabled_builder._replay_window_lengths is None
    inputs, slots, _ = _make_replay_swa_step_inputs(200, CUDAGraphMode.FULL, replaying=False)
    swa = state.prepare_attn(
        inputs, CUDAGraphMode.FULL, (torch.ones(4, 3),), slots, [[disabled_group], []], disabled_cache
    )["swa"]
    assert swa.ori_topk_length is None


def test_full_graph_replay_metadata_is_padded_and_inactive_without_replay(monkeypatch):
    """FULL graph metadata must cover padded rows and skip inactive replay."""

    class Buffer:
        def __init__(self, size):
            self.np = np.zeros(size, dtype=np.int32)
            self.gpu = torch.zeros(size, dtype=torch.int32)
            self.copy_count = 0

        def copy_to_gpu(self, count):
            self.copy_count += 1
            self.gpu[:count].copy_(torch.from_numpy(self.np[:count]))

    captured = {}

    def fake_prepare_attn(self, *args, **kwargs):
        captured["model_specific_attn_metadata"] = kwargs.get("model_specific_attn_metadata")
        return {}

    monkeypatch.setattr(AscendModelState, "prepare_attn", fake_prepare_attn)
    state = object.__new__(deepseek_v41.EngramModelState)
    state.decoder_replay = None
    state._replay_groups = (128, torch.empty(0, dtype=torch.int32))
    state._replay_start_np = np.zeros(4, dtype=np.int32)
    state._replay_start = Buffer(8)
    state.decoder_replay_state = None

    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=8,
        is_prefilling_np=np.array([True]),
        idx_mapping_np=np.array([0], dtype=np.int32),
    )
    state.prepare_attn(
        batch,
        CUDAGraphMode.FULL,
        (),
        torch.empty((0, 1), dtype=torch.int32),
        [],
        None,
    )

    assert state._replay_start.gpu.shape == (8,)
    assert torch.count_nonzero(state._replay_start.gpu) == 0
    assert state._replay_start.copy_count == 0
    assert captured["model_specific_attn_metadata"] is None


def test_decoder_replay_upload_skips_initialized_full_graph_steps(monkeypatch):
    """Skip _replay_start H2D copy when decoder_replay_state is already initialized on FULL/capture."""

    class Buffer:
        def __init__(self, size):
            self.np = np.zeros(size, dtype=np.int32)
            self.gpu = torch.zeros(size, dtype=torch.int32)
            self.copy_count = 0

        def copy_to_gpu(self, count):
            self.copy_count += 1
            self.gpu[:count].copy_(torch.from_numpy(self.np[:count]))

    class StubDecoderReplayState:
        def __init__(self):
            self.slots = None
            self.calls = []

        def prepare(self, inputs, mode, *, for_capture=False):
            self.calls.append((inputs.encoder_replay_start.clone(), mode, for_capture))
            if self.slots is None:
                self.slots = torch.empty(1, dtype=torch.int32)

    captured = {}

    def fake_prepare_attn(self, *args, **kwargs):
        captured["model_specific_attn_metadata"] = kwargs.get("model_specific_attn_metadata")
        return {}

    monkeypatch.setattr(AscendModelState, "prepare_attn", fake_prepare_attn)
    state = object.__new__(deepseek_v41.EngramModelState)
    state.decoder_replay = None
    state.pcp_manager = None
    state.pcp_context = None
    state.device_metadata = None
    state._replay_groups = (128, torch.empty(0, dtype=torch.int32))
    state._replay_start_np = np.zeros(4, dtype=np.int32)
    state._replay_start = Buffer(8)
    state.decoder_replay_state = StubDecoderReplayState()
    state.vllm_config = SimpleNamespace()

    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=8,
        is_prefilling_np=np.array([False]),
        idx_mapping_np=np.array([0], dtype=np.int32),
        is_dummy=False,
    )
    slots = torch.empty((0, 1), dtype=torch.int32)

    # 1. Uninitialized decoder_replay_state (slots is None) still uploads once for warmup.
    state.prepare_attn(batch, CUDAGraphMode.FULL, (), slots, [], None)
    assert state._replay_start.copy_count == 1
    assert state.decoder_replay_state.slots is not None
    assert state.decoder_replay_state.calls[-1][0].shape == (8,)

    # 2. Initialized decoder_replay_state on FULL decode with no replay skips H2D copy.
    state.prepare_attn(batch, CUDAGraphMode.FULL, (), slots, [], None)
    assert state._replay_start.copy_count == 1
    assert captured["model_specific_attn_metadata"] is None

    # 3. Initialized decoder_replay_state during graph capture also skips H2D copy.
    state.prepare_attn(batch, CUDAGraphMode.NONE, (), slots, [], None, for_capture=True)
    assert state._replay_start.copy_count == 1

    # 4. Eager mode (NONE, not for_capture) still uploads for decoder replay compaction.
    state.prepare_attn(batch, CUDAGraphMode.NONE, (), slots, [], None, for_capture=False)
    assert state._replay_start.copy_count == 2

    # 5. Active prefix replay on FULL mode uploads padded boundaries and attaches metadata.
    state._replay_start_np[0] = 12
    replay_batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=8,
        is_prefilling_np=np.array([True]),
        idx_mapping_np=np.array([0], dtype=np.int32),
        is_dummy=False,
    )
    state.prepare_attn(replay_batch, CUDAGraphMode.FULL, (), slots, [], None)
    assert state._replay_start.copy_count == 3
    assert captured["model_specific_attn_metadata"] is not None
    expected = torch.tensor([12, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    torch.testing.assert_close(state.decoder_replay_state.calls[-1][0], expected)
