# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.worker.utils import AttentionGroup

import vllm_ascend._310p.worker.v2.model_runner as model_runner_module
from vllm_ascend._310p.worker.v2.block_table import Ascend310PBlockTables
from vllm_ascend._310p.worker.v2.model_runner import NPUModelRunner310V2
from vllm_ascend._310p.worker.v2.model_state import (
    Ascend310PMambaHybridModelState,
    Ascend310PModelState,
)
from vllm_ascend._310p.worker.v2.rejection_sampler import RejectionSampler310V2
from vllm_ascend._310p.worker.v2.sampler import Ascend310PSampler
from vllm_ascend._310p.worker.v2.states import Ascend310PStagedWriteTensor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.model_states.default import AscendModelState
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import _apply_top_k_top_p_pytorch

pytestmark = pytest.mark.usefixtures("sampling_kernel_overrides", "cpu_top_k_top_p")


@pytest.fixture
def cpu_top_k_top_p(monkeypatch):
    """Run CPU sampler assertions with the reference filtering implementation."""
    monkeypatch.setattr(
        "vllm_ascend._310p.worker.v2.sampler.apply_top_k_top_p",
        _apply_top_k_top_p_pytorch,
    )


def _add_request(sampler, req_idx, prompt_len, sampling_params):
    """Call ``Ascend310PSampler.add_request`` across vLLM versions.

    vLLM main (#56497) dropped the ``prompt_len`` argument.
    """
    sampler.add_request(req_idx, sampling_params)


def _make_vllm_config(**overrides):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            is_multimodal_model=False,
            is_hybrid=False,
            use_mla=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


def test_runner_binds_materialized_kv_cache(monkeypatch) -> None:
    from vllm_ascend.patch.worker import patch_attn_utils, patch_bind_kv_cache

    attn_name = "model.layers.0.self_attn"
    mamba_name = "model.layers.1.linear_attn"
    attn_cache = (torch.zeros(2, 4), torch.zeros(2, 4))
    mamba_cache = [torch.zeros(2, 4), torch.zeros(2, 4)]
    caches = {attn_name: attn_cache, mamba_name: mamba_cache}
    layers = {
        attn_name: SimpleNamespace(kv_cache=None),
        mamba_name: SimpleNamespace(kv_cache=None),
    }

    assert model_runner_module.bind_kv_cache_to_layers is patch_bind_kv_cache.bind_kv_cache_to_layers
    assert model_runner_module.bind_kv_cache_to_layers is patch_attn_utils.bind_kv_cache_to_layers
    assert not hasattr(model_runner_module, "bind_kv_cache")

    runner = MagicMock()
    runner.device = torch.device("cpu")
    runner.max_model_len = 512
    runner.speculator = None
    runner.compilation_config.static_forward_context = layers
    runner._allocate_kv_cache_tensors.return_value = caches
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=256), uses_slot_mapping=True)],
        needs_kv_cache_zeroing=False,
    )

    monkeypatch.setattr(model_runner_module, "init_attn_backend", Mock(return_value=([], MagicMock(), [128])))
    monkeypatch.setattr(model_runner_module, "Ascend310PBlockTables", Mock())
    monkeypatch.setattr(model_runner_module, "initialize_mamba_ssu_backend", Mock())
    monkeypatch.setattr(model_runner_module, "ModelAclGraphManager310", Mock())
    monkeypatch.setattr(model_runner_module, "check_attention_cp_compatibility", Mock())
    monkeypatch.setattr(model_runner_module, "get_shared_kv_cache_layers", Mock(return_value={}))
    monkeypatch.setattr(model_runner_module, "get_kv_connector", Mock())

    NPUModelRunner310V2.initialize_kv_cache(runner, kv_cache_config)

    assert runner.kv_caches == [attn_cache, mamba_cache]
    assert runner.kv_caches[0] is attn_cache
    assert runner.kv_caches[1] is mamba_cache
    assert all(layers[name].kv_cache is cache for name, cache in caches.items())


def test_config_accepts_prefix_caching() -> None:
    """310P MRv2 supports APC; gate must not reject enable_prefix_caching."""
    config = _make_vllm_config()
    config.cache_config.enable_prefix_caching = True
    NPUModelRunner310V2._validate_config(config)


def test_config_accepts_tensor_parallelism() -> None:
    NPUModelRunner310V2._validate_config(_make_vllm_config())


@pytest.mark.parametrize(
    ("has_mamba", "uses_eagle_block_drop", "num_spec_tokens", "expected"),
    [
        (True, True, 2, True),
        (True, True, 1, False),
        (True, False, 2, False),
        (False, True, 2, False),
        (True, True, 0, False),
    ],
)
def test_kv_zeroing_uses_narrow_310p_gate(
    has_mamba: bool,
    uses_eagle_block_drop: bool,
    num_spec_tokens: int,
    expected: bool,
) -> None:
    runner = object.__new__(NPUModelRunner310V2)
    runner.speculative_config = (
        SimpleNamespace(
            num_speculative_tokens=num_spec_tokens,
            use_eagle_block_drop=lambda: uses_eagle_block_drop,
            uses_target_hidden_states=uses_eagle_block_drop,
            method="eagle",
        )
        if num_spec_tokens
        else None
    )
    kv_cache_config = SimpleNamespace(
        has_mamba_layers=has_mamba,
        kv_cache_groups=[SimpleNamespace(is_eagle_group=uses_eagle_block_drop)],
    )

    assert runner._needs_kv_cache_zeroing_310p(kv_cache_config) is expected


def test_update_requests_filters_unneeded_upstream_zeroing() -> None:
    runner = object.__new__(NPUModelRunner310V2)
    runner.speculative_config = None
    runner.kv_cache_config = SimpleNamespace(
        has_mamba_layers=True,
        kv_cache_groups=[SimpleNamespace(is_eagle_group=False)],
    )
    scheduler_output = SimpleNamespace(
        kv_cache_block_copies=None,
        new_block_ids_to_zero=[1, 2, 3],
    )

    with patch.object(NPUModelRunner, "update_requests") as update_requests:
        runner.update_requests(scheduler_output)

    assert scheduler_output.new_block_ids_to_zero is None
    update_requests.assert_called_once_with(scheduler_output)


def test_config_accepts_qwen3_vl_multimodal_mrope() -> None:
    """Qwen3-VL is multimodal + MRoPE; 310P MRv2 must allow it."""
    config = _make_vllm_config()
    config.model_config.is_multimodal_model = True
    config.model_config.uses_mrope = True
    NPUModelRunner310V2._validate_config(config)


def test_config_accepts_qwen35_hybrid() -> None:
    """Qwen3.5 is hybrid + multimodal + MRoPE; 310P MRv2 must allow it."""
    config = _make_vllm_config()
    config.model_config.is_hybrid = True
    config.model_config.is_multimodal_model = True
    config.model_config.uses_mrope = True
    NPUModelRunner310V2._validate_config(config)


def test_310p_hybrid_model_state_keeps_ascend_hybrid_behavior() -> None:
    assert issubclass(Ascend310PMambaHybridModelState, AscendMambaHybridModelState)


def test_310p_v2_does_not_advertise_shared_kv_backing() -> None:
    assert NPUModelRunner310V2.supports_standardized_shared_kv_backing is False


def test_310p_hybrid_postprocess_filters_padding_indices() -> None:
    state = object.__new__(Ascend310PMambaHybridModelState)
    state.num_accepted_tokens_gpu = torch.zeros(4, dtype=torch.int32)
    state._num_accepted_tokens_cpu = np.zeros(4, dtype=np.int32)
    state._align_mode = False
    state.prefix_caching = False
    state.recoverssm = None
    idx_mapping = torch.tensor([0, -1, 2], dtype=torch.int32)

    state.postprocess_state(idx_mapping, num_sampled=3)
    np.testing.assert_array_equal(state._num_accepted_tokens_cpu, np.array([3, 0, 3, 0], dtype=np.int32))

    num_sampled = torch.tensor([2, 9, 4], dtype=torch.int32)
    state.postprocess_state(idx_mapping, num_sampled=num_sampled)
    np.testing.assert_array_equal(state._num_accepted_tokens_cpu, np.array([2, 0, 4, 0], dtype=np.int32))


def test_310p_hybrid_model_state_initializes_full_upstream_contract() -> None:
    state = object.__new__(Ascend310PMambaHybridModelState)
    state.max_num_reqs = 4
    state._align_mode = False
    state.prefix_caching = False
    recover_state = object()
    config = object()
    model = object()
    encoder_cache = object()
    device = torch.device("cpu")

    def init_parent(self, *_args):
        self.recoverssm = recover_state

    with (
        patch.object(AscendMambaHybridModelState, "__init__", side_effect=init_parent, autospec=True) as parent_init,
        patch.object(Ascend310PMambaHybridModelState, "_replace_310p_rope_state") as replace_rope,
        # CPU-only UT never registers PrivateUse1 hooks, so the pinned
        # staging allocation must be disabled here.
        patch(
            "vllm_ascend._310p.worker.v2.model_state.is_pin_memory_available",
            return_value=False,
        ),
    ):
        Ascend310PMambaHybridModelState.__init__(state, config, model, encoder_cache, device)
    parent_init.assert_called_once_with(state, config, model, encoder_cache, device)
    replace_rope.assert_called_once_with(encoder_cache)
    assert state.recoverssm is recover_state
    assert isinstance(state._capture_seq_lens_by_ptr, dict)


def test_init_model_state_routes_qwen35_hybrid_to_310p() -> None:
    """Qwen3.5 is_hybrid must select Ascend310PMambaHybridModelState on 310P."""
    from vllm_ascend.worker.v2.model_states import init_asecnd_model_state

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(is_hybrid=True),
    )
    model = MagicMock(spec=["forward"])  # no get_model_state_cls
    encoder_cache = object()
    device = torch.device("cpu")
    expected = object()

    with (
        patch(
            "vllm_ascend.worker.v2.model_states.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType._310P),
        ),
        patch(
            "vllm_ascend._310p.worker.v2.model_state.Ascend310PMambaHybridModelState",
            return_value=expected,
        ) as hybrid_cls,
    ):
        state = init_asecnd_model_state(vllm_config, model, encoder_cache, device)

    assert state is expected
    hybrid_cls.assert_called_once_with(vllm_config, model, encoder_cache, device)


def test_get_kv_cache_spec_restores_qwen35_linear_attn() -> None:
    """Qwen3.5 GDN layers may be omitted by upstream V2; 310P restores them."""
    runner = object.__new__(NPUModelRunner310V2)
    runner.device = torch.device("cpu")
    runner.vllm_config = object()
    restored = object()
    linear_layer = SimpleNamespace(get_kv_cache_spec=lambda _cfg: restored)
    runner.compilation_config = SimpleNamespace(
        static_forward_context={
            "model.layers.0.self_attn": object(),
            "model.layers.1.linear_attn": linear_layer,
            "model.layers.2.linear_attn": SimpleNamespace(get_kv_cache_spec=lambda _cfg: None),
        }
    )

    with patch.object(
        NPUModelRunner,
        "get_kv_cache_spec",
        return_value={"model.layers.0.self_attn": object()},
    ):
        specs = runner.get_kv_cache_spec()

    assert "model.layers.1.linear_attn" in specs
    assert specs["model.layers.1.linear_attn"] is restored
    assert "model.layers.2.linear_attn" not in specs


def test_kv_cache_allocation_qwen35_mamba_stays_nd() -> None:
    """Qwen3.5 hybrid Mamba/GDN state must stay ND (not FRACTAL_NZ)."""

    class FakeMambaSpec:
        block_size = 1
        page_size_bytes = 80
        shapes = [(4, 8), (2, 4)]
        dtypes = [torch.float16, torch.float16]

    spec = FakeMambaSpec()
    layer_name = "model.layers.1.linear_attn"
    kv_cache_config = SimpleNamespace(
        num_blocks=2,
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec, layer_names=[layer_name])],
        kv_cache_tensors=[
            SimpleNamespace(
                size=160,
                # Both supported versions use the #51718 layer descriptor.
                layers=[layer_name],
            )
        ],
    )
    runner = object.__new__(NPUModelRunner310V2)
    runner.device = torch.device("cpu")
    runner.cache_config = SimpleNamespace(cache_dtype="auto")
    runner.kernel_block_sizes = [1]
    runner.attn_groups = [[SimpleNamespace(backend=object, layer_names=[layer_name])]]

    with patch.object(model_runner_module, "MambaSpec", FakeMambaSpec):
        caches = runner._allocate_kv_cache_tensors(kv_cache_config, {})

    states = caches[layer_name]
    assert isinstance(states, list)
    assert len(states) == 2
    assert states[0].shape == (2, 4, 8)
    assert states[1].shape == (2, 2, 4)
    assert states[0].dtype == torch.float16
    assert states[0].untyped_storage().nbytes() == 160


def test_main_mamba_descriptor_allocates_private_per_layer_pages() -> None:
    class FakeMambaSpec:
        block_size = 1
        page_size_bytes = 80
        shapes = [(4, 8), (2, 4)]
        dtypes = [torch.float16, torch.float16]

    spec = FakeMambaSpec()
    layer_names = [
        "model.layers.1.linear_attn",
        "model.layers.3.linear_attn",
    ]
    kv_cache_config = SimpleNamespace(
        num_blocks=2,
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=spec,
                layer_names=layer_names,
            )
        ],
        kv_cache_tensors=[
            SimpleNamespace(
                size=4096,
                layers=layer_names,
            )
        ],
    )
    runner = object.__new__(NPUModelRunner310V2)
    runner.device = torch.device("cpu")
    runner.cache_config = SimpleNamespace(cache_dtype="auto")
    runner.kernel_block_sizes = [1]
    runner.attn_groups = [[SimpleNamespace(backend=object, layer_names=layer_names)]]

    with patch.object(model_runner_module, "MambaSpec", FakeMambaSpec):
        caches = runner._allocate_kv_cache_tensors(kv_cache_config, {})

    first_states = caches[layer_names[0]]
    second_states = caches[layer_names[1]]
    assert first_states[0].shape[0] == kv_cache_config.num_blocks
    assert second_states[0].shape[0] == kv_cache_config.num_blocks
    assert first_states[0].untyped_storage().data_ptr() != second_states[0].untyped_storage().data_ptr()
    assert first_states[0].untyped_storage().nbytes() == 160
    assert second_states[0].untyped_storage().nbytes() == 160


def test_runner_installs_310p_request_state() -> None:
    request_state = object()

    def init_common_runner(runner, vllm_config, device) -> None:
        del vllm_config
        runner.max_num_reqs = 4
        runner.max_model_len = 128
        runner.max_num_tokens = 32
        runner.num_speculative_steps = 0
        runner.vocab_size = 1024
        runner.device = device
        runner.input_buffers = SimpleNamespace()

    with (
        patch.object(
            NPUModelRunner,
            "__init__",
            autospec=True,
            side_effect=init_common_runner,
        ),
        patch.object(
            model_runner_module,
            "Ascend310PRequestState",
            return_value=request_state,
        ) as request_state_cls,
        patch.object(model_runner_module, "is_pin_memory_available", return_value=False),
    ):
        runner = NPUModelRunner310V2(_make_vllm_config(), torch.device("cpu"))

    assert runner.req_states is request_state
    request_state_cls.assert_called_once_with(
        max_num_reqs=4,
        max_model_len=128,
        max_num_batched_tokens=32,
        num_speculative_steps=0,
        vocab_size=1024,
        device=torch.device("cpu"),
    )


def test_prepare_inputs_dispatches_to_310p_implementation() -> None:
    runner = object.__new__(NPUModelRunner310V2)
    scheduler_output = MagicMock()
    batch_desc = MagicMock()
    expected = object()

    args: tuple[Any, ...] = (scheduler_output, MagicMock(), batch_desc)
    # vLLM main (#56456) added the trailing num_active_loras positional.
    args = (*args, 0)

    with patch.object(runner, "_prepare_inputs_310p", return_value=expected) as prepare_inputs_310p:
        result = runner.prepare_inputs(*args)

    assert result is expected
    prepare_inputs_310p.assert_called_once_with(scheduler_output, batch_desc)


def test_promote_mtp_spec_decoding_keeps_uniform_mtp_on_full_graph() -> None:
    """Uniform MTP promote to SpecDecoding; non-uniform stays eager-eligible."""
    from vllm_ascend.attention.attention_v1 import AscendAttentionState

    runner = object.__new__(NPUModelRunner310V2)
    runner.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=1)
    runner.decode_query_len = 2
    num_valid = np.array([1, 1], dtype=np.int32)

    # Helper: uniform verify must become SpecDecoding after #17461 ChunkedPrefill.
    assert (
        runner._promote_mtp_spec_decoding_attn_state(
            AscendAttentionState.ChunkedPrefill,
            num_reqs=2,
            num_scheduled_tokens=np.array([2, 2], dtype=np.int32),
            num_valid_tokens=num_valid,
        )
        == AscendAttentionState.SpecDecoding
    )
    # Helper: mixed lengths must not promote (remain ChunkedPrefill → eager).
    assert (
        runner._promote_mtp_spec_decoding_attn_state(
            AscendAttentionState.ChunkedPrefill,
            num_reqs=2,
            num_scheduled_tokens=np.array([2, 3], dtype=np.int32),
            num_valid_tokens=num_valid,
        )
        == AscendAttentionState.ChunkedPrefill
    )

    # Eager gate must call promote: uniform MTP + ChunkedPrefill → not force eager.
    runner.compilation_config = SimpleNamespace(
        cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: True),
    )
    runner.kv_cache_config = None
    runner.vllm_config = _make_vllm_config(speculative_config=runner.speculative_config)
    runner.req_states = SimpleNamespace(
        req_id_to_index={"r0": 0},
        num_computed_tokens_np=np.array([128], dtype=np.int32),
    )
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"r0": 2},
        scheduled_spec_decode_tokens={"r0": [7]},
        total_num_scheduled_tokens=2,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
    )
    with patch.object(
        model_runner_module,
        "build_attn_state",
        return_value=AscendAttentionState.ChunkedPrefill,
    ):
        assert runner._scheduler_output_needs_spec_eager(scheduler_output) is False


def test_post_update_cpu_matches_upstream_bookkeeping() -> None:
    idx_mapping_np = np.array([1, 0], dtype=np.int32)
    query_start_loc_np = np.array([0, 2, 4], dtype=np.int32)
    total_len = Ascend310PStagedWriteTensor(2, dtype=torch.int32, device=torch.device("cpu"))
    num_computed_tokens = Ascend310PStagedWriteTensor(2, dtype=torch.int32, device=torch.device("cpu"))
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(cpu=torch.zeros((2, 8), dtype=torch.int32)),
        last_sampled_tokens_cpu=torch.zeros((2, 1), dtype=torch.int64),
        total_len=total_len,
        num_computed_tokens_np=np.zeros(2, dtype=np.int32),
        num_computed_tokens_cpu=torch.zeros(2, dtype=torch.int32),
        num_computed_tokens=num_computed_tokens,
    )
    sampled_tokens = torch.tensor([[10, 11], [20, -1]], dtype=torch.int32)
    num_sampled = torch.tensor([2, 1], dtype=torch.int32)
    num_rejected = torch.tensor([0, 1], dtype=torch.int32)

    sampled_cpu = model_runner_module._post_update_cpu(
        idx_mapping_np,
        query_start_loc_np,
        req_states,
        sampled_tokens,
        num_sampled,
        num_rejected,
    )

    torch.testing.assert_close(sampled_cpu, num_sampled)
    np.testing.assert_array_equal(req_states.total_len.np, [1, 2])
    np.testing.assert_array_equal(req_states.num_computed_tokens_np, [1, 2])
    torch.testing.assert_close(req_states.last_sampled_tokens_cpu[:, 0], torch.tensor([20, 11]))
    torch.testing.assert_close(
        req_states.all_token_ids.cpu[1, :2],
        torch.tensor([10, 11], dtype=torch.int32),
    )
    req_states.total_len.apply_write()
    req_states.num_computed_tokens.apply_write()
    torch.testing.assert_close(req_states.total_len.gpu, torch.tensor([1, 2], dtype=torch.int32))
    torch.testing.assert_close(
        req_states.num_computed_tokens.gpu,
        torch.tensor([1, 2], dtype=torch.int32),
    )


def test_postprocess_sampled_keeps_last_token_on_device() -> None:
    runner = object.__new__(NPUModelRunner310V2)
    runner.device = torch.device("cpu")
    runner.is_last_pp_rank = False
    runner._postprocess_idx_mapping_np = np.array([1, 0], dtype=np.int32)
    runner._postprocess_query_start_loc_np = np.array([0, 2, 4], dtype=np.int32)
    runner.req_states = SimpleNamespace(
        num_computed_tokens_cpu=torch.zeros(2, dtype=torch.int32),
        last_sampled_tokens=torch.zeros((2, 1), dtype=torch.int64),
        last_sampled_tokens_cpu=torch.tensor([[20], [11]], dtype=torch.int64),
        next_prefill_tokens=torch.zeros(2, dtype=torch.int64),
    )
    runner.model_state = MagicMock()
    # Must allow attribute assignment for host-mirror publish in postprocess_sampled.
    runner.speculator = SimpleNamespace()
    runner.rejection_sampler = MagicMock()
    runner._decode_req_indices = model_runner_module.CpuGpuBuffer(
        2, dtype=torch.int64, device=runner.device, pin_memory=False
    )
    runner._decode_input_indices = model_runner_module.CpuGpuBuffer(
        2, dtype=torch.int64, device=runner.device, pin_memory=False
    )
    idx_mapping = torch.tensor([1, 0], dtype=torch.int32)
    sampled_tokens = torch.tensor([[10, 11], [20, -1]], dtype=torch.int32)
    num_sampled = torch.tensor([2, 1], dtype=torch.int32)
    num_rejected = torch.tensor([0, 1], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 2, 4], dtype=torch.int32)
    runner._sampled_tokens_cpu = sampled_tokens
    runner._num_sampled_cpu = num_sampled
    runner._num_rejected_cpu = num_rejected
    runner._last_tokens_staging = torch.empty(2, dtype=torch.int64)

    with patch.object(model_runner_module, "_post_update_cpu", return_value=num_sampled.cpu()) as post_update:
        runner.postprocess_sampled(
            idx_mapping,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
        )

    post_update.assert_called_once()
    runner.model_state.postprocess_state.assert_called_once()
    postprocess_args = runner.model_state.postprocess_state.call_args.args
    torch.testing.assert_close(
        postprocess_args[0],
        torch.from_numpy(runner._postprocess_idx_mapping_np),
    )
    torch.testing.assert_close(postprocess_args[1], num_sampled.cpu())
    assert postprocess_args[2] is runner.req_states.num_computed_tokens_cpu
    torch.testing.assert_close(runner.req_states.last_sampled_tokens, runner.req_states.last_sampled_tokens_cpu)


@pytest.mark.parametrize("has_rejection_sampler", [False, True])
@pytest.mark.parametrize("needs_cpu_history", [False, True])
def test_sample_without_drafts_updates_cpu_history(has_rejection_sampler, needs_cpu_history):
    runner = object.__new__(NPUModelRunner310V2)
    runner.device = torch.device("cpu")
    runner.masked_token_ids = None
    runner.rejection_sampler = MagicMock() if has_rejection_sampler else None
    runner.speculator = None
    runner.model = SimpleNamespace(compute_logits=lambda hidden: hidden)
    tokens = torch.tensor([[11], [22]], dtype=torch.int32)
    runner.sampler = MagicMock(return_value=SimpleNamespace(sampled_token_ids=tokens))
    runner.sampler.needs_cpu_token_history.return_value = needs_cpu_history
    runner._postprocess_idx_mapping_np = np.array([1, 0], dtype=np.int32)
    runner._postprocess_query_start_loc_np = np.array([0, 2, 4], dtype=np.int32)
    runner._last_tokens_staging = torch.empty(2, dtype=torch.int64)
    for name, dtype in (
        ("_num_sampled_staging", torch.int32),
        ("_num_rejected_staging", torch.int32),
        ("_decode_req_indices", torch.int64),
        ("_decode_input_indices", torch.int64),
    ):
        buffer = model_runner_module.CpuGpuBuffer(2, dtype=dtype, device=runner.device, pin_memory=False)
        buffer.cpu.zero_()
        setattr(runner, name, buffer)
    total_len = Ascend310PStagedWriteTensor(2, torch.int32, runner.device)
    total_len.np[:] = 2
    runner.req_states = SimpleNamespace(
        total_len=total_len,
        all_token_ids=SimpleNamespace(cpu=torch.zeros((2, 8), dtype=torch.int32)),
        last_sampled_tokens_cpu=torch.zeros((2, 1), dtype=torch.int64),
        last_sampled_tokens=torch.zeros((2, 1), dtype=torch.int64),
        num_computed_tokens_np=np.zeros(2, dtype=np.int32),
        num_computed_tokens_cpu=torch.zeros(2, dtype=torch.int32),
        num_computed_tokens=Ascend310PStagedWriteTensor(2, torch.int32, runner.device),
    )
    runner.model_state = MagicMock()
    batch = SimpleNamespace(
        num_reqs=2,
        num_draft_tokens=0,
        logits_indices=torch.tensor([0, 1]),
        seq_lens_np=np.array([2, 1]),
        prefill_len_np=np.array([2, 2]),
        idx_mapping_np=runner._postprocess_idx_mapping_np,
    )
    output, num_sampled, num_rejected = runner.sample(torch.zeros(2, 3), batch, grammar_output=None)
    if needs_cpu_history:
        assert runner._sampled_tokens_cpu.device.type == "cpu"
    else:
        assert runner._sampled_tokens_cpu is None
    runner.postprocess_sampled(torch.tensor([1, 0]), output.sampled_token_ids, num_sampled, num_rejected)
    # Only the first batch row has completed prefill, and it belongs to slot 1.
    assert runner.req_states.all_token_ids.cpu[1, 2].item() == (11 if needs_cpu_history else 0)
    assert runner.req_states.all_token_ids.cpu[0, 2].item() == 0
    assert runner.req_states.total_len.np.tolist() == [2, 3 if needs_cpu_history else 2]
    assert runner.req_states.last_sampled_tokens_cpu[:, 0].tolist() == [0, 11 if needs_cpu_history else 0]
    assert runner.req_states.last_sampled_tokens[:, 0].tolist() == [0, 11]
    if has_rejection_sampler and needs_cpu_history:
        assert runner.rejection_sampler is not None
        runner.rejection_sampler.synchronize_cpu.assert_called_once()


@pytest.mark.parametrize("is_release", [False, True], ids=["main", "v0.34.0"])
@pytest.mark.parametrize("num_draft_tokens", [0, 1], ids=["normal", "mtp"])
def test_sample_masks_token_ids_before_grammar_and_sampling(is_release: bool, num_draft_tokens: int) -> None:
    runner = object.__new__(NPUModelRunner310V2)
    runner.model = SimpleNamespace(compute_logits=lambda hidden: hidden)
    if not is_release:
        runner.masked_token_ids = torch.tensor([1])

    num_rows = 1 + num_draft_tokens
    scores = torch.tensor([[0.0, 10.0, 1.0]]).repeat(num_rows, 1)
    expected = scores.clone()
    if not is_release:
        expected[:, 1] = -torch.inf
    num_sampled = torch.tensor([num_rows], dtype=torch.int32)
    num_rejected = torch.zeros(1, dtype=torch.int32)

    def check_logits(logits, *_):
        torch.testing.assert_close(logits, expected)

    def sample_logits(logits, *_):
        check_logits(logits)
        return SimpleNamespace(
            sampled_token_ids=logits.argmax(dim=-1), num_sampled=num_sampled, num_rejected=num_rejected
        )

    runner.sampler = Mock(side_effect=sample_logits)
    runner.speculator = SimpleNamespace(draft_logits=None)
    runner.rejection_sampler = Mock(
        side_effect=sample_logits,
        sampled_tokens_cpu=torch.empty((1, num_rows), dtype=torch.int32),
        num_sampled_cpu=num_sampled,
        num_rejected_cpu=num_rejected,
    )
    for name in ("_num_sampled_staging", "_num_rejected_staging"):
        buffer = model_runner_module.CpuGpuBuffer(1, dtype=torch.int32, device="cpu", pin_memory=False)
        setattr(runner, name, buffer)
    batch = SimpleNamespace(
        num_reqs=1,
        num_draft_tokens=num_draft_tokens,
        logits_indices=torch.arange(num_rows),
        seq_lens_np=np.array([2]),
        prefill_len_np=np.array([2]),
    )
    with (
        patch.object(model_runner_module, "vllm_version_is", return_value=is_release),
        patch.object(model_runner_module, "apply_grammar_bitmask", side_effect=check_logits) as grammar_mask,
    ):
        output, _, _ = runner.sample(scores, batch, grammar_output=object())

    grammar_mask.assert_called_once()
    assert runner.sampler.call_count == 1 - num_draft_tokens
    assert runner.rejection_sampler.call_count == num_draft_tokens
    assert output.sampled_token_ids.tolist() == [1 if is_release else 2] * num_rows


@pytest.mark.parametrize(("finished_req_ids", "sync_count"), [({"finished"}, 1), (set(), 0)])
def test_finished_requests_synchronize_before_reusing_layout(finished_req_ids, sync_count) -> None:
    runner = object.__new__(NPUModelRunner310V2)
    scheduler_output = SimpleNamespace(finished_req_ids=finished_req_ids)

    with (
        patch.object(NPUModelRunner, "finish_requests") as finish_requests,
        patch.object(model_runner_module.torch.npu, "current_stream") as current_stream,
    ):
        runner.finish_requests(scheduler_output)

    finish_requests.assert_called_once_with(scheduler_output)
    assert current_stream.return_value.synchronize.call_count == sync_count


@pytest.mark.parametrize(
    "setting",
    [
        "pipeline_parallel_size",
        "data_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
    ],
)
def test_config_rejects_non_tp_parallelism(setting: str) -> None:
    config = _make_vllm_config()
    setattr(config.parallel_config, setting, 2)
    with pytest.raises(NotImplementedError, match="only supports tensor parallelism"):
        NPUModelRunner310V2._validate_config(config)


@pytest.mark.parametrize("scale", [None, 0.0])
def test_config_accepts_greedy_mtp(scale):
    spec = SimpleNamespace(method="mtp")
    if not model_runner_module.vllm_version_is("0.34.0"):
        spec.draft_temperature_scale = scale
    NPUModelRunner310V2._validate_config(_make_vllm_config(speculative_config=spec))


@pytest.mark.skipif(model_runner_module.vllm_version_is("0.34.0"), reason="release has no draft_temperature_scale")
@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_runner_rejects_positive_mtp_draft_temperature_scale(scale):
    spec = SimpleNamespace(method="mtp", draft_temperature_scale=scale, draft_sample_method="probabilistic")
    with pytest.raises(NotImplementedError, match="positive draft_temperature_scale.*310P"):
        NPUModelRunner310V2(_make_vllm_config(speculative_config=spec), torch.device("cpu"))


def test_config_rejects_non_mtp() -> None:
    with pytest.raises(NotImplementedError, match="only supported via MTP"):
        NPUModelRunner310V2._validate_config(_make_vllm_config(speculative_config=SimpleNamespace(method="eagle")))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("speculative_config", object(), "only supported via MTP"),
        ("kv_transfer_config", object(), "KV cache transfer"),
    ],
)
def test_config_rejects_out_of_scope_features(field, value, message) -> None:
    with pytest.raises(NotImplementedError, match=message):
        NPUModelRunner310V2._validate_config(_make_vllm_config(**{field: value}))


def test_config_accepts_lora() -> None:
    """310P MRv2 supports LoRA; gate must not reject lora_config."""
    NPUModelRunner310V2._validate_config(_make_vllm_config(lora_config=object()))


def test_copy_kv_cache_blocks_flattens_mamba_lists() -> None:
    """Prefix-cache CoW must flatten list[Tensor] mamba layers for upstream copy."""
    runner = object.__new__(NPUModelRunner310V2)
    runner._attn_kv_copy_params = []
    t0 = torch.zeros(4, 2)
    t1 = torch.zeros(4, 2)
    runner.kv_caches = [[t0, t1], torch.zeros(2)]  # hybrid: mamba list + other
    runner.kv_cache_config = SimpleNamespace(num_blocks=4)
    copies = [SimpleNamespace(src_block_id=0, dst_block_id=1)]

    with patch.object(model_runner_module, "copy_kv_cache_blocks_inplace") as mock_copy:
        NPUModelRunner310V2._copy_kv_cache_blocks_310p(runner, copies)

    mock_copy.assert_called_once()
    tensors_arg, num_blocks, copies_arg = mock_copy.call_args[0]
    assert tensors_arg == [t0, t1]
    assert num_blocks == 4
    assert copies_arg is copies


@pytest.mark.parametrize("scale, expected", [(None, 0.8), (0.0, 0.0), (0.5, 0.4), (0.001, 0.01)])
def test_sampler_stages_draft_temperature(scale, expected):
    sampler = Ascend310PSampler(max_num_reqs=2, device="cpu", vocab_size=4, draft_temperature_scale=scale)
    _add_request(sampler, 0, 4, SamplingParams(temperature=0.0))
    _add_request(sampler, 1, 4, SamplingParams(temperature=0.8))
    sampler.apply_staged_writes()
    assert sampler.sampling_states.temperature.gpu.tolist() == pytest.approx([0.0, 0.8])
    assert sampler.sampling_states.draft_temperature.gpu.tolist() == pytest.approx([0.0, expected])


def test_sampler_accepts_temperature_min_p_penalties_allowed_bias_logprobs() -> None:
    sampler = Ascend310PSampler(max_num_reqs=4, device="cpu", vocab_size=16)
    _add_request(sampler, 0, 4, SamplingParams(temperature=0))
    _add_request(sampler, 1, 4, SamplingParams(temperature=0.8, top_p=0.9, top_k=8, seed=7))
    _add_request(sampler, 2, 4, SamplingParams(temperature=0.9, min_p=0.1, seed=3))
    _add_request(
        sampler,
        3,
        4,
        SamplingParams(temperature=0, frequency_penalty=0.5, presence_penalty=0.1, repetition_penalty=1.2),
    )
    sampler.apply_staged_writes()
    assert sampler.sampling_states.temperature.gpu[1].item() == pytest.approx(0.8)
    assert sampler.sampling_states.top_p.gpu[1].item() == pytest.approx(0.9)
    assert int(sampler.sampling_states.top_k.gpu[1].item()) == 8
    assert sampler.sampling_states.min_p.gpu[2].item() == pytest.approx(0.1)
    assert sampler.sampling_states.frequency_penalty.gpu[3].item() == pytest.approx(0.5)
    assert sampler.sampling_states.presence_penalty.gpu[3].item() == pytest.approx(0.1)
    assert sampler.sampling_states.repetition_penalty.gpu[3].item() == pytest.approx(1.2)
    _add_request(sampler, 0, 4, SamplingParams(temperature=0, allowed_token_ids=[1, 2]))
    assert bool(sampler._use_allowed[0])
    _add_request(sampler, 1, 4, SamplingParams(temperature=0, logit_bias={3: 1.5}))
    assert bool(sampler._use_logit_bias[1])
    _add_request(sampler, 2, 4, SamplingParams(temperature=0, logprobs=5))
    assert int(sampler._num_logprobs[2]) == 5


def test_sampler_allowed_token_ids_restricts_argmax() -> None:
    """Only tokens in allowed_token_ids remain finite (MRV1 mask contract)."""
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=4)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, allowed_token_ids=[2]))
    sampler.apply_staged_writes()
    # Global argmax is token 1, but whitelist keeps only token 2.
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 2


def test_sampler_logit_bias_can_change_argmax() -> None:
    """Positive logit_bias must be able to override the raw argmax token."""
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=4)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, logit_bias={0: 10.0}))
    sampler.apply_staged_writes()
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 0


@pytest.mark.parametrize(("num_generated", "expected"), [(0, 3), (1, 3), (2, 1)])
def test_sampler_min_tokens_masks_eos_and_stop_ids(num_generated, expected) -> None:
    req_states = _make_penalty_req_states(prompt_tokens=[0] * 4, output_tokens=[], vocab_size=4)
    sampler = Ascend310PSampler(1, "cpu", vocab_size=4, req_states=req_states)
    params = SamplingParams(temperature=0, seed=1, min_tokens=2, stop_token_ids=[2])
    params.update_from_generation_config({}, eos_token_id=1)
    sampler.add_request(0, params)
    sampler.apply_staged_writes()
    batch = _make_sampler_batch()
    # Prefix rows are not sampled; use the absolute position of the logits row.
    batch.positions = torch.tensor([0, 1, 3 + num_generated])
    batch.logits_indices = torch.tensor([2])
    logits = torch.tensor([[0.0, 5.0, 4.0, 3.0]])
    output = sampler(logits.clone(), batch)
    assert output.sampled_token_ids.tolist() == [[expected]]
    torch.testing.assert_close(logits, torch.tensor([[0.0, 5.0, 4.0, 3.0]]))


def test_sampler_min_tokens_respects_slot_mapping_and_reuse() -> None:
    req_states = SimpleNamespace(prompt_len=SimpleNamespace(np=np.array([4, 0, 8], dtype=np.int32)))
    sampler = Ascend310PSampler(3, "cpu", vocab_size=4, req_states=req_states)
    sampler.add_request(0, SamplingParams(temperature=0, seed=1, min_tokens=2, stop_token_ids=[1]))
    sampler.add_request(2, SamplingParams(temperature=0, seed=2))
    sampler.apply_staged_writes()
    batch = SimpleNamespace(
        expanded_idx_mapping=torch.tensor([2, 0]),
        idx_mapping_np=np.array([2, 0], dtype=np.int32),
        num_reqs=2,
        seq_lens=torch.tensor([8, 4]),
        positions=torch.tensor([7, 3]),
        logits_indices=torch.tensor([0, 1]),
    )
    logits = torch.tensor([[0.0, 5.0, 4.0, 3.0]]).repeat(2, 1)
    assert sampler(logits.clone(), batch).sampled_token_ids.tolist() == [[1], [2]]
    # Reusing a slot must replace its stop IDs and invalidate staged buffers.
    sampler.add_request(0, SamplingParams(temperature=0, seed=1, min_tokens=2, stop_token_ids=[2]))
    sampler.apply_staged_writes()
    assert sampler(logits.clone(), batch).sampled_token_ids.tolist() == [[1], [1]]
    sampler.add_request(0, SamplingParams(temperature=0, seed=1))
    sampler.apply_staged_writes()
    with patch.object(sampler.logit_bias_state, "apply") as apply:
        assert sampler(logits.clone(), batch).sampled_token_ids.tolist() == [[1], [1]]
    apply.assert_not_called()


def test_sampler_min_tokens_preserves_structured_stop_restore() -> None:
    req_states = SimpleNamespace(prompt_len=SimpleNamespace(np=np.array([4], dtype=np.int32)))
    sampler = Ascend310PSampler(1, "cpu", vocab_size=3, req_states=req_states)
    params = SamplingParams(
        temperature=0,
        seed=1,
        min_tokens=2,
        stop_token_ids=[1],
        structured_outputs=StructuredOutputsParams(choice=["stop"]),
    )
    sampler.add_request(0, params)
    sampler.apply_staged_writes()
    batch = _make_sampler_batch()
    batch.positions = torch.tensor([3])
    batch.logits_indices = torch.tensor([0])
    # The grammar has left only a stop token; preserve upstream restoration.
    output = sampler(torch.tensor([[-torch.inf, 5.0, -torch.inf]]), batch)
    assert output.sampled_token_ids.tolist() == [[1]]


@pytest.mark.parametrize("num_spec", [1, 2])
@pytest.mark.parametrize("temperature", [0, 1])
def test_mtp_min_tokens_crosses_boundary_per_logits_row(num_spec, temperature) -> None:
    req_states = SimpleNamespace(prompt_len=SimpleNamespace(np=np.array([4], dtype=np.int32)))
    sampler = Ascend310PSampler(1, "cpu", vocab_size=4, req_states=req_states)
    sampler.add_request(0, SamplingParams(temperature=temperature, seed=1, min_tokens=2, stop_token_ids=[1, 2]))
    sampler.apply_staged_writes()
    rejection = RejectionSampler310V2.__new__(RejectionSampler310V2)
    rejection.sampler = sampler
    rejection.device = torch.device("cpu")
    rejection.num_speculative_steps = num_spec
    rejection.sampled_tokens_cpu = torch.empty((1, num_spec + 1), dtype=torch.int32)
    rejection.num_sampled_cpu = torch.empty(1, dtype=torch.int32)
    rejection.num_rejected_cpu = torch.empty(1, dtype=torch.int32)
    _init_packed_copy_buffers(rejection, max_num_reqs=1, num_spec=num_spec)
    rejection._copy_event = MagicMock()
    ids = torch.tensor([0, 0, 0, 0] + [3] * num_spec, dtype=torch.int32)
    batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([0], dtype=np.int32),
        expanded_idx_mapping=torch.zeros(num_spec + 1, dtype=torch.int64),
        expanded_local_pos=torch.arange(num_spec + 1),
        input_ids=ids,
        input_ids_cpu=ids,
        positions=torch.arange(4 + num_spec),
        logits_indices=torch.arange(3, 4 + num_spec),
        logits_indices_np=np.arange(3, 4 + num_spec, dtype=np.int32),
        cu_num_logits_np=np.array([0, num_spec + 1], dtype=np.int32),
        cu_num_logits=torch.tensor([0, num_spec + 1], dtype=torch.int32),
        seq_lens_np=np.array([4 + num_spec], dtype=np.int32),
        prefill_len_np=np.array([4], dtype=np.int32),
    )
    logits = torch.tensor([[-torch.inf, 5.0, 4.0, 3.0]]).repeat(num_spec + 1, 1)
    if num_spec == 2:
        logits[-1] = torch.tensor([-torch.inf, 5.0, -torch.inf, -torch.inf])
    output = rejection(logits, batch, draft_logits=None)
    expected = [3, 3] if num_spec == 1 else [3, 3, 1]
    assert output.sampled_token_ids.tolist() == [expected]
    assert output.num_sampled.tolist() == [num_spec + 1]


def test_sampler_bad_words_bans_token() -> None:
    """Single-token bad_words_token_ids must mask that token to -inf."""
    vocab_size = 4
    req_states = _make_penalty_req_states(prompt_tokens=[0], output_tokens=[], vocab_size=vocab_size)
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=vocab_size, req_states=req_states)
    params = SamplingParams(temperature=0)
    params._bad_words_token_ids = [[1]]
    _add_request(sampler, 0, 1, params)
    sampler.apply_staged_writes()
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 2


def test_sampler_logprobs_returns_sampled_and_topk() -> None:
    """raw_logprobs gather includes sampled token plus top-k (MRV1 layout)."""
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=4)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, logprobs=2))
    sampler.apply_staged_writes()
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    assert out.logprobs_tensors is not None
    # Column 0 is the sampled token; remaining columns are top-k.
    assert out.logprobs_tensors.logprob_token_ids.shape == (1, 3)
    assert int(out.logprobs_tensors.logprob_token_ids[0, 0].item()) == 1
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 1
    assert out.logprobs_tensors.logprobs.shape == (1, 3)


@pytest.mark.parametrize("requested", [None, 0, -1])
def test_sampler_full_vocab_logprobs_are_distinct_from_disabled(requested: int | None) -> None:
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu")
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, logprobs=requested))
    sampler.apply_staged_writes()
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.0]])
    output = sampler(logits, _make_sampler_batch())
    result = output.logprobs_tensors

    if requested is None:
        assert result is None
        return

    assert result is not None
    expected_ids = [1, 1, 2, 0, 3] if requested == -1 else [1]
    assert result.logprob_token_ids[0].tolist() == expected_ids
    torch.testing.assert_close(result.logprobs[0], logits.log_softmax(-1)[0, expected_ids])


def test_rejection_logprobs_include_full_vocab_in_mixed_batch() -> None:
    sampler = Ascend310PSampler(max_num_reqs=3, device="cpu", vocab_size=4)
    for req_idx, requested in enumerate((-1, 1, None)):
        _add_request(sampler, req_idx, 1, SamplingParams(temperature=0, logprobs=requested))
    rejection = RejectionSampler310V2.__new__(RejectionSampler310V2)
    rejection.sampler = sampler
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0], [0.0, 2.0, 3.0, 1.0], [1.0, 2.0, 0.0, 3.0]])
    result = rejection._build_logprobs_tensors(
        logits=logits,
        sampled=torch.tensor([[0], [2], [3]], dtype=torch.int32),
        num_sampled=torch.tensor([1, 1, 1], dtype=torch.int32),
        cu_num_logits_np=np.array([0, 1, 2, 3], dtype=np.int32),
        idx_mapping_np=np.array([0, 1, 2], dtype=np.int32),
    )

    assert result is not None
    assert result.cu_num_generated_tokens == [0, 1, 2, 3]
    assert result.logprob_token_ids[0].tolist() == [0, 0, 1, 2, 3]
    torch.testing.assert_close(result.logprobs[0], logits.log_softmax(-1)[0, [0, 0, 1, 2, 3]])


def _init_packed_copy_buffers(
    rejection: RejectionSampler310V2,
    max_num_reqs: int,
    num_spec: int,
) -> None:
    """Set up the packed-D2H staging buffers skipped by ``__new__`` construction."""
    rejection._packed_width = num_spec + 3
    rejection._packed_dev = torch.empty(max_num_reqs * rejection._packed_width, dtype=torch.int32)
    rejection._packed_cpu = torch.empty_like(rejection._packed_dev)
    rejection._chunked_prefill_cpu = torch.empty(max_num_reqs, dtype=torch.bool)
    rejection._copy_pending = False
    rejection._pending_num_reqs = 0


def test_rejection_sampler_uses_processed_logits_and_raw_logprobs() -> None:
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=3)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, allowed_token_ids=[2], logprobs=1))
    sampler.apply_staged_writes()
    rejection = RejectionSampler310V2.__new__(RejectionSampler310V2)
    rejection.sampler = sampler
    rejection.device = torch.device("cpu")
    rejection.num_speculative_steps = 1
    rejection.sampled_tokens_cpu = torch.empty((1, 2), dtype=torch.int32)
    rejection.num_sampled_cpu = torch.empty(1, dtype=torch.int32)
    rejection.num_rejected_cpu = torch.empty(1, dtype=torch.int32)
    _init_packed_copy_buffers(rejection, max_num_reqs=1, num_spec=1)
    rejection._copy_event = MagicMock()
    batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([0], dtype=np.int32),
        expanded_idx_mapping=torch.tensor([0, 0]),
        input_ids=torch.tensor([0, 2], dtype=torch.int32),
        logits_indices=torch.tensor([0, 1]),
        cu_num_logits_np=np.array([0, 2], dtype=np.int32),
        cu_num_logits=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens_np=np.array([2], dtype=np.int32),
        prefill_len_np=np.array([1], dtype=np.int32),
    )
    logits = torch.tensor([[0.0, 5.0, 1.0], [0.0, 4.0, 2.0]])
    with patch.object(torch.npu, "current_stream"), patch.object(torch.npu, "stream"):
        out = rejection(logits.clone(), batch, draft_logits=None)

    # Both draft verification and the bonus token must respect the allowed IDs.
    assert out.sampled_token_ids.tolist() == [[2, 2]]
    assert out.num_sampled.tolist() == [2]
    assert out.num_rejected.tolist() == [0]
    assert out.logprobs_tensors is not None
    assert out.logprobs_tensors.logprob_token_ids[:, 0].tolist() == [2, 2]
    torch.testing.assert_close(out.logprobs_tensors.logprobs[:, 0], logits.log_softmax(-1)[:, 2])


@pytest.mark.parametrize("num_sampled", [[2, 1], [0, 1], [2, 0], [3, 1], [0, 0]])
def test_rejection_logprobs_follow_request_offsets(num_sampled: list[int]) -> None:
    sampler = Ascend310PSampler(max_num_reqs=2, device="cpu", vocab_size=3)
    for req_idx in range(2):
        _add_request(sampler, req_idx, 1, SamplingParams(temperature=0, logprobs=0))
    rejection = RejectionSampler310V2.__new__(RejectionSampler310V2)
    rejection.sampler = sampler
    logits = torch.tensor([[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 4.0], [2.0, 0.0, 1.0]])
    result = rejection._build_logprobs_tensors(
        logits=logits,
        sampled=torch.tensor([[0, 1, -1], [2, -1, -1]], dtype=torch.int32),
        num_sampled=torch.tensor(num_sampled, dtype=torch.int32),
        cu_num_logits_np=np.array([0, 2, 4], dtype=np.int32),
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
    )
    if num_sampled == [0, 0]:
        assert result is None
    else:
        first_count = min(num_sampled[0], 2)  # Stop at the placeholder, even if the count is larger.
        rows = list(range(first_count)) + ([2] if num_sampled[1] else [])
        tokens = [0, 1][:first_count] + ([2] if num_sampled[1] else [])
        assert result.logprob_token_ids[:, 0].tolist() == tokens
        torch.testing.assert_close(result.logprobs[:, 0], logits.log_softmax(-1)[rows, tokens])
        assert result.cu_num_generated_tokens == [0, first_count, len(tokens)]
        lists = result.tolists()
        assert lists.slice_request(0, first_count).logprob_token_ids[:, 0].tolist() == tokens[:first_count]
        assert lists.slice_request(1, num_sampled[1]).logprob_token_ids[:, 0].tolist() == tokens[first_count:]


def _make_penalty_req_states(
    *,
    prompt_tokens: list[int],
    output_tokens: list[int],
    vocab_size: int,
) -> SimpleNamespace:
    """Minimal req_states surface for MRV1-style penalty rebuilds."""
    total = prompt_tokens + output_tokens
    all_ids = torch.zeros((1, max(len(total), 1)), dtype=torch.int32)
    if total:
        all_ids[0, : len(total)] = torch.tensor(total, dtype=torch.int32)
    return SimpleNamespace(
        all_token_ids=SimpleNamespace(cpu=all_ids),
        prompt_len=SimpleNamespace(np=np.array([len(prompt_tokens)], dtype=np.int32)),
        total_len=SimpleNamespace(np=np.array([len(total)], dtype=np.int32)),
        vocab_size=vocab_size,
    )


@pytest.mark.parametrize("num_spec", [1, 2])
@pytest.mark.parametrize("processor", ["frequency", "bad_words"])
def test_mtp_history_uses_logits_input_rows(num_spec, processor):
    req_states = _make_penalty_req_states(prompt_tokens=[0], output_tokens=[], vocab_size=3)
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=3, req_states=req_states)
    params = SamplingParams(temperature=0, logprobs=1, frequency_penalty=2.0 if processor == "frequency" else 0.0)
    if processor == "bad_words":
        params._bad_words_token_ids = [[1, 1]]
    _add_request(sampler, 0, 1, params)
    sampler.apply_staged_writes()
    rejection = RejectionSampler310V2.__new__(RejectionSampler310V2)
    rejection.sampler = sampler
    rejection.device = torch.device("cpu")
    rejection.num_speculative_steps = num_spec
    rejection.sampled_tokens_cpu = torch.empty((1, num_spec + 1), dtype=torch.int32)
    rejection.num_sampled_cpu = torch.empty(1, dtype=torch.int32)
    rejection.num_rejected_cpu = torch.empty(1, dtype=torch.int32)
    _init_packed_copy_buffers(rejection, max_num_reqs=1, num_spec=num_spec)
    rejection._copy_event = MagicMock()
    # Prefix input tokens do not produce logits; they must not count as drafts.
    batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([0], dtype=np.int32),
        expanded_idx_mapping=torch.zeros(num_spec + 1, dtype=torch.int64),
        expanded_local_pos=torch.arange(num_spec + 1),
        input_ids=torch.tensor([2, 2, 2, 0] + [1] * num_spec, dtype=torch.int32),
        logits_indices=torch.arange(3, 4 + num_spec),
        cu_num_logits_np=np.array([0, num_spec + 1], dtype=np.int32),
        cu_num_logits=torch.tensor([0, num_spec + 1], dtype=torch.int32),
        seq_lens_np=np.array([num_spec + 2], dtype=np.int32),
        prefill_len_np=np.array([1], dtype=np.int32),
    )
    logits = torch.tensor([[0.0, 5.0, 2.0]]).repeat(num_spec + 1, 1)
    with (
        patch.object(model_runner_module.torch.npu, "current_stream"),
        patch.object(model_runner_module.torch.npu, "stream"),
    ):
        output = rejection(logits, batch, draft_logits=None)
    expected = ([1, 1] if num_spec == 1 else [1, 1, 2]) if processor == "frequency" else [1, 2]
    count = len(expected)
    assert output.sampled_token_ids[0, :count].tolist() == expected
    assert output.num_sampled.tolist() == [count]
    assert output.logprobs_tensors.cu_num_generated_tokens == [0, count]
    assert output.logprobs_tensors.tolists().slice_request(0, count).logprob_token_ids[:, 0].tolist() == expected
    torch.testing.assert_close(output.logprobs_tensors.logprobs[:, 0], logits.log_softmax(-1)[range(count), expected])


def test_sampler_presence_penalty_lowers_seen_output_token() -> None:
    """Presence penalty subtracts from logits of tokens seen in the output."""
    vocab_size = 4
    req_states = _make_penalty_req_states(prompt_tokens=[0], output_tokens=[1], vocab_size=vocab_size)
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=vocab_size, req_states=req_states)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, presence_penalty=2.0))
    sampler.apply_staged_writes()
    logits = torch.tensor([[1.0, 3.0, 0.5, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    # Token 1 was in output; after -2.0 presence penalty it should lose to token 0.
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 0


def test_sampler_frequency_penalty_scales_with_output_count() -> None:
    """Frequency penalty subtracts count * penalty from repeated output tokens."""
    vocab_size = 4
    req_states = _make_penalty_req_states(prompt_tokens=[0], output_tokens=[2, 2, 2], vocab_size=vocab_size)
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=vocab_size, req_states=req_states)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, frequency_penalty=1.0))
    sampler.apply_staged_writes()
    # raw argmax would be token 2 (logit 5); after -3.0 it should fall below token 1.
    logits = torch.tensor([[0.0, 2.5, 5.0, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 1


def test_sampler_repetition_penalty_penalizes_prompt_token() -> None:
    """Repetition penalty shrinks positive logits for tokens in the prompt."""
    vocab_size = 4
    req_states = _make_penalty_req_states(prompt_tokens=[1], output_tokens=[], vocab_size=vocab_size)
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=vocab_size, req_states=req_states)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, repetition_penalty=2.0))
    sampler.apply_staged_writes()
    # Token 1 starts higher but is in the prompt → divide by 2.0 → loses to token 0.
    logits = torch.tensor([[1.6, 2.0, 0.0, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 0


def test_sampler_min_p_masks_low_probability_tokens() -> None:
    """Align with MRV1 MinPLogitsProcessor: keep tokens with p >= min_p * max_p."""
    from vllm_ascend._310p.worker.v2.sample.min_p import apply_min_p

    # Softmax([5, 1, 0]) ≈ [0.96, 0.018, 0.006]; min_p=0.1 keeps only idx0.
    logits = torch.tensor([[5.0, 1.0, 0.0]], dtype=torch.float32)
    expanded = torch.tensor([0], dtype=torch.int64)
    min_p = torch.tensor([0.1], dtype=torch.float32)
    apply_min_p(logits, expanded, min_p)
    assert torch.isfinite(logits[0, 0])
    assert not torch.isfinite(logits[0, 1])
    assert not torch.isfinite(logits[0, 2])


def test_sampler_min_p_restricts_softmax_mass() -> None:
    """With temp>0, min_p must zero discarded tokens before sampling."""
    import vllm_ascend._310p.worker.v2.sampler as sampler_mod

    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=3)
    _add_request(sampler, 0, 2, SamplingParams(temperature=0.8, min_p=0.1, seed=7))
    sampler.apply_staged_writes()
    logits = torch.tensor([[5.0, 1.0, 0.0]], dtype=torch.float32)
    captured: dict[str, torch.Tensor] = {}

    def _capture_and_argmax(probs: torch.Tensor, generators):
        del generators
        captured["probs"] = probs.detach().cpu().clone()
        return probs.argmax(dim=-1)

    with patch.object(sampler_mod, "random_sample", side_effect=_capture_and_argmax):
        out = sampler(logits, _make_sampler_batch())

    probs = captured["probs"][0]
    assert probs[0].item() == pytest.approx(1.0, abs=1e-5)
    assert probs[1:].sum().item() == pytest.approx(0.0, abs=1e-6)
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 0


@pytest.mark.skipif(not hasattr(SamplingParams, "for_sampler_warmup"), reason="requires vLLM sampler warmup")
def test_sampler_accepts_warmup_params_with_empty_history() -> None:
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(cpu=torch.zeros((1, 4), dtype=torch.int32)),
        prompt_len=SimpleNamespace(np=np.zeros(1, dtype=np.int32)),
        total_len=SimpleNamespace(np=np.zeros(1, dtype=np.int32)),
    )
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=64, req_states=req_states)
    warmup_params = SamplingParams.for_sampler_warmup()
    _add_request(sampler, 0, 0, warmup_params)
    sampler.apply_staged_writes()

    assert sampler.sampling_states.temperature.gpu[0].item() == pytest.approx(0.9)
    assert sampler.sampling_states.min_p.gpu[0].item() == pytest.approx(0.1)
    # Mock the NPU sampler to exercise the sampler on CPU.
    with patch(
        "vllm_ascend._310p.worker.v2.sampler.random_sample",
        side_effect=lambda probs, generators: probs.argmax(dim=-1),
    ) as random_sample:
        output = sampler(torch.zeros((1, 64), dtype=torch.float32), _make_sampler_batch())
    random_sample.assert_called_once()
    assert output.sampled_token_ids.shape == (1, 1)
    assert output.logprobs_tensors is not None


def test_sampler_temperature_scales_logits_before_argmax() -> None:
    """Non-1 temperature must change relative logits before greedy/top paths."""
    from vllm_ascend._310p.worker.v2.sample.temperature import apply_temperature

    logits = torch.tensor([[2.0, 4.0, 0.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
    expanded = torch.tensor([0, 1], dtype=torch.int64)
    temperature = torch.tensor([0.5, 1.0], dtype=torch.float32)
    apply_temperature(logits, expanded, temperature)
    torch.testing.assert_close(logits[0], torch.tensor([4.0, 8.0, 0.0]))
    torch.testing.assert_close(logits[1], torch.tensor([1.0, 1.0, 1.0]))


def test_sampler_greedy_call_returns_argmax() -> None:
    sampler = Ascend310PSampler(max_num_reqs=2, device="cpu", vocab_size=4)
    _add_request(sampler, 0, 2, SamplingParams(temperature=0))
    logits = torch.tensor([[0.1, 3.0, 0.2, 0.0]], dtype=torch.float32)
    input_batch = SimpleNamespace(
        expanded_idx_mapping=torch.tensor([0], dtype=torch.int32),
        idx_mapping_np=np.array([0], dtype=np.int32),
        num_reqs=1,
        seq_lens=torch.ones(1, dtype=torch.int32),
    )
    out = sampler(logits, input_batch)
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 1


def _make_sampler_batch(req_idx: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        expanded_idx_mapping=torch.tensor([req_idx], dtype=torch.int32),
        idx_mapping_np=np.array([req_idx], dtype=np.int32),
        cu_num_logits_np=np.array([0, 1], dtype=np.int32),
        num_reqs=1,
        seq_lens=torch.ones(1, dtype=torch.int32),
    )


def test_310p_mrv2_apply_top_k_top_p_masks_logits() -> None:
    """Align with MRV1 ``tests/ut/sample/test_sampler.py`` mask checks.

    310P MRV2 keeps the Triton-free reference masking path; assert discarded
    logits become ``-inf`` and the kept set size matches top-k / top-p.
    """
    from vllm_ascend.worker.v2.sample.apply_top_k_top_p import _apply_top_k_top_p_pytorch

    # token0 > token1 >> rest
    logits = torch.tensor([[5.0, 4.0, 1.0, 0.0, -1.0]], dtype=torch.float32)
    k = torch.tensor([2], dtype=torch.int32)
    p = torch.tensor([0.5], dtype=torch.float32)

    top_k_only = _apply_top_k_top_p_pytorch(logits.clone(), k, None)
    finite_k = (top_k_only[0] > float("-inf")).nonzero(as_tuple=False).view(-1)
    assert finite_k.tolist() == [0, 1]
    assert top_k_only[0, 0] == pytest.approx(5.0)
    assert top_k_only[0, 1] == pytest.approx(4.0)
    assert not torch.isfinite(top_k_only[0, 2:]).any()

    # Mirror MRV1: combined filter keeps finite values and original shape.
    filtered = _apply_top_k_top_p_pytorch(logits.clone(), k, p)
    assert filtered.shape == logits.shape
    assert torch.isfinite(filtered).any()
    assert 0 in (filtered[0] > float("-inf")).nonzero(as_tuple=False).view(-1).tolist()

    top_p_only = _apply_top_k_top_p_pytorch(logits.clone(), None, p)
    finite_p = (top_p_only[0] > float("-inf")).nonzero(as_tuple=False).view(-1)
    assert 0 in finite_p.tolist()
    assert finite_p.numel() >= 1
    assert finite_p.numel() < logits.shape[-1]


def test_sampler_top_k_restricts_softmax_mass() -> None:
    """With temp>0, top-k must zero-out discarded tokens before sampling.

    vLLM clears top_k/top_p when temperature==0, so exercise the random path
    with ``random_sample`` mocked.
    """
    import vllm_ascend._310p.worker.v2.sampler as sampler_mod

    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=5)
    _add_request(sampler, 0, 2, SamplingParams(temperature=0.8, top_k=2, top_p=1.0, seed=7))
    sampler.apply_staged_writes()
    # max at idx1, second at idx2; top_k=2 must keep only {1,2}
    logits = torch.tensor([[1.0, 5.0, 4.0, 0.0, -2.0]], dtype=torch.float32)
    captured: dict[str, torch.Tensor] = {}

    def _capture_and_argmax(probs: torch.Tensor, generators):
        del generators
        captured["probs"] = probs.detach().cpu().clone()
        return probs.argmax(dim=-1)

    with patch.object(sampler_mod, "random_sample", side_effect=_capture_and_argmax):
        out = sampler(logits, _make_sampler_batch())

    probs = captured["probs"][0]
    assert probs[3:].sum().item() == pytest.approx(0.0, abs=1e-6)
    assert probs[0].item() == pytest.approx(0.0, abs=1e-6)
    assert probs[1:3].sum().item() == pytest.approx(1.0, abs=1e-5)
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 1


def test_sampler_top_k_one_matches_argmax_with_temperature() -> None:
    """top_k=1 leaves one candidate; sampled token equals global argmax."""
    import vllm_ascend._310p.worker.v2.sampler as sampler_mod

    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=5)
    _add_request(sampler, 0, 2, SamplingParams(temperature=0.9, top_k=1, top_p=1.0, seed=3))
    sampler.apply_staged_writes()
    logits = torch.tensor([[0.2, 0.1, 3.0, 1.5, -1.0]], dtype=torch.float32)

    def _argmax_sample(probs: torch.Tensor, generators):
        del generators
        return probs.argmax(dim=-1)

    with patch.object(sampler_mod, "random_sample", side_effect=_argmax_sample):
        out = sampler(logits, _make_sampler_batch())
    assert int(out.sampled_token_ids.view(-1)[0].item()) == int(logits.argmax(dim=-1).item())


def test_sampler_top_p_restricts_softmax_mass() -> None:
    """top_p must drop the long tail before sampling (MRV1-style mask contract)."""
    import vllm_ascend._310p.worker.v2.sampler as sampler_mod

    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=5)
    _add_request(sampler, 0, 2, SamplingParams(temperature=0.8, top_k=-1, top_p=0.5, seed=11))
    sampler.apply_staged_writes()
    logits = torch.tensor([[5.0, 4.0, 1.0, 0.0, -1.0]], dtype=torch.float32)
    captured: dict[str, torch.Tensor] = {}

    def _capture_and_argmax(probs: torch.Tensor, generators):
        del generators
        captured["probs"] = probs.detach().cpu().clone()
        return probs.argmax(dim=-1)

    with patch.object(sampler_mod, "random_sample", side_effect=_capture_and_argmax):
        out = sampler(logits, _make_sampler_batch())

    probs = captured["probs"][0]
    assert probs[0].item() == pytest.approx(1.0, abs=1e-5) or probs[:2].sum().item() == pytest.approx(1.0, abs=1e-5)
    assert probs[2:].sum().item() == pytest.approx(0.0, abs=1e-5)
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 0


@patch("vllm_ascend._310p.worker.v2.block_table.is_pin_memory_available", return_value=False)
def test_block_tables_use_cpu_metadata_for_gather_and_slot_mapping(_pin_memory) -> None:
    block_tables = Ascend310PBlockTables(
        block_sizes=[4],
        max_num_reqs=3,
        max_num_batched_tokens=8,
        max_num_blocks_per_group=[4],
        device=torch.device("cpu"),
        kernel_block_sizes=[4],
    )
    block_tables.append_block_ids(0, ([10, 11],), overwrite=True)
    block_tables.append_block_ids(1, ([20],), overwrite=True)

    gathered = block_tables.gather_block_tables(np.array([1, 0], dtype=np.int32), num_reqs_padded=3)
    torch.testing.assert_close(gathered[0][0, :2], torch.tensor([20, 0], dtype=torch.int32))
    torch.testing.assert_close(gathered[0][1, :2], torch.tensor([10, 11], dtype=torch.int32))
    torch.testing.assert_close(gathered[0][2], torch.zeros_like(gathered[0][2]))

    slots = block_tables.compute_slot_mappings(
        np.array([1, 0], dtype=np.int32),
        np.array([0, 2, 4], dtype=np.int32),
        np.array([0, 1, 4, 5, 0, 0, 0, 0], dtype=np.int64),
        num_tokens_padded=8,
    )
    torch.testing.assert_close(
        slots,
        torch.tensor([[80, 81, 44, 45, -1, -1, -1, -1]], dtype=torch.int32),
    )


@patch("vllm_ascend._310p.worker.v2.block_table.is_pin_memory_available", return_value=False)
def test_block_table_expands_logical_blocks_to_310p_kernel_blocks(_pin_memory) -> None:
    block_tables = Ascend310PBlockTables(
        block_sizes=[128],
        max_num_reqs=1,
        max_num_batched_tokens=2,
        max_num_blocks_per_group=[1],
        device=torch.device("cpu"),
        kernel_block_sizes=[64],
    )
    block_tables.append_block_ids(0, ([7],), overwrite=True)
    assert block_tables.block_tables_cpu[0][0, :2].tolist() == [14, 15]


@pytest.mark.skipif(
    not hasattr(AttentionGroup, "_with_kernel_block_table"),
    reason="This vLLM version does not map block tables in AttentionGroup",
)
@pytest.mark.parametrize("for_capture", [False, True])
@patch("vllm_ascend._310p.worker.v2.block_table.is_pin_memory_available", return_value=False)
def test_attention_metadata_uses_preexpanded_310p_block_table(_pin_memory, for_capture: bool) -> None:
    block_tables = Ascend310PBlockTables(
        block_sizes=[128],
        max_num_reqs=1,
        max_num_batched_tokens=2,
        max_num_blocks_per_group=[1],
        device=torch.device("cpu"),
        kernel_block_sizes=[64],
    )
    block_tables.append_block_ids(0, ([7],), overwrite=True)
    (kernel_block_table,) = block_tables.gather_block_tables(np.array([0]), num_reqs_padded=1)
    common_metadata = MagicMock(block_table_tensor=kernel_block_table)
    builder = MagicMock()
    group = AttentionGroup(
        backend=MagicMock(),
        layer_names=["layer"],
        kv_cache_spec=MagicMock(block_size=128),
        kv_cache_group_id=0,
        kernel_block_size=64,
        metadata_builders=[builder],
    )
    builder.block_table_is_kernel_granular = True

    if for_capture:
        group.build_metadata_for_cudagraph_capture(common_metadata)
        (received_metadata,) = builder.build_for_cudagraph_capture.call_args.args
    else:
        group.build_metadata(common_metadata)
        _, received_metadata = builder.build.call_args.args

    assert received_metadata.block_table_tensor is kernel_block_table
    assert received_metadata.block_table_tensor.tolist() == [[14, 15]]


def test_initialize_kv_cache_marks_310p_target_and_draft_groups(monkeypatch) -> None:
    target_group = SimpleNamespace(metadata_builders=[SimpleNamespace()])
    draft_group = SimpleNamespace(metadata_builders=[SimpleNamespace()])
    target_groups = [[target_group]]
    runner = MagicMock()
    runner.device = torch.device("cpu")
    runner.max_model_len = 512
    runner.speculator = MagicMock(spec=model_runner_module.DraftModelSpeculator)
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=256), uses_slot_mapping=True)],
        needs_kv_cache_zeroing=False,
    )

    def set_draft_attn(model_state, config, block_tables, input_buffers, attn_groups, *, kernel_block_sizes=None):
        assert block_tables is runner.block_tables
        assert attn_groups is target_groups
        runner.speculator.attn_groups = [[draft_group]]

    def init_draft_graph(cudagraph_mode):
        assert target_group.metadata_builders[0].block_table_is_kernel_granular
        assert draft_group.metadata_builders[0].block_table_is_kernel_granular

    runner.speculator.set_attn.side_effect = set_draft_attn
    runner.speculator.init_cudagraph_manager.side_effect = init_draft_graph
    monkeypatch.setattr(
        model_runner_module, "init_attn_backend", Mock(return_value=(target_groups, MagicMock(), [128]))
    )
    monkeypatch.setattr(model_runner_module, "Ascend310PBlockTables", Mock())
    monkeypatch.setattr(model_runner_module, "initialize_mamba_ssu_backend", Mock())
    monkeypatch.setattr(model_runner_module, "ModelAclGraphManager310", Mock())
    monkeypatch.setattr(model_runner_module, "check_attention_cp_compatibility", Mock())
    monkeypatch.setattr(model_runner_module, "get_shared_kv_cache_layers", Mock(return_value={}))
    monkeypatch.setattr(model_runner_module, "bind_kv_cache_to_layers", Mock())
    monkeypatch.setattr(model_runner_module, "get_kv_connector", Mock())

    NPUModelRunner310V2.initialize_kv_cache(runner, kv_cache_config)

    runner.speculator.init_cudagraph_manager.assert_called_once()


def test_kv_cache_allocation_uses_separate_nz_k_and_v() -> None:
    class FakeAttentionSpec:
        block_size = 128
        num_states = 128
        page_size_bytes = 4096
        num_kv_heads = 2
        head_size = 128
        head_size_v = 128
        dtype = torch.float16

    class FakeBackend:
        @staticmethod
        def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size, cache_type):
            del cache_type
            return (2, num_blocks, num_kv_heads * head_size // 16, block_size, 16)

    spec = FakeAttentionSpec()
    kv_cache_config = SimpleNamespace(
        num_blocks=2,
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec, layer_names=["model.layers.0.self_attn"])],
        kv_cache_tensors=[
            SimpleNamespace(
                size=8192,
                # Both supported versions use the #51718 layer descriptor.
                layers=["model.layers.0.self_attn"],
            )
        ],
    )
    runner = object.__new__(NPUModelRunner310V2)
    runner.device = torch.device("cpu")
    runner.cache_config = SimpleNamespace(cache_dtype="auto")
    runner.kernel_block_sizes = [64]
    runner.attn_groups = [[SimpleNamespace(backend=FakeBackend, layer_names=["model.layers.0.self_attn"])]]

    allocations = []

    def empty_with_format(*, size, dtype, device, acl_format):
        allocations.append((size, dtype, device, acl_format))
        return torch.zeros(size, dtype=dtype, device=device)

    with (
        patch.object(model_runner_module, "AttentionSpec", FakeAttentionSpec),
        patch.object(model_runner_module, "AscendAttentionBackend310", FakeBackend),
        patch.object(model_runner_module.torch_npu, "empty_with_format", empty_with_format, create=True),
    ):
        caches = runner._allocate_kv_cache_tensors(kv_cache_config, {})

    k_cache, v_cache = caches["model.layers.0.self_attn"]
    assert k_cache.data_ptr() != v_cache.data_ptr()
    assert len(allocations) == 2
    assert all(allocation[3] == model_runner_module.ACL_FORMAT_FRACTAL_NZ for allocation in allocations)


def test_main_attention_descriptor_allocates_private_kv_per_layer() -> None:
    class FakeAttentionSpec:
        block_size = 128
        num_states = 128
        page_size_bytes = 128 * 2 * (128 + 128) * 2
        num_kv_heads = 2
        head_size = 128
        head_size_v = 128
        dtype = torch.float16

    class FakeBackend:
        @staticmethod
        def get_kv_cache_shape(
            num_blocks,
            block_size,
            num_kv_heads,
            head_size,
            cache_type,
        ):
            del cache_type
            return (
                2,
                num_blocks,
                num_kv_heads * head_size // 16,
                block_size,
                16,
            )

    spec = FakeAttentionSpec()
    layer_names = [
        "model.layers.0.self_attn",
        "model.layers.2.self_attn",
    ]
    kv_cache_config = SimpleNamespace(
        num_blocks=2,
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=spec,
                layer_names=layer_names,
            )
        ],
        kv_cache_tensors=[
            SimpleNamespace(
                size=spec.page_size_bytes * 100,
                layers=layer_names,
            )
        ],
    )
    runner = object.__new__(NPUModelRunner310V2)
    runner.device = torch.device("cpu")
    runner.cache_config = SimpleNamespace(cache_dtype="auto")
    runner.kernel_block_sizes = [64]
    runner.attn_groups = [[SimpleNamespace(backend=FakeBackend, layer_names=layer_names)]]
    allocations = []

    def empty_with_format(*, size, dtype, device, acl_format):
        allocations.append((size, dtype, device, acl_format))
        return torch.zeros(size, dtype=dtype, device=device)

    with (
        patch.object(model_runner_module, "AttentionSpec", FakeAttentionSpec),
        patch.object(
            model_runner_module,
            "AscendAttentionBackend310",
            FakeBackend,
        ),
        patch.object(
            model_runner_module.torch_npu,
            "empty_with_format",
            empty_with_format,
            create=True,
        ),
    ):
        caches = runner._allocate_kv_cache_tensors(kv_cache_config, {})

    assert len(allocations) == 4
    assert caches[layer_names[0]][0].shape[0] == (kv_cache_config.num_blocks * 2)
    assert caches[layer_names[0]][0].data_ptr() != caches[layer_names[1]][0].data_ptr()
    for layer_name in layer_names:
        k_cache, v_cache = caches[layer_name]
        assert (k_cache.nbytes + v_cache.nbytes) == kv_cache_config.num_blocks * spec.page_size_bytes


def test_model_state_uses_greedy_sampler() -> None:
    model_state = object.__new__(Ascend310PModelState)
    model_state.rope_state = None
    # AscendModelState.prepare_inputs probes the engram hook via self.model.
    model_state.model = SimpleNamespace()

    model_inputs = model_state.prepare_inputs(SimpleNamespace(), req_states=None)
    sampler, speculator = model_state.custom_sampler(object())

    assert model_inputs == {}
    assert isinstance(sampler, Ascend310PSampler)
    assert speculator is None


def test_model_state_refreshes_full_graph_seq_lens_buffers() -> None:
    model_state = object.__new__(Ascend310PModelState)
    model_state._capture_seq_lens_by_ptr = {}
    shared_capture_buffer = torch.full((4,), -1, dtype=torch.int32)
    second_capture_buffer = torch.full((3,), -1, dtype=torch.int32)

    model_state._record_capture_seq_lens(shared_capture_buffer[:2])
    model_state._record_capture_seq_lens(shared_capture_buffer)
    model_state._record_capture_seq_lens(second_capture_buffer)
    model_state._refresh_capture_seq_lens(torch.tensor([17, 9], dtype=torch.int32))

    torch.testing.assert_close(shared_capture_buffer, torch.tensor([17, 9, 0, 0], dtype=torch.int32))
    torch.testing.assert_close(second_capture_buffer, torch.tensor([17, 9, 0], dtype=torch.int32))


def test_model_state_only_refreshes_seq_lens_for_full_runtime() -> None:
    model_state = object.__new__(Ascend310PModelState)
    capture_seq_lens = torch.full((2,), -1, dtype=torch.int32)
    model_state._capture_seq_lens_by_ptr = {}
    capture_batch = SimpleNamespace(seq_lens=capture_seq_lens)
    input_batch = SimpleNamespace(seq_lens=torch.tensor([11, 12], dtype=torch.int32))

    with patch.object(AscendModelState, "prepare_attn", return_value={}):
        model_state.prepare_attn(
            capture_batch,
            CUDAGraphMode.NONE,
            (),
            object(),
            [],
            object(),
            for_capture=True,
        )
        model_state.prepare_attn(input_batch, CUDAGraphMode.PIECEWISE, (), object(), [], object())
        torch.testing.assert_close(capture_seq_lens, torch.full((2,), -1, dtype=torch.int32))

        model_state.prepare_attn(input_batch, CUDAGraphMode.FULL, (), object(), [], object())
        torch.testing.assert_close(capture_seq_lens, input_batch.seq_lens)


def test_worker_selects_v2_runner_on_310p() -> None:
    atb_ops = MagicMock()
    atb_ops._register_atb_extensions = MagicMock()
    profiler = MagicMock()
    profiler.dynamic_profile = MagicMock()
    with patch.dict(
        sys.modules,
        {
            "torch_npu.op_plugin": MagicMock(),
            "torch_npu.op_plugin.atb": MagicMock(),
            "torch_npu.op_plugin.atb._atb_ops": atb_ops,
            "torch_npu.profiler": profiler,
        },
    ):
        from vllm_ascend._310p.worker_310p import NPUWorker310

    worker = object.__new__(NPUWorker310)
    worker.vllm_config = SimpleNamespace()
    worker.device = torch.device("cpu")
    with patch("vllm_ascend._310p.worker.v2.model_runner.NPUModelRunner310V2") as runner_cls:
        worker.model_runner = worker._create_model_runner()
    runner_cls.assert_called_once_with(worker.vllm_config, worker.device)


@pytest.mark.parametrize(
    ("block_sizes", "head_sizes", "expected_kernel_size"),
    [([64], [128], 64), ([128], [128], 128), ([128], [256], 64), ([256], [128], 128), ([128, 64], [128, 128], 64)],
)
def test_adjust_kernel_block_sizes_respects_physical_blocks(block_sizes, head_sizes, expected_kernel_size):
    class FakeAttentionSpec:
        def __init__(self, block_size, head_size):
            self.block_size = block_size
            self.head_size = head_size

    from vllm_ascend.core import kv_cache_compat

    class FakeUniformTypeKVCacheSpecs:
        def __init__(self, specs):
            self.kv_cache_specs = dict(enumerate(specs))

    specs = [FakeAttentionSpec(b, h) for b, h in zip(block_sizes, head_sizes)]
    group_spec = specs[0] if len(specs) == 1 else FakeUniformTypeKVCacheSpecs(specs)
    runner = object.__new__(NPUModelRunner310V2)
    runner.kernel_block_sizes = [128]
    runner.attn_groups = [
        [SimpleNamespace(backend=SimpleNamespace(get_supported_kernel_block_sizes=lambda: [128, 64]))]
    ]
    config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=group_spec, layer_names=list(range(len(specs))))]
    )
    with (
        patch.object(model_runner_module, "AttentionSpec", FakeAttentionSpec),
        patch.object(kv_cache_compat, "UniformTypeKVCacheSpecs", FakeUniformTypeKVCacheSpecs),
    ):
        runner._adjust_kernel_block_sizes(config)
    assert runner.kernel_block_sizes == [expected_kernel_size]
    assert all(b % expected_kernel_size == 0 for b in block_sizes)


def test_adjust_kernel_block_sizes_rejects_incompatible_physical_blocks():
    class FakeAttentionSpec:
        block_size = 96
        head_size = 128

    runner = object.__new__(NPUModelRunner310V2)
    runner.kernel_block_sizes = [128]
    runner.attn_groups = [
        [SimpleNamespace(backend=SimpleNamespace(get_supported_kernel_block_sizes=lambda: [128, 64]))]
    ]
    config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=FakeAttentionSpec(), layer_names=["layer"])]
    )
    with (
        patch.object(model_runner_module, "AttentionSpec", FakeAttentionSpec),
        pytest.raises(NotImplementedError, match="divides every attention cache block size"),
    ):
        runner._adjust_kernel_block_sizes(config)
