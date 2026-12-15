# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""310P MRv2 model-runner behaviour: config gates, KV-cache layout and flows."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

import vllm_ascend._310p.worker.v2.model_runner as model_runner_module
import vllm_ascend._310p.worker.v2.model_state as model_state_module
from vllm_ascend._310p.worker.v2.model_runner import NPUModelRunner310V2
from vllm_ascend._310p.worker.v2.model_state import (
    Ascend310PMambaHybridModelState,
)
from vllm_ascend._310p.worker.v2.spec_decode.mtp_speculator import AscendMTPSpeculator310
from vllm_ascend._310p.worker.v2.spec_utils import set_async_mtp_commit
from vllm_ascend._310p.worker.v2.states import Ascend310PStagedWriteTensor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

pytestmark = pytest.mark.usefixtures("sampling_kernel_overrides", "cpu_top_k_top_p")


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
    connector_factory = Mock()
    monkeypatch.setattr(model_runner_module, "get_kv_connector", connector_factory)

    NPUModelRunner310V2.initialize_kv_cache(runner, kv_cache_config)

    if model_runner_module.vllm_version_is("0.34.0"):
        connector_factory.assert_called_once_with(runner.vllm_config, caches)
    else:
        connector_factory.assert_called_once_with(
            runner.vllm_config, runner.kv_cache_config, caches, runner.output_copy_stream
        )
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


@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize("draft_count", [0, 1, 2, 3])
def test_dynamic_mtp_commits_mamba_state_before_narrower_query(monkeypatch, prefix_caching, draft_count):
    monkeypatch.setattr(Ascend310PMambaHybridModelState, "mamba_prefix_caching", prefix_caching)
    monkeypatch.setattr(model_state_module, "is_conv_state_dim_first", lambda: True)
    state = object.__new__(Ascend310PMambaHybridModelState)
    state._num_accepted_tokens_cpu = np.array([1, 4], dtype=np.int32)
    conv = torch.arange(10 * 2 * 6).reshape(10, 2, 6)
    ssm = torch.arange(10 * 2).reshape(10, 2)
    state._mamba_group_ids = [0]
    state._mamba_copy_funcs_by_group = {0: (torch.conv1d, torch.clone)}
    state._get_mamba_group_info = Mock(return_value=([0], SimpleNamespace(block_size=16)))
    state.vllm_config = SimpleNamespace(
        num_speculative_tokens=3,
        compilation_config=SimpleNamespace(static_forward_context={"gdn": SimpleNamespace(kv_cache=(conv, ssm))}),
    )
    kv_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["gdn"])])
    if prefix_caching:
        state._mamba_state_idx_cpu = np.array([0, 1], dtype=np.int32)
    base_block = 4 if prefix_caching else 3
    input_batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([1], dtype=np.int32),
        num_scheduled_tokens=np.array([draft_count + 1], dtype=np.int32),
        num_draft_tokens_per_req=np.array([draft_count], dtype=np.int32),
        block_tables_np=(np.array([[3, 4, 5, 6, 7]]),),
        num_computed_tokens_np=np.array([20 if prefix_caching else 10]),
    )
    conv_before = conv.clone()
    ssm_before = ssm.clone()

    state.preprocess_state(input_batch, (), kv_config, None)

    if draft_count < 3:
        conv_before[base_block, ..., :3] = conv_before[base_block, ..., 3:].clone()
        ssm_before[base_block] = ssm_before[base_block + 3]
    torch.testing.assert_close(conv, conv_before)
    torch.testing.assert_close(ssm, ssm_before)
    assert state._num_accepted_tokens_cpu.tolist() == [1, 1 if draft_count < 3 else 4]


@pytest.mark.parametrize("draft_count", [1, 2])
def test_dynamic_mtp_full_padding_uses_active_query_width(monkeypatch, draft_count):
    state = object.__new__(Ascend310PMambaHybridModelState)
    state.device = torch.device("cpu")
    state.model_config = SimpleNamespace(max_model_len=128)
    state.vllm_config = SimpleNamespace(num_speculative_tokens=3)
    state._num_accepted_tokens_cpu = np.array([1, 2])
    state._accepted_tokens_staging = torch.empty(4, dtype=torch.int32)
    state._accepted_tokens_staging_np = state._accepted_tokens_staging.numpy()
    state._capture_seq_lens_by_ptr = {}
    query_len = draft_count + 1
    input_batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=4,
        num_tokens=2 * query_len,
        num_tokens_after_padding=4 * query_len,
        idx_mapping_np=np.array([0, 1]),
        is_prefilling_np=np.array([False, False]),
        num_scheduled_tokens=np.array([query_len, query_len]),
        num_draft_tokens_per_req=np.array([draft_count, draft_count]),
        query_start_loc_np=np.arange(5, dtype=np.int32) * query_len,
        query_start_loc=torch.arange(5, dtype=torch.int32) * query_len,
        seq_lens_np=np.array([20, 30, 0, 0]),
        seq_lens=torch.tensor([20, 30, 0, 0]),
        dcp_local_seq_lens=None,
        mamba_prefill_checkpoints=None,
        positions=None,
        attn_state=None,
    )
    build_metadata = Mock(return_value={})
    monkeypatch.setattr(model_state_module, "build_attn_metadata", build_metadata)
    state.prepare_attn(input_batch, CUDAGraphMode.FULL, (), torch.empty(0), [], None)

    metadata = build_metadata.call_args.kwargs
    assert metadata["num_actual_reqs"] == 2
    mamba_metadata = metadata["model_specific_attn_metadata"]
    assert mamba_metadata.num_decode_draft_tokens_cpu.tolist() == [draft_count] * 4
    assert mamba_metadata.num_accepted_tokens.tolist() == [1, 2, 1, 1]


def test_sample_tokens_clears_mirror_published_by_deferred_commit(monkeypatch):
    runner = object.__new__(NPUModelRunner310V2)
    speculator = object.__new__(AscendMTPSpeculator310)
    speculator.use_dcp = False
    speculator._last_num_rejected_cpu = torch.tensor([3])
    runner.speculator = speculator
    runner.num_speculative_steps = 1
    runner.pp_handler = runner.pcp_manager = None
    runner.model_state = SimpleNamespace(recoverssm=None)
    runner.execute_model_state = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=1, num_tokens=2, idx_mapping_np=np.array([0])),
        num_spec_tokens_to_schedule=1,
    )
    output = object()

    def publish_rejections():
        speculator._last_num_rejected_cpu = torch.tensor([1])

    commit = Mock(side_effect=publish_rejections)

    def sample_tokens(self, grammar_output):
        assert self._async_mtp_eligible
        assert self.speculator._last_num_rejected_cpu is None
        # K=1 returns from propose without consuming the deferred callback.
        set_async_mtp_commit(commit)
        return output

    monkeypatch.setattr(NPUModelRunner, "sample_tokens", sample_tokens)
    assert runner.sample_tokens(None) is output
    commit.assert_called_once_with()
    assert speculator._last_num_rejected_cpu is None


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


def test_310p_v2_does_not_advertise_shared_kv_backing() -> None:
    assert NPUModelRunner310V2.supports_standardized_shared_kv_backing is False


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


def test_decode_index_staging_waits_before_reusing_cpu_buffer() -> None:
    runner = object.__new__(NPUModelRunner310V2)
    runner._decode_index_copy_done = None
    pending: list[np.ndarray] = []
    transferred: list[list[int]] = []

    def buffer():
        host = np.zeros(3, dtype=np.int64)
        device = SimpleNamespace(device=SimpleNamespace(type="npu"))

        def copy_to_gpu(count):
            pending.append(host[:count])
            return device

        return SimpleNamespace(np=host, copy_to_gpu=copy_to_gpu)

    runner._decode_req_indices = buffer()
    runner._decode_input_indices = buffer()
    event = MagicMock()
    event.synchronize.side_effect = lambda: transferred.extend(view.tolist() for view in pending)

    with patch.object(torch.npu, "Event", return_value=event):
        runner._stage_decode_indices([1, 0, 2], [0, 1, 2])
        runner._stage_decode_indices([0, 1, 2], [0, 1, 2])

    assert transferred == [[1, 0, 2], [0, 1, 2]]
    event.synchronize.assert_called_once_with()
    assert event.record.call_count == 2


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
