# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the Engram replayed-slots Triton JIT warmup wrapper."""

import ast
import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.triton import engram_replayed_slots as rs
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel


def _kernel_arg_names() -> tuple[str, ...]:
    definition = rs.PadV2ReplayedSlotsKernel.kernel
    return tuple(inspect.signature(getattr(definition, "fn", definition)).parameters)


def _make_mock_wrapper(mock_kernel: MagicMock) -> rs.PadV2ReplayedSlotsKernel:
    mock_kernel.arg_names = _kernel_arg_names()
    wrapper = rs.PadV2ReplayedSlotsKernel()
    wrapper.kernel = mock_kernel
    return wrapper


def test_wrapper_uses_ascend_base_class():
    assert isinstance(rs._PAD_V2_REPLAYED_SLOTS_KERNEL, AscendTritonJitKernel)
    # The no-Triton CPU shim drops JIT metadata; inspect the actual declaration.
    kernel = rs._pad_v2_replayed_slots_kernel
    source = ast.parse(inspect.getsource(getattr(kernel, "fn", kernel)))
    function = source.body[0]
    assert isinstance(function, ast.FunctionDef)
    jit = function.decorator_list[0]
    assert isinstance(jit, ast.Call)
    declared_do_not_specialize = set(
        next(ast.literal_eval(kw.value) for kw in jit.keywords if kw.arg == "do_not_specialize")
    )
    assert {"group_stride", "replay_window"}.issubset(declared_do_not_specialize)
    if hasattr(kernel, "do_not_specialize"):
        runtime_do_not_specialize = {
            kernel.arg_names[idx] if isinstance(idx, int) else idx for idx in kernel.do_not_specialize
        }
        assert {"group_stride", "replay_window"}.issubset(runtime_do_not_specialize)


@pytest.mark.parametrize("slot_mappings_dtype", [torch.int32, torch.int64])
def test_compile_key_and_warmup_inputs_are_stride_and_window_invariant(slot_mappings_dtype):
    keys = rs._PAD_V2_REPLAYED_SLOTS_KERNEL.get_warmup_keys(
        slot_mappings_dtype=slot_mappings_dtype,
        positions_dtype=torch.int64,
        num_groups=2,
    )
    (key,) = keys
    assert key.slot_mappings_dtype == slot_mappings_dtype
    assert key.positions_dtype == torch.int64
    assert key.num_groups == 2
    assert key.block == 1024

    inputs = rs._PAD_V2_REPLAYED_SLOTS_KERNEL.warmup_inputs(key)
    assert inputs["slot_mappings"].dtype == slot_mappings_dtype
    assert inputs["slot_mappings"].strides == (16, 1)
    assert inputs["cacheable_groups"].dtype == torch.int32
    assert inputs["cacheable_groups"].shape == (2,)
    assert inputs["query_start_loc"].dtype == torch.int32
    assert inputs["positions"].dtype == torch.int64
    assert inputs["replay_start"].dtype == torch.int32
    assert inputs["replay_window"] == 16
    assert inputs["pad_slot_id"] == PAD_SLOT_ID
    assert inputs["NUM_GROUPS"] == 2
    assert inputs["BLOCK"] == 1024
    assert inputs["num_reqs"] == 1


@patch.object(rs, "HAS_TRITON", True)
def test_register_respects_gates_and_active_window():
    registry = make_registry(None)

    with registry.activate():
        assert (
            rs.register_pad_v2_replayed_slots_warmup(
                slot_mappings_dtype=torch.int32,
                group_stride=8192,
                positions_dtype=torch.int64,
                replay_window=0,
                num_groups=2,
            )
            is False
        )
        assert (
            rs.register_pad_v2_replayed_slots_warmup(
                slot_mappings_dtype=torch.int32,
                group_stride=8192,
                positions_dtype=torch.int64,
                replay_window=4096,
                num_groups=0,
            )
            is False
        )
        assert (
            rs.register_pad_v2_replayed_slots_warmup(
                slot_mappings_dtype=torch.int32,
                group_stride=0,
                positions_dtype=torch.int64,
                replay_window=4096,
                num_groups=2,
            )
            is False
        )
    assert len(registry) == 0

    with registry.activate():
        assert (
            rs.register_pad_v2_replayed_slots_warmup(
                slot_mappings_dtype=torch.int32,
                group_stride=8192,
                positions_dtype=torch.int64,
                replay_window=4096,
                num_groups=2,
            )
            is True
        )
    assert len(registry) == 1

    # Outside a window: reports eligibility without mutating the registry.
    assert (
        rs.register_pad_v2_replayed_slots_warmup(
            slot_mappings_dtype=torch.int32,
            group_stride=100,
            positions_dtype=torch.int64,
            replay_window=4096,
            num_groups=2,
        )
        is True
    )
    assert len(registry) == 1

    with patch.object(rs, "HAS_TRITON", False), registry.activate():
        assert (
            rs.register_pad_v2_replayed_slots_warmup(
                slot_mappings_dtype=torch.int32,
                group_stride=8192,
                positions_dtype=torch.int64,
                replay_window=4096,
                num_groups=2,
            )
            is False
        )
    assert len(registry) == 1


@patch.object(rs, "HAS_TRITON", True)
def test_engram_model_state_registers_local_and_pcp_layouts():
    from vllm_ascend.models.deepseek_v41.engram import model_state as engram_state
    from vllm_ascend.worker.v2.model_states.default import PostKVWarmupContext

    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(prefix_replay_tokens=4096, prefix_cacheable=True),
            SimpleNamespace(prefix_replay_tokens=0, prefix_cacheable=False),
            SimpleNamespace(prefix_replay_tokens=2048, prefix_cacheable=True),
        ]
    )
    local_slot_mappings = torch.zeros((3, 8192), dtype=torch.int32)
    positions = torch.zeros(8192, dtype=torch.int64)
    context = PostKVWarmupContext(
        kv_cache_config=kv_cache_config,
        block_tables=SimpleNamespace(slot_mappings=local_slot_mappings),
        input_buffers=SimpleNamespace(positions=positions),
    )

    # Same-dtype local (stride 8192) and PCP (stride 100) deduplicate to 1 key.
    same_dtype_registry = make_registry(None)
    state = object.__new__(engram_state.EngramModelState)
    state._replay_groups = None
    state.pcp_manager = SimpleNamespace(_global_batch_slot_mappings=torch.zeros((3, 100), dtype=torch.int32))
    with same_dtype_registry.activate():
        assert state.register_post_kv_warmup(context) == 1

    # Registration must not allocate or mutate self._replay_groups.
    assert state._replay_groups is None
    registrations = same_dtype_registry._registrations[rs._PAD_V2_REPLAYED_SLOTS_KERNEL]
    assert len(registrations) == 1
    keys = {
        key
        for args, kwargs in registrations
        for key in rs._PAD_V2_REPLAYED_SLOTS_KERNEL.get_warmup_keys(*args, **kwargs)
    }
    assert keys == {
        rs.PadV2ReplayedSlotsKernel.CompileKey(
            slot_mappings_dtype=torch.int32,
            positions_dtype=torch.int64,
            num_groups=2,
            block=1024,
        ),
    }

    # Distinct-dtype local (int32) and PCP (int64) register 2 keys.
    distinct_dtype_registry = make_registry(None)
    state.pcp_manager = SimpleNamespace(_global_batch_slot_mappings=torch.zeros((3, 100), dtype=torch.int64))
    with distinct_dtype_registry.activate():
        assert state.register_post_kv_warmup(context) == 2

    assert state._replay_groups is None
    distinct_registrations = distinct_dtype_registry._registrations[rs._PAD_V2_REPLAYED_SLOTS_KERNEL]
    assert len(distinct_registrations) == 2
    distinct_keys = {
        key
        for args, kwargs in distinct_registrations
        for key in rs._PAD_V2_REPLAYED_SLOTS_KERNEL.get_warmup_keys(*args, **kwargs)
    }
    assert distinct_keys == {
        rs.PadV2ReplayedSlotsKernel.CompileKey(
            slot_mappings_dtype=torch.int32,
            positions_dtype=torch.int64,
            num_groups=2,
            block=1024,
        ),
        rs.PadV2ReplayedSlotsKernel.CompileKey(
            slot_mappings_dtype=torch.int64,
            positions_dtype=torch.int64,
            num_groups=2,
            block=1024,
        ),
    }


@patch.object(rs, "HAS_TRITON", True)
def test_engram_model_state_skips_when_no_replay_or_no_slot_mappings():
    from vllm_ascend.models.deepseek_v41.engram import model_state as engram_state
    from vllm_ascend.worker.v2.model_states.default import PostKVWarmupContext

    registry = make_registry(None)
    state = object.__new__(engram_state.EngramModelState)
    state._replay_groups = (0, torch.tensor([0], dtype=torch.int32))
    state.pcp_manager = None

    with registry.activate():
        assert (
            state.register_post_kv_warmup(
                PostKVWarmupContext(
                    kv_cache_config=None,
                    block_tables=SimpleNamespace(slot_mappings=torch.zeros((1, 64), dtype=torch.int32)),
                    input_buffers=SimpleNamespace(positions=torch.zeros(64, dtype=torch.int64)),
                )
            )
            == 0
        )
        state._replay_groups = (4096, torch.tensor([0], dtype=torch.int32))
        assert state.register_post_kv_warmup(PostKVWarmupContext()) == 0
        # Missing positions buffer skips registration instead of guessing a dtype.
        assert (
            state.register_post_kv_warmup(
                PostKVWarmupContext(
                    block_tables=SimpleNamespace(slot_mappings=torch.zeros((1, 64), dtype=torch.int32)),
                    input_buffers=None,
                )
            )
            == 0
        )
        assert (
            state.register_post_kv_warmup(
                PostKVWarmupContext(
                    block_tables=SimpleNamespace(slot_mappings=torch.zeros((1, 64), dtype=torch.int32)),
                    input_buffers=SimpleNamespace(positions=None),
                )
            )
            == 0
        )
        zero_stride = torch.zeros(64, dtype=torch.int32).as_strided((2, 64), (0, 1))
        assert (
            state.register_post_kv_warmup(
                PostKVWarmupContext(
                    block_tables=SimpleNamespace(slot_mappings=zero_stride),
                    input_buffers=SimpleNamespace(positions=torch.zeros(64, dtype=torch.int64)),
                )
            )
            == 0
        )
        state._replay_groups = None
        assert (
            state.register_post_kv_warmup(
                PostKVWarmupContext(
                    kv_cache_config=None,
                    block_tables=SimpleNamespace(slot_mappings=torch.zeros((1, 64), dtype=torch.int32)),
                )
            )
            == 0
        )
    assert len(registry) == 0


@pytest.mark.parametrize(
    ("enable_prefix_caching", "kv_transfer_config", "has_kv_transfer_attr", "expected_registrations"),
    [
        (False, None, True, 0),
        (False, SimpleNamespace(kv_connector="ExampleConnector"), True, 1),
        (True, None, True, 1),
        (True, SimpleNamespace(kv_connector="ExampleConnector"), True, 1),
        (None, None, True, 1),
        (False, None, False, 1),
    ],
)
@patch.object(rs, "HAS_TRITON", True)
def test_engram_model_state_prefix_replay_config_gate(
    enable_prefix_caching,
    kv_transfer_config,
    has_kv_transfer_attr,
    expected_registrations,
):
    from vllm_ascend.models.deepseek_v41.engram import model_state as engram_state
    from vllm_ascend.worker.v2.model_states.default import PostKVWarmupContext

    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(prefix_replay_tokens=4096, prefix_cacheable=False),
            SimpleNamespace(prefix_replay_tokens=0, prefix_cacheable=True),
        ]
    )
    context = PostKVWarmupContext(
        kv_cache_config=kv_cache_config,
        block_tables=SimpleNamespace(slot_mappings=torch.zeros((2, 8192), dtype=torch.int32)),
        input_buffers=SimpleNamespace(positions=torch.zeros(8192, dtype=torch.int64)),
    )

    registry = make_registry(None)
    state = object.__new__(engram_state.EngramModelState)
    if has_kv_transfer_attr:
        state.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=enable_prefix_caching),
            kv_transfer_config=kv_transfer_config,
        )
    else:
        state.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=enable_prefix_caching),
        )
    state._replay_groups = None
    state.pcp_manager = SimpleNamespace(_global_batch_slot_mappings=torch.zeros((2, 100), dtype=torch.int32))

    with registry.activate():
        assert state.register_post_kv_warmup(context) == expected_registrations

    assert state._replay_groups is None
    assert len(registry) == expected_registrations

    if expected_registrations == 0:
        # Even if _replay_groups is already populated, disabled prefix replay
        # must still skip registration.
        state._replay_groups = (4096, torch.tensor([1], dtype=torch.int32))
        with registry.activate():
            assert state.register_post_kv_warmup(context) == 0
        assert len(registry) == 0


def test_wrapper_runtime_and_warmup_bind_exact_kernel_args():
    slot_mappings = torch.zeros((2, 64), dtype=torch.int32)
    cacheable_groups = torch.tensor([0, 1], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 4, 8], dtype=torch.int32)
    positions = torch.arange(8, dtype=torch.int64)
    replay_start = torch.tensor([2, 0], dtype=torch.int32)

    mock_kernel = MagicMock()
    wrapper = _make_mock_wrapper(mock_kernel)
    wrapper(
        slot_mappings,
        cacheable_groups,
        query_start_loc,
        positions,
        replay_start,
        replay_window=4096,
        pad_slot_id=PAD_SLOT_ID,
        NUM_GROUPS=2,
        BLOCK=1024,
        num_reqs=2,
    )

    mock_kernel.__getitem__.assert_called_once_with((2,))
    _, launch_kwargs = mock_kernel.__getitem__.return_value.call_args
    expected_arg_names = set(_kernel_arg_names())
    assert set(launch_kwargs) == expected_arg_names
    assert launch_kwargs["slot_mappings_ptr"] is slot_mappings
    assert launch_kwargs["group_stride"] == 64
    assert launch_kwargs["cacheable_groups_ptr"] is cacheable_groups
    assert launch_kwargs["query_start_loc_ptr"] is query_start_loc
    assert launch_kwargs["positions_ptr"] is positions
    assert launch_kwargs["replay_start_ptr"] is replay_start
    assert launch_kwargs["replay_window"] == 4096
    assert launch_kwargs["pad_slot_id"] == PAD_SLOT_ID
    assert launch_kwargs["NUM_GROUPS"] == 2
    assert launch_kwargs["BLOCK"] == 1024

    # Verify the compile() warmup path invokes kernel.warmup(grid=(1,), **kwargs)
    # with the exact same parameter names.
    (key,) = wrapper.get_warmup_keys(
        slot_mappings_dtype=torch.int32,
        positions_dtype=torch.int64,
        num_groups=2,
    )
    warmup_kernel = MagicMock()
    warmup_wrapper = _make_mock_wrapper(warmup_kernel)
    warmup_wrapper.compile(key)
    warmup_kernel.warmup.assert_called_once()
    _, warmup_kwargs = warmup_kernel.warmup.call_args
    assert warmup_kwargs["grid"] == (1,)
    assert set(warmup_kwargs) - {"grid"} == expected_arg_names
    assert warmup_kwargs["group_stride"] == 16
    assert warmup_kwargs["replay_window"] == 16
    assert warmup_kwargs["pad_slot_id"] == PAD_SLOT_ID
    assert warmup_kwargs["NUM_GROUPS"] == 2
    assert warmup_kwargs["BLOCK"] == 1024


def test_prepare_attn_launches_wrapper_on_non_pcp_replay():
    import numpy as np
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.utils import CpuGpuBuffer

    from vllm_ascend.models.deepseek_v41.engram import model_state as engram_state
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    state = object.__new__(engram_state.EngramModelState)
    state.pcp_manager = None
    state.decoder_replay_state = None
    state._replay_groups = (4096, torch.tensor([0, 2], dtype=torch.int32))
    state._replay_start_np = np.array([0, 128, 0, 0], dtype=np.int32)
    state._replay_start = CpuGpuBuffer(4, dtype=torch.int32, device="cpu", pin_memory=False)
    state._global_replay_start = CpuGpuBuffer(4, dtype=torch.int32, device="cpu", pin_memory=False)

    slot_mappings = torch.zeros((3, 64), dtype=torch.int32)
    input_batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=2,
        is_dummy=False,
        is_prefilling_np=np.array([True, True], dtype=np.bool_),
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        positions=torch.arange(8, dtype=torch.int64),
    )

    mock_kernel = MagicMock()
    wrapper = _make_mock_wrapper(mock_kernel)
    with (
        patch.object(engram_state, "_PAD_V2_REPLAYED_SLOTS_KERNEL", wrapper),
        patch.object(AscendModelState, "prepare_attn", return_value={}),
    ):
        state.prepare_attn(input_batch, CUDAGraphMode.NONE, (), slot_mappings, [], None)

    mock_kernel.__getitem__.assert_called_once_with((2,))
    _, launch_kwargs = mock_kernel.__getitem__.return_value.call_args
    assert launch_kwargs["slot_mappings_ptr"] is slot_mappings
    assert launch_kwargs["group_stride"] == 64
    assert launch_kwargs["replay_window"] == 4096
    assert launch_kwargs["pad_slot_id"] == PAD_SLOT_ID
    assert launch_kwargs["NUM_GROUPS"] == 2
    assert launch_kwargs["BLOCK"] == 1024


@patch.object(rs, "HAS_TRITON", True)
def test_prepare_attn_pcp_launch_matches_registered_warmup_key():
    import numpy as np
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.utils import CpuGpuBuffer

    from vllm_ascend.models.deepseek_v41.engram import model_state as engram_state
    from vllm_ascend.worker.v2.model_states.default import AscendModelState, PostKVWarmupContext

    local_slot_mappings = torch.zeros((3, 64), dtype=torch.int32)
    pcp_slot_mappings = torch.zeros((3, 100), dtype=torch.int64)
    positions = torch.arange(8, dtype=torch.int64)

    global_batch = SimpleNamespace(
        num_reqs=2,
        is_prefilling_np=np.array([True, True], dtype=np.bool_),
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        positions=positions,
    )
    pcp_context = SimpleNamespace(
        global_batch=global_batch,
        global_slot_mappings=pcp_slot_mappings,
    )
    pcp_manager = SimpleNamespace(
        _global_batch_slot_mappings=pcp_slot_mappings,
        build_attention_context=MagicMock(return_value=pcp_context),
        refresh_gathered_slot_mappings=MagicMock(),
    )

    state = object.__new__(engram_state.EngramModelState)
    state.pcp_manager = pcp_manager
    state.decoder_replay_state = None
    state._replay_groups = (4096, torch.tensor([0, 2], dtype=torch.int32))
    state._replay_start_np = np.array([0, 128, 0, 0], dtype=np.int32)
    state._replay_start = CpuGpuBuffer(4, dtype=torch.int32, device="cpu", pin_memory=False)
    state._global_replay_start = CpuGpuBuffer(4, dtype=torch.int32, device="cpu", pin_memory=False)

    registry = make_registry(None)
    context = PostKVWarmupContext(
        kv_cache_config=None,
        block_tables=SimpleNamespace(slot_mappings=local_slot_mappings),
        input_buffers=SimpleNamespace(positions=positions),
    )
    with registry.activate():
        assert state.register_post_kv_warmup(context) == 2

    registered_keys = {
        key
        for args, kwargs in registry._registrations[rs._PAD_V2_REPLAYED_SLOTS_KERNEL]
        for key in rs._PAD_V2_REPLAYED_SLOTS_KERNEL.get_warmup_keys(*args, **kwargs)
    }

    input_batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=2,
        is_dummy=False,
        is_prefilling_np=np.array([True, True], dtype=np.bool_),
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        positions=positions,
    )

    mock_kernel = MagicMock()
    wrapper = _make_mock_wrapper(mock_kernel)
    with (
        patch.object(engram_state, "_PAD_V2_REPLAYED_SLOTS_KERNEL", wrapper),
        patch.object(AscendModelState, "prepare_attn", return_value={}),
    ):
        state.prepare_attn(input_batch, CUDAGraphMode.NONE, (), local_slot_mappings, [], None)

    mock_kernel.__getitem__.assert_called_once_with((2,))
    _, launch_kwargs = mock_kernel.__getitem__.return_value.call_args
    assert launch_kwargs["slot_mappings_ptr"] is pcp_slot_mappings
    assert launch_kwargs["group_stride"] == 100
    runtime_key = rs.PadV2ReplayedSlotsKernel.CompileKey(
        slot_mappings_dtype=launch_kwargs["slot_mappings_ptr"].dtype,
        positions_dtype=launch_kwargs["positions_ptr"].dtype,
        num_groups=launch_kwargs["NUM_GROUPS"],
        block=launch_kwargs["BLOCK"],
    )
    assert runtime_key in registered_keys
    pcp_manager.refresh_gathered_slot_mappings.assert_called_once_with(local_slot_mappings)
