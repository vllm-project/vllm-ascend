# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionMetadata,
    PleShortConvAttentionMetadataBuilder,
)

import vllm_ascend.envs as envs
from vllm_ascend.models.qwen4_exp import ple
from vllm_ascend.ops.triton.qwen4_exp import ple_metadata

_MISSING = object()


class _RecordingKernel:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], tuple[object, ...], dict[str, object]]] = []

    def __getitem__(self, grid: tuple[int, ...]):
        def run(*args: object, **kwargs: object) -> None:
            self.calls.append((grid, args, kwargs))

        return run


def _valid_prepare_args(num_reqs: int = 2) -> tuple:
    block_table = torch.arange(num_reqs * 4, dtype=torch.int32).reshape(num_reqs, 4)
    seq_lens = torch.ones(num_reqs, dtype=torch.int32)
    accepted_tokens = torch.ones(num_reqs, dtype=torch.int32)
    state_indices_out = torch.zeros(num_reqs, dtype=torch.int32)
    accepted_out = torch.zeros(num_reqs, dtype=torch.int32)
    masks_out = torch.zeros(num_reqs, dtype=torch.bool)
    return block_table, seq_lens, accepted_tokens, state_indices_out, accepted_out, masks_out, num_reqs, 64


def _make_fast_case() -> tuple[SimpleNamespace, SimpleNamespace, torch.Tensor, torch.Tensor]:
    batch_size = 2
    spec_len = 3
    builder = SimpleNamespace(
        use_full_cuda_graph=True,
        use_spec_decode=True,
        num_spec=spec_len - 1,
        decode_cudagraph_max_bs=4,
        decode_cudagraph_max_tokens=12,
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=True)),
        kv_cache_spec=SimpleNamespace(block_size=64),
        spec_state_indices_tensor=torch.zeros(4, dtype=torch.int32),
        spec_sequence_masks=torch.zeros(4, dtype=torch.bool),
        spec_query_start_loc=torch.zeros(5, dtype=torch.int32),
        num_accepted_tokens=torch.zeros(4, dtype=torch.int32),
    )
    query_start_loc = torch.arange(0, (batch_size + 1) * spec_len, spec_len, dtype=torch.int32)
    common = SimpleNamespace(
        num_reqs=batch_size,
        num_actual_tokens=batch_size * spec_len,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.clone(),
        block_table_tensor=torch.arange(batch_size * 4, dtype=torch.int32).reshape(batch_size, 4),
        seq_lens=torch.tensor([64, 65], dtype=torch.int32),
    )
    accepted = torch.tensor([3, 2], dtype=torch.int32)
    drafts = torch.tensor([2, 2], dtype=torch.int32)
    return builder, common, accepted, drafts


@pytest.fixture
def fast_prepare(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    calls: list[tuple] = []

    def prepare(*args: object) -> bool:
        calls.append(args)
        return True

    monkeypatch.setattr(ple, "_is_npu_tensor", lambda tensor: isinstance(tensor, torch.Tensor))
    monkeypatch.setattr(ple, "prepare_ple_spec_decode_metadata_npu", prepare)
    return calls


@pytest.fixture
def installed_build(monkeypatch: pytest.MonkeyPatch):
    builder_cls = PleShortConvAttentionMetadataBuilder
    saved_build = builder_cls.build
    saved_marker = builder_cls.__dict__.get("_ascend_spec_fast_path_installed", _MISSING)
    calls: list[tuple] = []

    def original_build(
        self: object,
        common_prefix_len: int,
        common_attn_metadata: object,
        fast_build: bool = False,
        *,
        num_accepted_tokens: object = None,
        num_decode_draft_tokens_cpu: object = None,
        **kwargs: object,
    ) -> str:
        calls.append(
            (
                self,
                common_prefix_len,
                common_attn_metadata,
                fast_build,
                num_accepted_tokens,
                num_decode_draft_tokens_cpu,
                kwargs,
            )
        )
        return "fallback"

    builder_cls.build = original_build
    if hasattr(builder_cls, "_ascend_spec_fast_path_installed"):
        delattr(builder_cls, "_ascend_spec_fast_path_installed")
    try:
        ple._patch_ple_spec_metadata_fast_path()
        yield builder_cls, original_build, calls
    finally:
        builder_cls.build = saved_build
        if saved_marker is _MISSING:
            if hasattr(builder_cls, "_ascend_spec_fast_path_installed"):
                delattr(builder_cls, "_ascend_spec_fast_path_installed")
        else:
            builder_cls._ascend_spec_fast_path_installed = saved_marker


def _make_builder_instance(builder_cls: type, attrs: SimpleNamespace) -> Any:
    builder: Any = object.__new__(builder_cls)
    builder.__dict__.update(attrs.__dict__)
    return builder


def test_prepare_metadata_launches_kernel_with_strides(monkeypatch: pytest.MonkeyPatch) -> None:
    kernel = _RecordingKernel()
    monkeypatch.setattr(ple_metadata, "_is_npu_tensor", lambda tensor: isinstance(tensor, torch.Tensor))
    monkeypatch.setattr(ple_metadata, "HAS_TRITON", True)
    monkeypatch.setattr(ple_metadata, "_prepare_ple_spec_decode_kernel", kernel)
    # Transposed block table: shape (2, 4), stride (1, 2).
    block_table = torch.arange(8, dtype=torch.int32).reshape(4, 2).t()
    seq_lens = torch.ones(2, dtype=torch.int32)
    accepted_tokens = torch.tensor([2, 3], dtype=torch.int32)
    state_indices_out = torch.zeros(2, dtype=torch.int32)
    accepted_out = torch.zeros(2, dtype=torch.int32)
    masks_out = torch.zeros(2, dtype=torch.bool)
    inputs = (block_table, seq_lens, accepted_tokens, state_indices_out, accepted_out, masks_out)

    assert ple_metadata.prepare_ple_spec_decode_metadata_npu(
        block_table,
        seq_lens,
        accepted_tokens,
        state_indices_out,
        accepted_out,
        masks_out,
        2,
        64,
    )

    assert len(kernel.calls) == 1
    grid, args, kwargs = kernel.calls[0]
    assert grid == (1,)
    assert all(args[index] is inputs[index] for index in range(6))
    assert args[6:] == (2, 1, 2, 1, 1)
    assert kwargs == {"BLOCK_SIZE": 64, "BLOCK": 64, "num_warps": 1}


def test_prepare_metadata_grid_covers_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    kernel = _RecordingKernel()
    monkeypatch.setattr(ple_metadata, "_is_npu_tensor", lambda tensor: isinstance(tensor, torch.Tensor))
    monkeypatch.setattr(ple_metadata, "HAS_TRITON", True)
    monkeypatch.setattr(ple_metadata, "_prepare_ple_spec_decode_kernel", kernel)

    assert ple_metadata.prepare_ple_spec_decode_metadata_npu(*_valid_prepare_args(num_reqs=65))
    assert kernel.calls[0][0] == (2,)


def test_prepare_metadata_rejects_cpu_and_missing_triton(monkeypatch: pytest.MonkeyPatch) -> None:
    kernel = _RecordingKernel()
    monkeypatch.setattr(ple_metadata, "HAS_TRITON", True)
    monkeypatch.setattr(ple_metadata, "_prepare_ple_spec_decode_kernel", kernel)
    args = _valid_prepare_args()

    assert not ple_metadata.prepare_ple_spec_decode_metadata_npu(*args)
    assert kernel.calls == []

    monkeypatch.setattr(ple_metadata, "_is_npu_tensor", lambda tensor: isinstance(tensor, torch.Tensor))
    monkeypatch.setattr(ple_metadata, "HAS_TRITON", False)
    assert not ple_metadata.prepare_ple_spec_decode_metadata_npu(*args)
    assert kernel.calls == []


@pytest.mark.parametrize(
    "case",
    [
        "num_reqs_zero",
        "num_reqs_negative",
        "num_reqs_bool",
        "num_reqs_float",
        "block_size_zero",
        "block_size_negative",
        "block_size_bool",
        "block_size_float",
        "block_table_rank",
        "seq_lens_rank",
        "accepted_rank",
        "state_out_rank",
        "accepted_out_rank",
        "masks_out_rank",
        "block_table_rows",
        "block_table_width",
        "seq_lens_len",
        "accepted_len",
        "state_out_len",
        "accepted_out_len",
        "masks_out_len",
        "block_table_row_stride",
        "state_out_stride",
        "accepted_out_stride",
        "masks_out_stride",
        "state_out_dtype",
        "accepted_out_dtype",
        "masks_out_dtype",
    ],
)
def test_prepare_metadata_contract_guards(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    kernel = _RecordingKernel()
    monkeypatch.setattr(ple_metadata, "_is_npu_tensor", lambda tensor: isinstance(tensor, torch.Tensor))
    monkeypatch.setattr(ple_metadata, "HAS_TRITON", True)
    monkeypatch.setattr(ple_metadata, "_prepare_ple_spec_decode_kernel", kernel)
    block_table, seq_lens, accepted, state_out, accepted_out, masks_out, num_reqs, block_size = _valid_prepare_args()
    if case == "num_reqs_zero":
        num_reqs = 0
    elif case == "num_reqs_negative":
        num_reqs = -1
    elif case == "num_reqs_bool":
        num_reqs = True  # type: ignore[assignment]
    elif case == "num_reqs_float":
        num_reqs = 2.0  # type: ignore[assignment]
    elif case == "block_size_zero":
        block_size = 0
    elif case == "block_size_negative":
        block_size = -64
    elif case == "block_size_bool":
        block_size = True  # type: ignore[assignment]
    elif case == "block_size_float":
        block_size = 64.0  # type: ignore[assignment]
    elif case == "block_table_rank":
        block_table = block_table[0]
    elif case == "seq_lens_rank":
        seq_lens = seq_lens.unsqueeze(1)
    elif case == "accepted_rank":
        accepted = accepted.unsqueeze(1)
    elif case == "state_out_rank":
        state_out = state_out.unsqueeze(1)
    elif case == "accepted_out_rank":
        accepted_out = accepted_out.unsqueeze(1)
    elif case == "masks_out_rank":
        masks_out = masks_out.unsqueeze(1)
    elif case == "block_table_rows":
        block_table = block_table[:1]
    elif case == "block_table_width":
        block_table = torch.empty((2, 0), dtype=torch.int32)
    elif case == "seq_lens_len":
        seq_lens = seq_lens[:1]
    elif case == "accepted_len":
        accepted = accepted[:1]
    elif case == "state_out_len":
        state_out = state_out[:1]
    elif case == "accepted_out_len":
        accepted_out = accepted_out[:1]
    elif case == "masks_out_len":
        masks_out = masks_out[:1]
    elif case == "block_table_row_stride":
        block_table = torch.zeros((1, 4), dtype=torch.int32).expand(2, 4)
    elif case == "state_out_stride":
        state_out = torch.zeros(4, dtype=torch.int32)[::2]
    elif case == "accepted_out_stride":
        accepted_out = torch.zeros(4, dtype=torch.int32)[::2]
    elif case == "masks_out_stride":
        masks_out = torch.zeros(4, dtype=torch.bool)[::2]
    elif case == "state_out_dtype":
        state_out = state_out.to(torch.int64)
    elif case == "accepted_out_dtype":
        accepted_out = accepted_out.to(torch.int64)
    else:
        assert case == "masks_out_dtype"
        masks_out = masks_out.to(torch.int8)

    assert not ple_metadata.prepare_ple_spec_decode_metadata_npu(
        block_table,
        seq_lens,
        accepted,
        state_out,
        accepted_out,
        masks_out,
        num_reqs,
        block_size,
    )
    assert kernel.calls == []


def test_try_fast_builds_pure_spec_metadata(fast_prepare: list[tuple]) -> None:
    builder, common, accepted, drafts = _make_fast_case()

    metadata = ple._try_ple_spec_metadata_fast(builder, common, accepted, drafts)

    assert isinstance(metadata, PleShortConvAttentionMetadata)
    assert metadata.num_prefills == 0
    assert metadata.num_prefill_tokens == 0
    assert metadata.num_decodes == 0
    assert metadata.num_decode_tokens == 0
    assert metadata.num_reqs == 2
    assert metadata.num_spec_decodes == 2
    assert metadata.num_spec_decode_tokens == 6
    assert metadata.num_actual_tokens == 6
    assert metadata.spec_query_len == 3
    assert metadata.max_prefill_query_len == 0
    assert metadata.query_start_loc is common.query_start_loc
    assert metadata.seq_lens is common.seq_lens
    assert metadata.num_decode_draft_tokens_cpu is drafts
    assert metadata.state_indices_tensor.numel() == 0
    assert metadata.state_indices_tensor.dtype == torch.int32
    assert metadata.state_indices_tensor is builder._ascend_ple_fast_state["empty_state"]
    assert metadata.spec_query_start_loc.tolist() == [0, 3, 6]
    assert metadata.spec_query_start_loc.data_ptr() == builder.spec_query_start_loc.data_ptr()
    assert metadata.spec_state_indices_tensor.shape == (2,)
    assert metadata.spec_state_indices_tensor.data_ptr() == builder.spec_state_indices_tensor.data_ptr()
    assert metadata.spec_sequence_masks.shape == (2,)
    assert metadata.spec_sequence_masks.data_ptr() == builder.spec_sequence_masks.data_ptr()
    assert metadata.num_accepted_tokens.shape == (2,)
    assert metadata.num_accepted_tokens.data_ptr() == builder.num_accepted_tokens.data_ptr()
    assert metadata.checkpoint is None
    assert metadata.has_initial_states_p is None
    assert metadata.has_initial_states_d is None
    assert metadata.query_start_loc_p is None
    assert metadata.query_start_loc_d is None
    assert metadata.state_indices_tensor_p is None
    assert metadata.state_indices_tensor_d is None
    assert metadata.non_spec_query_start_loc is None
    assert metadata.spec_token_indx is None
    assert metadata.non_spec_token_indx is None
    assert builder.spec_query_start_loc.tolist() == [0, 3, 6, 9, 12]
    assert builder._ascend_ple_fast_state["empty_state"].numel() == 0

    assert len(fast_prepare) == 1
    call = fast_prepare[0]
    assert call[0] is common.block_table_tensor
    assert call[1] is common.seq_lens
    assert call[2] is accepted
    assert call[3] is builder.spec_state_indices_tensor
    assert call[4] is builder.num_accepted_tokens
    assert call[5] is builder.spec_sequence_masks
    assert call[6:] == (2, 64)


def test_try_fast_returns_none_when_kernel_rejects(monkeypatch: pytest.MonkeyPatch) -> None:
    builder, common, accepted, drafts = _make_fast_case()
    monkeypatch.setattr(ple, "_is_npu_tensor", lambda tensor: isinstance(tensor, torch.Tensor))
    monkeypatch.setattr(ple, "prepare_ple_spec_decode_metadata_npu", lambda *args: False)

    assert ple._try_ple_spec_metadata_fast(builder, common, accepted, drafts) is None
    assert builder.spec_query_start_loc.tolist() == [0, 0, 0, 0, 0]
    assert "_ascend_ple_fast_state" not in builder.__dict__


@pytest.mark.parametrize(
    "case",
    [
        "env_disabled",
        "no_full_graph",
        "no_spec_decode",
        "accepted_none",
        "drafts_none",
        "pcp_context",
        "pcp_builder",
        "prefix_cache_off",
        "accepted_not_npu",
        "block_table_not_npu",
        "seq_lens_not_npu",
        "drafts_not_cpu",
        "drafts_2d",
        "batch_zero",
        "batch_too_large",
        "tokens_too_large",
        "drafts_short",
        "mixed_drafts",
        "qsl_cpu_none",
        "qsl_cpu_short",
        "qsl_nonzero_start",
        "qsl_total_mismatch",
        "qsl_nonuniform",
        "state_buf_short",
        "masks_buf_short",
        "accepted_buf_short",
        "qsl_buf_short",
        "state_buf_none",
        "state_buf_2d",
        "block_size_zero",
        "block_size_none",
    ],
)
def test_try_fast_rejects_ineligible_layout(
    monkeypatch: pytest.MonkeyPatch, fast_prepare: list[tuple], case: str
) -> None:
    builder, common, accepted, drafts = _make_fast_case()
    if case == "env_disabled":
        monkeypatch.setenv("VLLM_ASCEND_DISABLE_PLE_SPEC_METADATA_FAST", "1")
    elif case == "no_full_graph":
        builder.use_full_cuda_graph = False
    elif case == "no_spec_decode":
        builder.use_spec_decode = False
    elif case == "accepted_none":
        accepted = None
    elif case == "drafts_none":
        drafts = None
    elif case == "pcp_context":
        common.pcp_context = object()
    elif case == "pcp_builder":
        builder.pcp_size = 2
    elif case == "prefix_cache_off":
        builder.vllm_config.cache_config.enable_prefix_caching = False
    elif case == "accepted_not_npu":
        monkeypatch.setattr(
            ple, "_is_npu_tensor", lambda tensor: isinstance(tensor, torch.Tensor) and tensor is not accepted
        )
    elif case == "block_table_not_npu":
        monkeypatch.setattr(
            ple,
            "_is_npu_tensor",
            lambda tensor: isinstance(tensor, torch.Tensor) and tensor is not common.block_table_tensor,
        )
    elif case == "seq_lens_not_npu":
        monkeypatch.setattr(
            ple,
            "_is_npu_tensor",
            lambda tensor: isinstance(tensor, torch.Tensor) and tensor is not common.seq_lens,
        )
    elif case == "drafts_not_cpu":
        drafts = torch.zeros(2, dtype=torch.int32, device="meta")
    elif case == "drafts_2d":
        drafts = torch.zeros((2, 1), dtype=torch.int32)
    elif case == "batch_zero":
        common.num_reqs = 0
    elif case == "batch_too_large":
        common.num_reqs = 5
    elif case == "tokens_too_large":
        builder.decode_cudagraph_max_tokens = 5
    elif case == "drafts_short":
        drafts = torch.tensor([2], dtype=torch.int32)
    elif case == "mixed_drafts":
        drafts = torch.tensor([2, -1], dtype=torch.int32)
    elif case == "qsl_cpu_none":
        common.query_start_loc_cpu = None
    elif case == "qsl_cpu_short":
        common.query_start_loc_cpu = torch.tensor([0, 3], dtype=torch.int32)
    elif case == "qsl_nonzero_start":
        common.query_start_loc_cpu = torch.tensor([1, 4, 7], dtype=torch.int32)
        common.num_actual_tokens = 7
    elif case == "qsl_total_mismatch":
        common.num_actual_tokens = 5
    elif case == "qsl_nonuniform":
        common.query_start_loc_cpu = torch.tensor([0, 3, 5], dtype=torch.int32)
        common.num_actual_tokens = 5
    elif case == "state_buf_short":
        builder.spec_state_indices_tensor = torch.zeros(1, dtype=torch.int32)
    elif case == "masks_buf_short":
        builder.spec_sequence_masks = torch.zeros(1, dtype=torch.bool)
    elif case == "accepted_buf_short":
        builder.num_accepted_tokens = torch.zeros(1, dtype=torch.int32)
    elif case == "qsl_buf_short":
        builder.spec_query_start_loc = torch.zeros(2, dtype=torch.int32)
    elif case == "state_buf_none":
        builder.spec_state_indices_tensor = None
    elif case == "state_buf_2d":
        builder.spec_state_indices_tensor = torch.zeros((4, 1), dtype=torch.int32)
    elif case == "block_size_zero":
        builder.kv_cache_spec.block_size = 0
    else:
        assert case == "block_size_none"
        builder.kv_cache_spec.block_size = None

    assert ple._try_ple_spec_metadata_fast(builder, common, accepted, drafts) is None
    assert fast_prepare == []


def test_patch_installs_once_and_wraps_original(installed_build: tuple) -> None:
    builder_cls, original_build, _ = installed_build
    installed = builder_cls.build
    assert builder_cls._ascend_spec_fast_path_installed is True
    assert installed.__wrapped__ is original_build

    ple._patch_ple_spec_metadata_fast_path()

    assert builder_cls.build is installed


def test_patched_build_uses_fast_path(fast_prepare: list[tuple], installed_build: tuple) -> None:
    builder_cls, _, calls = installed_build
    builder_spec, common, accepted, drafts = _make_fast_case()
    builder = _make_builder_instance(builder_cls, builder_spec)

    metadata = builder.build(
        0,
        common,
        num_accepted_tokens=accepted,
        num_decode_draft_tokens_cpu=drafts,
    )

    assert isinstance(metadata, PleShortConvAttentionMetadata)
    assert calls == []
    assert len(fast_prepare) == 1


def test_patched_build_falls_back_for_ineligible_layout(fast_prepare: list[tuple], installed_build: tuple) -> None:
    builder_cls, _, calls = installed_build
    builder_spec, common, accepted, drafts = _make_fast_case()
    builder_spec.use_full_cuda_graph = False
    builder = _make_builder_instance(builder_cls, builder_spec)

    result = builder.build(
        3,
        common,
        fast_build=True,
        num_accepted_tokens=accepted,
        num_decode_draft_tokens_cpu=drafts,
        extra="forwarded",
    )

    assert result == "fallback"
    assert fast_prepare == []
    assert len(calls) == 1
    (
        self_arg,
        common_prefix_len,
        common_arg,
        fast_build,
        accepted_arg,
        drafts_arg,
        kwargs,
    ) = calls[0]
    assert self_arg is builder
    assert common_prefix_len == 3
    assert common_arg is common
    assert fast_build is True
    assert accepted_arg is accepted
    assert drafts_arg is drafts
    assert kwargs == {"extra": "forwarded"}


def test_patched_build_env_disable_falls_back(
    monkeypatch: pytest.MonkeyPatch, fast_prepare: list[tuple], installed_build: tuple
) -> None:
    builder_cls, _, calls = installed_build
    monkeypatch.setenv("VLLM_ASCEND_DISABLE_PLE_SPEC_METADATA_FAST", "1")
    builder_spec, common, accepted, drafts = _make_fast_case()
    builder = _make_builder_instance(builder_cls, builder_spec)

    result = builder.build(0, common, num_accepted_tokens=accepted, num_decode_draft_tokens_cpu=drafts)

    assert result == "fallback"
    assert fast_prepare == []
    assert len(calls) == 1


def test_patched_build_fallback_clears_fast_state(fast_prepare: list[tuple], installed_build: tuple) -> None:
    builder_cls, _, _ = installed_build
    builder_spec, common, accepted, drafts = _make_fast_case()
    builder = _make_builder_instance(builder_cls, builder_spec)

    metadata = builder.build(0, common, num_accepted_tokens=accepted, num_decode_draft_tokens_cpu=drafts)
    assert isinstance(metadata, PleShortConvAttentionMetadata)
    assert "_ascend_ple_fast_state" in builder.__dict__

    mixed_drafts = torch.tensor([2, -1], dtype=torch.int32)
    result = builder.build(0, common, num_accepted_tokens=accepted, num_decode_draft_tokens_cpu=mixed_drafts)

    assert result == "fallback"
    assert "_ascend_ple_fast_state" not in builder.__dict__


@pytest.mark.parametrize("builder_name", ["AscendPLEMetadataBuilder", "AscendPCPPLEMetadataBuilder"])
def test_patched_build_subclasses_bypass_fast_path(
    fast_prepare: list[tuple], installed_build: tuple, builder_name: str
) -> None:
    _, _, calls = installed_build
    builder_type = getattr(ple, builder_name)
    builder_spec, common, accepted, drafts = _make_fast_case()
    builder = _make_builder_instance(builder_type, builder_spec)

    result = builder.build(0, common, num_accepted_tokens=accepted, num_decode_draft_tokens_cpu=drafts)

    assert result == "fallback"
    assert fast_prepare == []
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1", True),
        (" 1 ", True),
        ("0", False),
        ("", False),
    ],
)
def test_disable_env_flag_parsing(monkeypatch: pytest.MonkeyPatch, value: str, expected: bool) -> None:
    monkeypatch.setenv("VLLM_ASCEND_DISABLE_PLE_SPEC_METADATA_FAST", value)
    assert envs.VLLM_ASCEND_DISABLE_PLE_SPEC_METADATA_FAST is expected


def test_disable_env_flag_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_ASCEND_DISABLE_PLE_SPEC_METADATA_FAST", raising=False)
    assert envs.VLLM_ASCEND_DISABLE_PLE_SPEC_METADATA_FAST is False


@pytest.mark.parametrize("value", ["true", "yes", "2"])
def test_disable_env_flag_rejects_invalid(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("VLLM_ASCEND_DISABLE_PLE_SPEC_METADATA_FAST", value)
    with pytest.raises(ValueError, match="VLLM_ASCEND_DISABLE_PLE_SPEC_METADATA_FAST"):
        _ = envs.VLLM_ASCEND_DISABLE_PLE_SPEC_METADATA_FAST
