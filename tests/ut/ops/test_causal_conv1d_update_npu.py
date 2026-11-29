# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side unit tests for ``causal_conv1d_update_npu``.

The Triton kernel is replaced by a recorder, so these tests only exercise the
host path: upstream signature compatibility, state-layout resolution, input
validation and the launch parameters handed to the kernel. They run on CPU;
the kernel numerics are covered by the NPU E2E tests instead.
"""

import pytest
import torch

from vllm_ascend.ops.triton.mamba import causal_conv1d as cc1d

# Positional layout of the kernel launch in causal_conv1d_update_npu.
_X, _WEIGHT, _BIAS, _CONV_STATE, _STATE_INDICES, _ACCEPTED, _QSL, _OUT = range(8)
_ARG_BATCH, _ARG_DIM, _ARG_SEQLEN, _ARG_STATE_LEN, _ARG_NUM_CACHE_LINES = range(8, 13)
(
    _STRIDE_X_SEQ,
    _STRIDE_X_HIDDEN_DIM,
    _STRIDE_X_TOKEN,
    _STRIDE_W_HIDDEN_DIM,
    _STRIDE_W_WIDTH,
    _STRIDE_STATE_SEQ,
    _STRIDE_STATE_HIDDEN_DIM,
    _STRIDE_STATE_TOKEN,
) = range(13, 21)
_NULL_BLOCK_ID = 25

_HIDDEN_DIM = 64
_WIDTH = 4


class _RecordingKernel:
    """Records one kernel launch instead of compiling and running Triton."""

    def __init__(self):
        self.grid = None
        self.args = None
        self.kwargs = None

    def __getitem__(self, grid):
        self.grid = grid
        return self._launch

    def _launch(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


@pytest.fixture
def kernel(monkeypatch):
    recorder = _RecordingKernel()
    monkeypatch.setattr(cc1d, "_causal_conv1d_update_kernel", recorder)
    return recorder


def _dim_first_state(num_blocks: int = 4, state_len: int = _WIDTH - 1):
    return torch.zeros(num_blocks, _HIDDEN_DIM, state_len)


def _dim_last_state(num_blocks: int = 4, state_len: int = _WIDTH - 1):
    return torch.zeros(num_blocks, state_len, _HIDDEN_DIM)


def _weight(dim_first: bool = True, width: int = _WIDTH):
    if dim_first:
        return torch.randn(_HIDDEN_DIM, width)
    return torch.randn(width, _HIDDEN_DIM)


def _indices(num: int = 2):
    return torch.arange(num, dtype=torch.int32)


def test_dim_first_layout_launches_kernel(kernel):
    x = torch.randn(2, _HIDDEN_DIM)
    conv_state = _dim_first_state()
    weight = _weight()
    out = cc1d.causal_conv1d_update_npu(
        x,
        conv_state,
        weight,
        None,
        "silu",
        conv_state_indices=_indices(),
    )

    assert kernel.grid == (2, 1)
    assert kernel.args[_X].shape == (2, _HIDDEN_DIM, 1)
    assert kernel.args[_ARG_DIM] == _HIDDEN_DIM
    assert kernel.args[_ARG_SEQLEN] == 1
    assert kernel.args[_ARG_STATE_LEN] == _WIDTH - 1
    assert kernel.args[_STRIDE_STATE_HIDDEN_DIM] == conv_state.stride(1)
    assert kernel.args[_STRIDE_STATE_TOKEN] == conv_state.stride(2)
    assert kernel.args[_STRIDE_W_HIDDEN_DIM] == weight.stride(0)
    assert kernel.args[_STRIDE_W_WIDTH] == weight.stride(1)
    assert kernel.kwargs["KERNEL_WIDTH"] == _WIDTH
    assert kernel.kwargs["SILU_ACTIVATION"] is True
    assert kernel.kwargs["IS_VARLEN"] is False
    assert kernel.kwargs["IS_SPEC_DECODING"] is False
    assert kernel.kwargs["HAS_NULL_BLOCK"] is True
    assert kernel.kwargs["launch_pdl"] is False
    assert out.shape == x.shape
    assert out.dtype == x.dtype


def test_transposed_cache_view_launches_kernel(kernel):
    """The dim-first view that vLLM callers hand over after transpose(-1, -2)."""
    raw_cache = torch.zeros(4, _WIDTH - 1, _HIDDEN_DIM)  # (blocks, state_len, dim)
    conv_state = raw_cache.transpose(-1, -2)  # (blocks, dim, state_len)

    cc1d.causal_conv1d_update_npu(
        torch.randn(2, _HIDDEN_DIM),
        conv_state,
        _weight(),
        conv_state_indices=_indices(),
        validate_data=True,
    )

    assert kernel.args[_ARG_DIM] == _HIDDEN_DIM
    assert kernel.args[_STRIDE_STATE_SEQ] == (_WIDTH - 1) * _HIDDEN_DIM
    assert kernel.args[_STRIDE_STATE_HIDDEN_DIM] == 1
    assert kernel.args[_STRIDE_STATE_TOKEN] == _HIDDEN_DIM
    assert kernel.kwargs["KERNEL_WIDTH"] == _WIDTH


def test_dim_last_layout_launches_kernel(kernel):
    x = torch.randn(2, _HIDDEN_DIM)
    conv_state = _dim_last_state()
    weight = _weight(dim_first=False)

    cc1d.causal_conv1d_update_npu(x, conv_state, weight, conv_state_indices=_indices())

    assert kernel.args[_ARG_DIM] == _HIDDEN_DIM
    assert kernel.args[_ARG_STATE_LEN] == _WIDTH - 1
    assert kernel.args[_STRIDE_STATE_HIDDEN_DIM] == 1
    assert kernel.args[_STRIDE_STATE_TOKEN] == _HIDDEN_DIM
    assert kernel.args[_STRIDE_W_HIDDEN_DIM] == weight.stride(1)
    assert kernel.args[_STRIDE_W_WIDTH] == weight.stride(0)
    assert kernel.kwargs["KERNEL_WIDTH"] == _WIDTH


def test_state_len_equal_to_width_prefers_hidden_dim(kernel):
    """A dim-first state whose history length equals `width` is not dim-last."""
    conv_state = _dim_first_state(state_len=_WIDTH)
    weight = _weight()

    cc1d.causal_conv1d_update_npu(torch.randn(2, _HIDDEN_DIM), conv_state, weight, conv_state_indices=_indices())

    assert kernel.kwargs["KERNEL_WIDTH"] == _WIDTH
    assert kernel.args[_ARG_DIM] == _HIDDEN_DIM
    assert kernel.args[_STRIDE_STATE_HIDDEN_DIM] == conv_state.stride(1)


def test_dim_last_state_len_equal_to_width_prefers_hidden_dim(kernel):
    conv_state = _dim_last_state(state_len=_WIDTH)
    weight = _weight(dim_first=False)

    cc1d.causal_conv1d_update_npu(torch.randn(2, _HIDDEN_DIM), conv_state, weight, conv_state_indices=_indices())

    assert kernel.kwargs["KERNEL_WIDTH"] == _WIDTH
    assert kernel.args[_ARG_DIM] == _HIDDEN_DIM
    assert kernel.args[_STRIDE_STATE_HIDDEN_DIM] == 1
    assert kernel.args[_STRIDE_W_WIDTH] == _HIDDEN_DIM


def test_ambiguous_layout_raises(kernel):
    conv_state = torch.zeros(2, _WIDTH, _WIDTH)
    weight = torch.randn(_WIDTH, _WIDTH)

    with pytest.raises(ValueError, match="ambiguous"):
        cc1d.causal_conv1d_update_npu(torch.randn(2, _WIDTH), conv_state, weight, conv_state_indices=_indices())


def test_unrecognized_layout_raises(kernel):
    conv_state = torch.zeros(2, 8, _WIDTH)
    weight = _weight()

    with pytest.raises(ValueError, match="unrecognized"):
        cc1d.causal_conv1d_update_npu(torch.randn(2, _HIDDEN_DIM), conv_state, weight, conv_state_indices=_indices())


def test_width_out_of_range_raises(kernel):
    conv_state = torch.zeros(2, _HIDDEN_DIM, 7)

    with pytest.raises(ValueError, match="widths 2 to 7"):
        cc1d.causal_conv1d_update_npu(
            torch.randn(2, _HIDDEN_DIM),
            conv_state,
            _weight(width=8),
            conv_state_indices=_indices(),
        )


def test_short_history_raises(kernel):
    conv_state = _dim_first_state(state_len=2)

    with pytest.raises(ValueError, match="shorter than width - 1"):
        cc1d.causal_conv1d_update_npu(
            torch.randn(2, _HIDDEN_DIM),
            conv_state,
            _weight(),
            conv_state_indices=_indices(),
        )


def test_out_shape_mismatch_raises(kernel):
    x = torch.randn(2, _HIDDEN_DIM)
    out = torch.empty(2, _HIDDEN_DIM + 1)

    with pytest.raises(ValueError, match="must match"):
        cc1d.causal_conv1d_update_npu(
            x,
            _dim_first_state(),
            _weight(),
            conv_state_indices=_indices(),
            out=out,
        )


def test_out_dtype_mismatch_raises(kernel):
    x = torch.randn(2, _HIDDEN_DIM, dtype=torch.float32)
    out = torch.empty_like(x, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="same dtype and device"):
        cc1d.causal_conv1d_update_npu(
            x,
            _dim_first_state(),
            _weight(),
            conv_state_indices=_indices(),
            out=out,
        )


@pytest.mark.parametrize("validate_data", [True, False])
def test_validate_data_keyword_accepted(kernel, validate_data):
    """patch_triton binds this function for callers passing `validate_data`."""
    cc1d.causal_conv1d_update_npu(
        torch.randn(2, _HIDDEN_DIM),
        _dim_first_state(),
        _weight(),
        conv_state_indices=_indices(),
        validate_data=validate_data,
    )

    assert kernel.kwargs["KERNEL_WIDTH"] == _WIDTH


def test_positional_validate_data_keeps_out_binding(kernel):
    """The 11th positional argument must bind to `validate_data`, not `out`."""
    x = torch.randn(2, _HIDDEN_DIM)
    out = torch.empty_like(x)

    returned = cc1d.causal_conv1d_update_npu(
        x,
        _dim_first_state(),
        _weight(),
        None,  # bias
        None,  # activation
        _indices(),
        None,  # num_accepted_tokens
        None,  # query_start_loc
        -1,  # max_query_len
        0,  # null_block_id
        True,  # validate_data
        out,
    )

    assert kernel.args[_OUT].data_ptr() == out.data_ptr()
    assert returned.dtype == x.dtype


def test_validate_data_rejects_null_block_id_none(kernel):
    with pytest.raises(AssertionError):
        cc1d.causal_conv1d_update_npu(
            torch.randn(2, _HIDDEN_DIM),
            _dim_first_state(),
            _weight(),
            conv_state_indices=_indices(),
            null_block_id=None,
            validate_data=True,
        )


def test_null_block_id_none_disables_null_block(kernel):
    cc1d.causal_conv1d_update_npu(
        torch.randn(2, _HIDDEN_DIM),
        _dim_first_state(),
        _weight(),
        conv_state_indices=_indices(),
        null_block_id=None,
    )

    assert kernel.kwargs["HAS_NULL_BLOCK"] is False


def test_validate_data_checks_batch_against_cache_lines(kernel):
    with pytest.raises(AssertionError):
        cc1d.causal_conv1d_update_npu(
            torch.randn(2, _HIDDEN_DIM),
            _dim_first_state(num_blocks=2),
            _weight(),
            conv_state_indices=_indices(num=4),
            validate_data=True,
        )


def test_input_dtype_is_restored(kernel):
    x = torch.randn(2, _HIDDEN_DIM, dtype=torch.bfloat16)
    conv_state = _dim_first_state()

    out = cc1d.causal_conv1d_update_npu(x, conv_state, _weight().to(conv_state.dtype), conv_state_indices=_indices())

    assert kernel.args[_OUT].dtype == conv_state.dtype
    assert out.dtype == torch.bfloat16


def test_spec_decoding_state_len(kernel):
    seqlen = 3
    x = torch.randn(2, _HIDDEN_DIM, seqlen)
    conv_state = _dim_first_state(state_len=_WIDTH - 1 + seqlen - 1)
    num_accepted_tokens = torch.ones(2, dtype=torch.int32)

    cc1d.causal_conv1d_update_npu(
        x,
        conv_state,
        _weight(),
        conv_state_indices=_indices(),
        num_accepted_tokens=num_accepted_tokens,
    )

    assert kernel.kwargs["IS_SPEC_DECODING"] is True
    assert kernel.args[_ARG_SEQLEN] == seqlen
    assert kernel.args[_ARG_STATE_LEN] == _WIDTH - 1 + seqlen - 1
    assert kernel.kwargs["NP2_STATELEN"] == 8


def test_varlen_layout_launches_kernel(kernel):
    num_tokens, num_requests = 4, 2
    x = torch.randn(num_tokens, _HIDDEN_DIM)
    conv_state = _dim_first_state()
    query_start_loc = torch.tensor([0, 2, 4], dtype=torch.int32)

    cc1d.causal_conv1d_update_npu(
        x,
        conv_state,
        _weight(),
        conv_state_indices=_indices(num=num_requests),
        num_accepted_tokens=torch.ones(num_requests, dtype=torch.int32),
        query_start_loc=query_start_loc,
        max_query_len=1,
    )

    assert kernel.kwargs["IS_VARLEN"] is True
    assert kernel.args[_ARG_SEQLEN] == 1
    assert kernel.args[_STRIDE_X_SEQ] == 0
    assert kernel.args[_STRIDE_X_TOKEN] == x.stride(0)


def test_varlen_requires_state_indices(kernel):
    with pytest.raises(ValueError, match="requires conv_state_indices"):
        cc1d.causal_conv1d_update_npu(
            torch.randn(4, _HIDDEN_DIM),
            _dim_first_state(),
            _weight(),
            query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
            max_query_len=1,
        )


def test_varlen_requires_positive_max_query_len(kernel):
    with pytest.raises(ValueError, match="max_query_len"):
        cc1d.causal_conv1d_update_npu(
            torch.randn(4, _HIDDEN_DIM),
            _dim_first_state(),
            _weight(),
            conv_state_indices=_indices(),
            query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        )
