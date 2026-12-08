# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU wrapper, cache-key and no-allocation warmup tests for recovery metadata."""

from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.tilelang.gdn_recoverssm import metadata


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("copy_accepted", [False, True])
def test_stage_compilation_key_excludes_live_batch_and_data_addresses(monkeypatch, mapped, align, copy_accepted):
    launch = Mock()
    compiler = Mock(return_value=launch)
    monkeypatch.setattr(metadata, "_compiled_stage", compiler)
    capacity, bucket, width = 8, 4, 7
    for batch in (1, 3, 4):
        # Different sizes, base addresses and storage offsets keep the same
        # strides. Only launch-time scalar arguments may track the live batch.
        accepted = torch.arange(2 * batch + 2, dtype=torch.int32)[1::2]
        indices = torch.arange(2 * batch, dtype=torch.int32)[::2]
        offsets = torch.arange(2 * (batch + 1), dtype=torch.int32)[::2]
        mapping = torch.arange(2 * batch, dtype=torch.int32)[::2] if mapped else None
        table = torch.zeros((capacity + 4, width * 2), dtype=torch.int32)[:, ::2] if align else None
        computed = torch.arange(2 * (capacity + 4), dtype=torch.int32)[::2] if align else None
        output = torch.empty(capacity, dtype=torch.int32)
        metadata.stage_commit_metadata(
            accepted,
            indices,
            offsets,
            mapping,
            table,
            computed,
            output,
            torch.empty(bucket, dtype=torch.int32),
            torch.empty(bucket + 1, dtype=torch.int32),
            torch.empty(bucket, dtype=torch.int32),
            torch.empty((capacity, width), dtype=torch.int32) if align else None,
            torch.empty(capacity, dtype=torch.int32) if align else None,
            copy_accepted=copy_accepted,
        )
        args = launch.call_args.args
        assert all(isinstance(t, torch.Tensor) for t in args[:12])
        assert args[1].data_ptr() == indices.data_ptr()
        assert args[-2:] == (batch, accepted.numel())
    assert compiler.call_count == 3
    assert all(call == compiler.call_args_list[0] for call in compiler.call_args_list)


def test_align_warmup_only_compiles_both_mapping_modes(monkeypatch):
    computed = torch.zeros(8, dtype=torch.int32)
    state = torch.zeros(8, dtype=torch.int64)
    accepted = torch.ones(8, dtype=torch.int32)
    compiler = Mock()
    monkeypatch.setattr(metadata, "_compiled_align", compiler)
    monkeypatch.setattr(torch, "empty", Mock(side_effect=AssertionError("warmup allocation")))
    metadata.warmup_align_metadata(computed, state, accepted, block_size=1024, width=7)
    assert [call.args[-1] for call in compiler.call_args_list] == [False, True]
    assert all(
        call.args[0] == ("int64", "int32", "int32", "int32", "int64", "int32") for call in compiler.call_args_list
    )
    assert compiler.return_value.call_count == 0


@pytest.mark.parametrize("mapped", [False, True])
def test_align_launch_keeps_live_count_out_of_the_cache_key(monkeypatch, mapped):
    launch = Mock()
    compiler = Mock(return_value=launch)
    monkeypatch.setattr(metadata, "_compiled_align", compiler)
    for batch in (1, 3):
        metadata.postprocess_align(
            torch.arange(batch),
            torch.ones(batch, dtype=torch.int32),
            torch.arange(batch, dtype=torch.int32) if mapped else None,
            torch.ones(batch, dtype=torch.int32),
            torch.zeros(batch, dtype=torch.int32),
            torch.ones(batch, dtype=torch.int32),
            count=batch,
            block_size=1024,
            width=7,
        )
        assert launch.call_args.args[-1] == batch
        assert all(arg is not None for arg in launch.call_args.args)
    assert compiler.call_args_list[0] == compiler.call_args_list[1]


@pytest.mark.parametrize("invalid", ["bucket", "sampler", "offsets", "mapping"])
def test_invalid_staging_shapes_fail_before_compilation(monkeypatch, invalid):
    compiler = Mock(side_effect=AssertionError("invalid launch"))
    monkeypatch.setattr(metadata, "_compiled_stage", compiler)
    accepted = torch.ones(3, dtype=torch.int32)
    indices = torch.ones(3, dtype=torch.int32)
    offsets = torch.arange(4, dtype=torch.int32)
    mapping = None
    out_offsets = torch.empty(5, dtype=torch.int32)
    if invalid == "bucket":
        indices = torch.ones(5, dtype=torch.int32)
        offsets = torch.arange(6, dtype=torch.int32)
    elif invalid == "sampler":
        accepted = torch.ones(9, dtype=torch.int32)
    elif invalid == "offsets":
        out_offsets = torch.empty(4, dtype=torch.int32)
    else:
        mapping = torch.ones(2, dtype=torch.int32)
    with pytest.raises(ValueError):
        metadata.stage_commit_metadata(
            accepted,
            indices,
            offsets,
            mapping,
            None,
            None,
            torch.empty(8, dtype=torch.int32),
            torch.empty(4, dtype=torch.int32),
            out_offsets,
            torch.empty(4, dtype=torch.int32),
            None,
            None,
        )
    compiler.assert_not_called()
