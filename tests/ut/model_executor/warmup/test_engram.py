# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from inspect import signature
from unittest.mock import patch

import torch

from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry
from vllm_ascend.models.deepseek_v41.engram import hash_state


def test_engram_warmup_matches_slotless_forward():
    state = hash_state.AscendNgramHashState.__new__(hash_state.AscendNgramHashState)
    torch.nn.Module.__init__(state)
    state.swa_cache_module = torch.nn.Identity()
    state.swa_cache_module.block_size = 128
    state.lookback_depth = 3
    state.pad_id = 0
    state.token_map = torch.empty(16, dtype=torch.int32)
    state.multipliers = torch.empty((2, 4), dtype=torch.int64)
    state.primes = torch.empty((2, 3, 8), dtype=torch.int64)
    state.offsets = torch.empty_like(state.primes)
    registry = make_registry(make_mock_vllm_config())
    token_ids = torch.empty(32, dtype=torch.int32)
    positions = torch.empty(32, dtype=torch.int64)
    query = torch.tensor([0, 32], dtype=torch.int32)
    lookback = torch.empty((1, 3), dtype=torch.int32)
    valid_count = torch.tensor([32], dtype=torch.int32)
    mask = torch.empty(32, dtype=torch.bool)

    with registry.activate():
        state.register_hash_warmup(image_token_id=42, image_pad_token_id=43, row_sharded=True, layer_first=True)

    # Compare the actual forward launch against the registry's compile-only
    # arguments. Token and request counts are dynamic; both signatures must
    # still carry the same static values and optional pointer types.
    class RecordingKernel:
        def __init__(self, definition):
            self.arg_names = tuple(signature(getattr(definition, "fn", definition)).parameters)
            self.compiled = []
            self.runtime = None

        def warmup(self, grid, **kwargs):
            self.compiled.append(kwargs)

        def __getitem__(self, grid):
            def record(**kwargs):
                self.runtime = grid, kwargs

            return record

    index = RecordingKernel(hash_state._engram_req_index_kernel)
    hashing = RecordingKernel(hash_state._hash_ids_kernel)
    with (
        patch.object(hash_state._REQUEST_INDEX, "kernel", index),
        patch.object(hash_state._HASH_IDS, "kernel", hashing),
        patch.object(type(hash_state._HASH_IDS), "supports_parallel_compile", False),
    ):
        registry.warmup()
        output = state(
            token_ids,
            positions,
            query,
            None,
            lookback,
            None,
            image_token_id=42,
            image_pad_token_id=43,
            valid_token_count=valid_count,
            mask_out=mask,
            blocked_mask=True,
            layer_first=True,
        )

    assert output.shape == (2, 32, 24)
    assert index.runtime is not None
    assert hashing.runtime is not None
    assert index.runtime[0] == (1,)
    assert hashing.runtime[0] == (1, 2)
    triton_dynamic = {"num_tokens", "num_query_rows"}

    def launch_signature(kwargs):
        return {name: getattr(value, "dtype", value) for name, value in kwargs.items() if name not in triton_dynamic}

    for runtime, kernel in ((index.runtime, index), (hashing.runtime, hashing)):
        assert launch_signature(runtime[1]) in [launch_signature(args) for args in kernel.compiled]
