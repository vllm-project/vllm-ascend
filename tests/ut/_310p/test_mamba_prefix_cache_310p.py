# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU regressions for 310P hybrid prefix-cache state migration."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.model_executor.layers.mamba.mamba_utils import get_conv_copy_spec, get_temporal_copy_spec
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from vllm_ascend._310p.worker.v2 import model_state
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, LegacyMambaSpec, UniformTypeKVCacheSpecs
from vllm_ascend.worker.v2.model_states.default import AscendModelState


@pytest.fixture
def state():
    def init_parent(self, *_):
        self.max_num_reqs = 2
        self._align_mode = self.prefix_caching = True
        self.recoverssm = None
        self.cache_config = SimpleNamespace(block_size=16, mamba_block_size=64)
        self._mamba_spec = None

    with (
        patch.object(model_state.AscendMambaHybridModelState, "__init__", init_parent),
        patch.object(model_state.Ascend310PMambaHybridModelState, "_replace_310p_rope_state"),
        patch.object(model_state, "is_pin_memory_available", return_value=False),
    ):
        return model_state.Ascend310PMambaHybridModelState(None, None, None, torch.device("cpu"))


@pytest.mark.parametrize(("computed", "column"), [(0, -1), (1, 0), (64, 0), (65, 1), (128, 1)])
def test_prefix_hit_uses_mamba_block_columns(state, computed, column):
    # A recycled slot may still hold the preceding request's acceptance count.
    state._num_accepted_tokens_cpu[1] = 3
    with patch.object(AscendModelState, "add_request"):
        state.add_request(1, SimpleNamespace(num_computed_tokens=computed))
    assert state._mamba_state_idx_cpu[1] == column
    assert state._num_accepted_tokens_cpu[1] == 1


def _hybrid_group(state, *, short_conv_first=False, dim_first=False):
    gdn = MambaAttentionBackendEnum.GDN_ATTN
    short_conv = MambaAttentionBackendEnum.SHORT_CONV
    # Equal page sizes and scheduling policy allow the layers to share a
    # block table even though only GDN has a temporal state.
    gdn_conv = (2, 4) if dim_first else (4, 2)
    ple_conv = (2, 6) if dim_first else (6, 2)
    layouts = {"gdn": (gdn, (gdn_conv, (2, 2))), "ple": (short_conv, (ple_conv,))}
    if short_conv_first:
        layouts = dict(reversed(layouts.items()))
    specs = {
        name: LegacyMambaSpec(
            block_size=64,
            mamba_cache_mode="align",
            num_speculative_blocks=2,
            mamba_type=backend,
            shapes=shapes,
            dtypes=(torch.float16,) * len(shapes),
        )
        for name, (backend, shapes) in layouts.items()
    }
    group = KVCacheGroupSpec(list(specs), UniformTypeKVCacheSpecs(block_size=64, kv_cache_specs=specs))
    layers = {}
    for name, spec in specs.items():
        tensors = [torch.arange(8 * rows * cols, dtype=torch.float16).view(8, rows, cols) for rows, cols in spec.shapes]
        layers[name] = SimpleNamespace(kv_cache=tensors)
    state.model = SimpleNamespace(
        get_mamba_state_copy_funcs=lambda types: {
            gdn: (get_conv_copy_spec, get_temporal_copy_spec),
            short_conv: (get_conv_copy_spec,),
        }
    )
    state.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=layers))
    return SimpleNamespace(kv_cache_groups=[group]), layers


def _batch(computed, scheduled):
    return SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([1]),
        num_computed_tokens_np=np.array([computed]),
        num_scheduled_tokens=np.array([scheduled]),
        num_draft_tokens_per_req=np.array([scheduled - 1]),
        query_start_loc_np=np.array([0, scheduled]),
        block_tables_np=(np.array([[5, 2, 6, 3, 4]]),),
    )


@pytest.mark.parametrize("short_conv_first", [False, True])
def test_prefix_migration_copies_state_per_layer(state, short_conv_first):
    config, layers = _hybrid_group(state, short_conv_first=short_conv_first)
    # Resume on the boundary and enter the next block on a permuted table.
    state._mamba_state_idx_cpu[:] = [-1, 0]
    state.preprocess_state(_batch(64, 1), (), config, torch.tensor([0, 64]))
    for layer in layers.values():
        for cache in layer.kv_cache:
            torch.testing.assert_close(cache[2], cache[5])
    assert state._mamba_state_idx_cpu.tolist() == [-1, 1]


@pytest.mark.parametrize("dim_first", [False, True])
def test_speculative_boundary_uses_accepted_state_for_each_layer(state, dim_first):
    config, layers = _hybrid_group(state, dim_first=dim_first)
    # Starting at 126, three verification rows reach column 2. Accepting
    # only two leaves a checkpoint at 128 (column 1), with an offset of 1.
    state._mamba_state_idx_cpu[1] = 1
    with patch.object(model_state, "is_conv_state_dim_first", return_value=dim_first):
        state.preprocess_state(_batch(126, 3), (), config, torch.tensor([0, 126]))
        # Simulate the verify step producing fresh conv windows in block 6.
        for layer in layers.values():
            layer.kv_cache[0][6].add_(100)
        state.postprocess_state(torch.tensor([1]), torch.tensor([2]), torch.tensor([0, 128]))

    for layer in layers.values():
        conv = layer.kv_cache[0]
        if dim_first:
            conv = conv.transpose(1, 2)
        torch.testing.assert_close(conv[2, :-1], conv[6, 1:])
    temporal = layers["gdn"].kv_cache[1]
    torch.testing.assert_close(temporal[2], temporal[3])
    assert state._num_accepted_tokens_cpu.tolist() == [1, 2]


def test_invalid_copy_plan_fails_before_migration(state):
    config, layers = _hybrid_group(state)
    funcs = state.model.get_mamba_state_copy_funcs(set())
    funcs[MambaAttentionBackendEnum.SHORT_CONV] = (get_conv_copy_spec, get_temporal_copy_spec)
    state.model.get_mamba_state_copy_funcs = lambda types: funcs
    before = layers["gdn"].kv_cache[0].clone()
    with pytest.raises(AssertionError, match="state copy funcs"):
        state.preprocess_state(_batch(64, 1), (), config, torch.tensor([0, 64]))
    torch.testing.assert_close(layers["gdn"].kv_cache[0], before)
