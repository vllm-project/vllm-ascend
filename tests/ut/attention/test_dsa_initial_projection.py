# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel import dsa_cp, dsa_v41_cp
from vllm_ascend.attention.dsa_v1 import AscendDSAImpl, AscendDSAMetadata
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata
from vllm_ascend.attention.utils import has_initial_prefill, has_requests_to_run_as_prefill
from vllm_ascend.weight_switch import (
    OProjectionMode,
    ParallelOProjection,
    WeightSwitchConfig,
    WeightSwitchGatherSpec,
    WeightSwitchMixin,
)


class _LinearMethod(WeightSwitchMixin):
    supports_weight_switch = True
    weight_switch_gather_specs = (WeightSwitchGatherSpec("weight", gather_dim=1),)


@pytest.fixture
def projection(monkeypatch):
    layer = torch.nn.Module()
    layer.input_size = 4
    layer.input_size_per_partition = 2
    layer.output_size = layer.output_size_per_partition = 3
    layer.weight = torch.nn.Parameter(torch.arange(6.0).reshape(3, 2), requires_grad=False)
    layer.quant_method = _LinearMethod()
    group = SimpleNamespace(world_size=2, rank_in_group=0)
    projection = ParallelOProjection(
        layer.input_size_per_partition,
        layer,
        config=WeightSwitchConfig.from_group(group, shard_axis="input"),
        tp_group=group,
        pool={},
        pool_key="dsa_initial_projection_test",
        project_full=lambda inputs, output: output.fill_(7),
        decode_sharded=True,
    )
    projection.enabled = True
    projection.enable()
    waits = Mock()

    def gather(state, config):
        assert not state.handles
        state.handles.append(SimpleNamespace(wait=waits))
        state.gather_parts["weight"].full_tensor.fill_(1)

    monkeypatch.setattr(layer.quant_method, "all_gather_weight", gather)
    return projection, waits


def _metadata(backend, batch, num_local_tokens, decode_sharded):
    has_prefill = has_requests_to_run_as_prefill(batch)
    initial_prefill = has_initial_prefill(batch)
    if backend == "dsa":
        local = AscendDSAMetadata(
            num_actual_tokens=num_local_tokens,
            num_decodes=int(num_local_tokens > 0),
            num_decode_tokens=num_local_tokens,
            num_prefills=0,
            attn_state=AscendAttentionState.DecodeOnly,
            pcp_has_initial_prefill=initial_prefill,
        )
        if not has_prefill and not decode_sharded:
            return local
        global_metadata = AscendDSAMetadata(
            num_actual_tokens=1,
            num_decodes=int(not has_prefill),
            num_decode_tokens=int(not has_prefill),
            num_prefills=int(has_prefill),
        )
        return dsa_cp.AscendDSAPCPMetadata.from_local_metadata(
            local,
            1,
            torch.tensor([0]),
            global_metadata,
            pcp_has_global_prefill=has_prefill,
        )
    empty = torch.empty(0, dtype=torch.int64)
    local = AscendDSAV41Metadata(
        block_table=empty,
        query_start_loc=empty,
        seq_lens=empty,
        slot_mapping=empty,
        compress_ratio=1,
        storage_block_size=1,
        is_compressor_state=False,
        num_actual_tokens=num_local_tokens,
        attn_state=AscendAttentionState.DecodeOnly,
        pcp_has_initial_prefill=initial_prefill,
    )
    if not has_prefill and not decode_sharded:
        return local
    global_metadata = AscendDSAV41Metadata(
        block_table=empty,
        query_start_loc=empty,
        seq_lens=empty,
        slot_mapping=empty,
        compress_ratio=1,
        storage_block_size=1,
        is_compressor_state=False,
        num_actual_tokens=1,
        num_prefills=int(has_prefill),
    )
    return dsa_v41_cp.AscendDSAV41PCPMetadata.from_local_metadata(
        local,
        global_metadata,
        1,
        torch.tensor([0]),
        Mock(),
    )


@pytest.mark.parametrize("backend", ["dsa", "dsa_v41"])
@pytest.mark.parametrize("decode_sharded", [False, True], ids=["replicated_decode", "sharded_decode"])
@pytest.mark.parametrize("num_local_tokens", [0, 1], ids=["idle_rank", "query_owner"])
@pytest.mark.parametrize(
    "computed_tokens,as_decode,expected_mode",
    [
        (0, True, OProjectionMode.FULL_WEIGHT),
        (4096, True, OProjectionMode.EXCHANGE_TOKENS),
        (0, False, OProjectionMode.FULL_WEIGHT),
    ],
    ids=["fresh_one_token", "cached_one_token", "long_initial_prefill"],
)
def test_global_initial_prefill_selects_projection_and_restores_decode(
    backend, decode_sharded, num_local_tokens, computed_tokens, as_decode, expected_mode, projection, monkeypatch
):
    projection, waits = projection
    projection.decode_sharded = decode_sharded
    if not decode_sharded and expected_mode is OProjectionMode.EXCHANGE_TOKENS:
        expected_mode = OProjectionMode.LOCAL_WEIGHT
    batch = SimpleNamespace(
        is_prefilling_np=np.array([True]),
        num_computed_prefill_tokens_np=np.array([computed_tokens]),
        prefill_runs_as_decode_np=np.array([as_decode]),
    )
    metadata = _metadata(backend, batch, num_local_tokens, decode_sharded)
    hidden = torch.ones(1, 4)
    output = torch.empty(1, 3)
    modes = []
    local_address = projection.o_proj.weight.data_ptr()
    weight_state = projection._weight_switch_states[0][2]
    active_metadata = [metadata]
    native_cache_preparations = []

    def project_full(inputs, result):
        assert projection.o_proj.weight.data_ptr() == weight_state.gather_parts["weight"].full_tensor.data_ptr()
        return result.fill_(7)

    projection.project_full = Mock(side_effect=project_full)

    def attention(owner, *args):
        modes.append(projection.mode)
        current = active_metadata[0]
        if backend == "dsa" and not isinstance(current, dsa_cp.AscendDSAPCPMetadata):
            assert owner._prepare_caches_and_query("layer", hidden, (), {"swa": current}, None) == (False, None)
        elif backend == "dsa_v41" and not isinstance(current, dsa_v41_cp.AscendDSAV41PCPMetadata):
            assert (
                owner._prepare_inputs_and_caches(attn, hidden, SimpleNamespace(swa=current), {"swa": current})
                is current
            )
        else:
            # PCP cache preparation launches the same gather after KV updates.
            projection.all_gather_weights()
        if projection.uses_full_weight and num_local_tokens:
            projection.forward(hidden, output)
        return output

    if backend == "dsa":
        impl = dsa_cp.AscendDSAPCPImpl.__new__(dsa_cp.AscendDSAPCPImpl)
        impl._parallel_o_proj = projection
        monkeypatch.setattr(AscendDSAImpl, "forward", attention)

        def prepare_native(owner, name, hidden, cache, metadata, layer_metadata):
            native_cache_preparations.append(metadata["swa"])
            return False, None

        monkeypatch.setattr(AscendDSAImpl, "_prepare_caches_and_query", prepare_native)
        # Empty decode owners still enter token exchange after attention returns.
        monkeypatch.setattr(impl, "_get_o_proj_input_shape", lambda metadata: (1, 4))
        monkeypatch.setattr(impl, "_forward_o_proj", lambda inputs, output: output.zero_())

        def forward(current_metadata):
            active_metadata[0] = current_metadata
            return impl.forward("layer", hidden, (), {"swa": current_metadata}, output)
    else:
        impl = dsa_v41_cp.AscendDSAV41PCPImpl.__new__(dsa_v41_cp.AscendDSAV41PCPImpl)
        impl.swa_prefix = "swa"
        attn = SimpleNamespace(
            dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=SimpleNamespace(_parallel_o_proj=projection)))
        )
        context = SimpleNamespace(attn_metadata={"swa": metadata})
        monkeypatch.setattr(dsa_v41_cp, "get_forward_context", lambda: context)
        monkeypatch.setattr(dsa_v41_cp._ReplicatedCacheImpl, "forward", attention)

        def prepare_native(owner, attn, hidden, metadata, metadata_by_prefix):
            native_cache_preparations.append(metadata.swa)
            return metadata.swa

        monkeypatch.setattr(dsa_v41_cp._ReplicatedCacheImpl, "_prepare_inputs_and_caches", prepare_native)

        def forward(current_metadata):
            active_metadata[0] = current_metadata
            context.attn_metadata["swa"] = current_metadata
            return impl.forward(attn, torch.tensor([0]), hidden, output)

    assert forward(metadata) is output
    assert modes == [expected_mode]
    assert metadata.pcp_has_initial_prefill == (computed_tokens == 0)
    assert metadata.attn_state is AscendAttentionState.DecodeOnly
    if backend == "dsa":
        assert getattr(metadata, "pcp_has_global_prefill", False) == (not as_decode)
    else:
        assert (metadata.global_metadata is not None and metadata.global_metadata.num_prefills > 0) == (not as_decode)
    if as_decode and not decode_sharded:
        # A projection-only FULL mode must not force the global KV cache path.
        expected_type = AscendDSAMetadata if backend == "dsa" else AscendDSAV41Metadata
        assert type(metadata) is expected_type
        assert native_cache_preparations == [metadata]
    else:
        assert not native_cache_preparations
    if expected_mode is OProjectionMode.FULL_WEIGHT and num_local_tokens:
        torch.testing.assert_close(output, torch.full_like(output, 7), rtol=0, atol=0)
    assert waits.call_count == int(expected_mode is OProjectionMode.FULL_WEIGHT)
    assert not weight_state.handles
    assert projection.mode is OProjectionMode.LOCAL_WEIGHT
    assert projection.o_proj.weight.data_ptr() == local_address

    # The next cached-tail batch must immediately recover ordinary decode mode.
    batch.num_computed_prefill_tokens_np[:] = 4096
    batch.prefill_runs_as_decode_np[:] = True
    assert forward(_metadata(backend, batch, num_local_tokens, decode_sharded)) is output
    expected_decode = OProjectionMode.EXCHANGE_TOKENS if decode_sharded else OProjectionMode.LOCAL_WEIGHT
    assert modes[-1] is expected_decode
    assert projection.mode is OProjectionMode.LOCAL_WEIGHT
    assert not weight_state.handles
    assert projection.o_proj.weight.data_ptr() == local_address
