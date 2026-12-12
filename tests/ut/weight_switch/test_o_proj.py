# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for producer inputs and borrowed collective output buffers."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.weight_switch import ParallelOProjection, WeightSwitchConfig


@pytest.fixture
def projection():
    group = SimpleNamespace(world_size=2, rank_in_group=1, device_group=object(), unique_name="pcp")
    layer = torch.nn.Linear(4, 3, bias=False)
    layer.output_size_per_partition = 3
    component = ParallelOProjection(
        4,
        layer,
        config=WeightSwitchConfig.from_group(group),
        tp_group=SimpleNamespace(world_size=1, rank_in_group=0),
        pool={},
        pool_key="test",
        project_full=lambda inputs, output: output,
        decode_sharded=True,
    )
    component._prepare_exchange_buffers(
        SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.float32),
            scheduler_config=SimpleNamespace(max_num_seqs=4),
            num_speculative_tokens=0,
            compilation_config=SimpleNamespace(max_cudagraph_capture_size=8, cudagraph_capture_sizes=[1, 4, 8]),
        )
    )
    return component


def _rows(count, width, layout):
    if layout == "strided":
        return torch.arange(count * width * 2, dtype=torch.float32).reshape(count, width * 2)[:, ::2]
    if layout == "offset":
        return torch.arange(count * width + 1, dtype=torch.float32)[1:].reshape(count, width)
    return torch.arange(count * width, dtype=torch.float32).reshape(count, width)


@pytest.mark.parametrize("count", [1, 4, 8])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "offset"])
def test_collectives_reuse_producer_storage_and_fixed_outputs(projection, monkeypatch, count, layout):
    component = projection
    group = component.config.group.device_group
    assert len(component.o_proj_full_pools) == 4
    gather_address = component.all_gather_output.data_ptr()
    scatter_address = component.reduce_scatter_output.data_ptr()
    for step in range(2):
        inputs = _rows(count, component.input_size, layout)
        inputs.add_(step)
        partial = _rows(component.config.world_size * count, component.output_size, layout)
        partial.add_(step)
        expected_gather = torch.cat((inputs + 100, inputs))
        expected_output = (partial * 2).chunk(component.config.world_size)[component.config.rank]

        def gather(destination, source, *, group, inputs=inputs, expected_gather=expected_gather):
            assert group is component.config.group.device_group
            assert source.is_contiguous()
            reuse_input = inputs.is_contiguous() and inputs.storage_offset() == 0
            assert (source.data_ptr() == inputs.data_ptr()) == reuse_input
            if not reuse_input:
                assert source.data_ptr() == component.all_gather_input.data_ptr()
            assert destination.data_ptr() == gather_address
            assert torch.equal(source, inputs)
            destination.copy_(expected_gather)

        def scatter(destination, source, *, group, partial=partial, expected_output=expected_output):
            assert group is component.config.group.device_group
            assert source.is_contiguous()
            reuse_input = partial.is_contiguous() and partial.storage_offset() == 0
            assert (source.data_ptr() == partial.data_ptr()) == reuse_input
            if not reuse_input:
                assert source.data_ptr() == component.reduce_scatter_input.data_ptr()
            assert destination.data_ptr() == scatter_address
            assert torch.equal(source, partial)
            destination.copy_(expected_output)

        monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
        monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", scatter)
        assert torch.equal(component._gather_tokens(inputs), expected_gather)
        assert torch.equal(component._scatter_tokens(partial, count), expected_output)
        assert component.config.group.device_group is group


def test_exchange_capacity_guard(projection, monkeypatch):
    def unexpected_collective(*args, **kwargs):
        pytest.fail("An oversized input must fail before communication")

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", unexpected_collective)
    with pytest.raises(ValueError, match="capacity"):
        projection._gather_tokens(torch.empty(projection.token_capacity + 1, projection.input_size))


def test_exchange_requires_prepared_outputs(projection):
    projection.all_gather_output = None
    projection.reduce_scatter_output = None
    with pytest.raises(RuntimeError, match="prepared before forward"):
        projection._gather_tokens(torch.ones(1, projection.input_size))
    with pytest.raises(RuntimeError, match="prepared before forward"):
        projection._scatter_tokens(torch.ones(2, projection.output_size), 1)
