# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from tools.tests.vq2a8_npu_topology import collect_device_topology


def runtime(*properties):
    return SimpleNamespace(
        npu=SimpleNamespace(device_count=lambda: len(properties), get_device_properties=lambda index: properties[index])
    )


@pytest.mark.parametrize("cores", [28, 32, 36])
def test_runtime_topology_is_recorded_separately_from_launch_evidence(cores):
    devices = runtime(SimpleNamespace(cube_core_num=cores, vector_core_num=cores * 2))
    (record,) = collect_device_topology(devices, cores)
    assert record["cube_core_num"] == cores and record["vector_core_num"] == cores * 2
    assert record["resource_limited_block_dim"] == cores
    assert record["observed_launch_block_dim"] is None
    assert record["launch_evidence"].startswith("unknown")


@pytest.mark.parametrize(
    "properties",
    [
        SimpleNamespace(cube_core_num=32, vector_core_num=64),
        SimpleNamespace(cube_core_num=28, vector_core_num=54),
        SimpleNamespace(cube_core_num=28),
        SimpleNamespace(vector_core_num=56),
        SimpleNamespace(cube_core_num=True, vector_core_num=56),
        SimpleNamespace(cube_core_num=28.0, vector_core_num=56),
    ],
)
def test_expected_28_core_acceptance_fails_for_mismatch_or_incomplete_evidence(properties):
    with pytest.raises(RuntimeError, match="cannot verify 28 AIC"):
        collect_device_topology(runtime(properties), 28)


def test_missing_runtime_properties_remain_unknown_without_an_expected_topology():
    devices = SimpleNamespace(npu=SimpleNamespace(device_count=lambda: 1))
    (record,) = collect_device_topology(devices)
    assert record["cube_core_num"] is record["vector_core_num"] is record["resource_limited_block_dim"] is None
    assert record["source"] == "unavailable" and record["observed_launch_block_dim"] is None


def test_every_visible_device_must_meet_the_expected_topology():
    devices = runtime(
        SimpleNamespace(cube_core_num=28, vector_core_num=56),
        SimpleNamespace(cube_core_num=32, vector_core_num=64),
    )
    with pytest.raises(RuntimeError, match="NPU 1"):
        collect_device_topology(devices, 28)
