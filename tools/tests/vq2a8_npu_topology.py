# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Record runtime core properties without claiming a kernel launch observation."""


def collect_device_topology(torch, expected_aic_cores=None):
    records = []
    query = getattr(torch.npu, "get_device_properties", None)
    for index in range(torch.npu.device_count()):
        properties = query(index) if query is not None else None

        def positive_count(name, properties=properties):
            value = getattr(properties, name, None)
            return value if type(value) is int and value > 0 else None

        cube = positive_count("cube_core_num")
        vector = positive_count("vector_core_num")
        capacity = min(cube, vector // 2) if cube is not None and vector is not None else None
        record = {
            "logical_device": index,
            "cube_core_num": cube,
            "vector_core_num": vector,
            "resource_limited_block_dim": capacity,
            "source": "torch.npu.get_device_properties" if properties is not None else "unavailable",
            "observed_launch_block_dim": None,
            "launch_evidence": "unknown; environment preflight does not execute or profile the operator",
        }
        records.append(record)
        if expected_aic_cores is not None and (cube != expected_aic_cores or capacity != expected_aic_cores):
            raise RuntimeError(
                f"NPU {index} cannot verify {expected_aic_cores} AIC cores with two AIV per block: {record}"
            )
    return records
