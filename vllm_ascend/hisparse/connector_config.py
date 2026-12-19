# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate the connectors sharing HiSparse's Host source pages."""


def validate_store_topology(config):
    transfer = config.kv_transfer_config
    children = transfer.kv_connector_extra_config["connectors"]
    names = {child.get("kv_connector") for child in children}
    pair = {"HiSparseConnector", "AscendStoreConnector"}
    if names == pair | {"MooncakeConnectorV2"}:
        if len(children) != 3:
            raise ValueError("HiSparse pooling requires exactly one instance of each connector")
        by_name = {child["kv_connector"]: child for child in children}
        pd = by_name["MooncakeConnectorV2"]
        extra = pd.get("kv_connector_extra_config") or {}
        if (
            transfer.kv_role != "kv_consumer"
            or pd.get("kv_role") != "kv_consumer"
            or any(by_name[name].get("kv_role") != "kv_both" for name in pair)
            or extra.get("transfer_backend") != "memfabric"
        ):
            raise ValueError(
                "HiSparse pooling PD requires a consumer MultiConnector and MemFabric Mooncake consumer, "
                "with kv_both HiSparseConnector and AscendStoreConnector children"
            )
        parallel = config.parallel_config
        if (
            getattr(parallel, "prefill_context_parallel_size", 1) != 1
            or getattr(parallel, "decode_context_parallel_size", 1) != 1
        ):
            raise ValueError("HiSparse pooling PD requires PCP=1 and DCP=1")
        return
    if transfer.kv_role != "kv_both" or any(child.get("kv_role") != "kv_both" for child in children):
        raise ValueError(
            "HiSparse with AscendStore requires kv_role='kv_both' on MultiConnector and all children. "
            "PD disaggregation is unsupported without a MemFabric Mooncake consumer."
        )
    if names != pair:
        raise ValueError("HiSparse with AscendStore supports only HiSparseConnector and AscendStoreConnector children.")
    if len(children) != len(pair):
        raise ValueError("HiSparse pooling requires exactly one HiSparseConnector and one AscendStoreConnector.")
