# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker ownership survives the scheduler's representative-only cache config."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from zmq.constants import SocketOption
from zmq.error import ZMQError

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import lookup_key
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import SharedPoolTransfer


def description():
    # Group 1 is draft-only; group 2 is a request-lifetime ring.
    return {"version": 1, "group_count": 4, "target_groups": [0, 2, 3], "prefix_groups": [0, 3], "stateful": True}


@pytest.mark.parametrize(
    "change",
    [
        {"version": 2},
        {"group_count": 5},
        {"target_groups": [0, 0]},
        {"target_groups": [True]},
        {"target_groups": [4]},
        {"prefix_groups": [1]},
        {"prefix_groups": []},
        {"stateful": None},
    ],
)
def test_malformed_group_manifest_rejected(change):
    value = description() | change
    with pytest.raises(ValueError):
        lookup_key.validate_shared_groups(value, 4)


def test_registered_layouts_are_authoritative():
    transfer = object.__new__(SharedPoolTransfer)
    transfer._registered = False
    transfer.worker = SimpleNamespace(kv_cache_config=SimpleNamespace(kv_cache_groups=[None] * 4))
    transfer.layouts = {0: SimpleNamespace(specs={}, family="full"), 3: SimpleNamespace(specs={}, family="state")}
    transfer.request_states = {2: SimpleNamespace(metadata=SimpleNamespace(cache_family="ring"))}
    transfer.draft_layouts = {}
    transfer.draft_request_states = {}
    with pytest.raises(RuntimeError, match="not been registered"):
        transfer.describe_groups()
    transfer._registered = True
    manifest = transfer.describe_groups()
    schema = manifest.pop("handoff_schema")
    assert len(schema) == 64 and manifest == description()
    transfer.layouts = {1: transfer.layouts[3], 0: transfer.layouts[0]}
    moved_schema = transfer.describe_groups()["handoff_schema"]
    assert moved_schema != schema
    transfer.draft_layouts[1] = transfer.layouts.pop(1)
    assert transfer.describe_groups()["handoff_schema"] != moved_schema


@pytest.mark.parametrize("bad_reply", [False, True])
def test_existing_lookup_rpc_returns_groups_and_fails_closed(tmp_path, monkeypatch, bad_reply):
    monkeypatch.setattr(lookup_key, "get_zmq_rpc_path_lookup", lambda _: f"ipc://{tmp_path}/groups")
    manifest = deepcopy(description())
    if bad_reply:
        manifest["prefix_groups"] = [1]
    worker = SimpleNamespace(shared_pool=SimpleNamespace(describe_groups=lambda: manifest))
    server = lookup_key.LookupKeyServer(worker, None)
    client = lookup_key.LookupKeyClient(None)
    try:
        if bad_reply:
            with pytest.raises(ValueError):
                client.describe_shared_groups(4)
            assert client.closed
        else:
            assert client.describe_shared_groups(4) == description()
            assert not client.closed
    finally:
        client.close()
        server.close()


def test_unavailable_worker_is_not_a_cache_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(lookup_key, "get_zmq_rpc_path_lookup", lambda _: f"ipc://{tmp_path}/absent")
    client = lookup_key.LookupKeyClient(None)
    client.socket.setsockopt(SocketOption.RCVTIMEO, 20)
    with pytest.raises(ZMQError):
        client.describe_shared_groups(4)
    assert client.closed


@pytest.mark.parametrize("draft_first", [False, True])
def test_worker_ownership_survives_scheduler_projection(draft_first):
    import torch
    from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import (
        shared_draft_names,
        target_group_specs,
    )

    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.float16)
    specs = {"draft": spec, "target": spec} if draft_first else {"target": spec, "draft": spec}
    group = KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(item) for name, item in specs.items()})
    modules = {"target": SimpleNamespace(is_draft_layer=False), "draft": SimpleNamespace(is_draft_layer=True)}
    worker_config = KVCacheConfig(
        num_blocks=3, kv_cache_tensors=[], kv_cache_groups=[group], hisparse_host_num_blocks=0
    )
    scheduler_config = generate_scheduler_kv_cache_config([worker_config])
    draft_names = shared_draft_names(worker_config, modules)
    assert list(target_group_specs(group, draft_names)) == ["target"]

    projected_draft_names = shared_draft_names(scheduler_config, modules)
    projected = list(target_group_specs(scheduler_config.kv_cache_groups[0], projected_draft_names))
    assert projected == ["target"]
    assert list(target_group_specs(group, draft_names)) == ["target"]  # original remains intact


def test_draft_ownership_survives_loss_of_spec_tags():
    import torch
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import shared_draft_names

    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.float16)
    group = KVCacheGroup.from_layers(
        {
            "target": FullAttentionManager.layer_config(spec),
            "draft": FullAttentionManager.layer_config(spec),
        }
    )
    modules = {"target": SimpleNamespace(is_draft_layer=False), "draft": SimpleNamespace(is_draft_layer=True)}
    assert shared_draft_names(SimpleNamespace(kv_cache_groups=[group]), modules) == {"draft"}
