# SPDX-License-Identifier: Apache-2.0
import sys
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    get_backend_class,
    resolve_backend,
    threefs_backend,
    threefs_layerwise,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor

CONFIG = dict(threefs_library="bridge.so", threefs_config="launcher", threefs_table="test", threefs_namespace="unit")
PARALLEL = SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1)


@pytest.fixture
def sdk(monkeypatch):
    lib = MagicMock()
    acl = MagicMock()
    acl.rt.memcpy.return_value = 0
    monkeypatch.setitem(sys.modules, "acl", acl)
    monkeypatch.setattr(threefs_layerwise, "_OBJECT_BYTES", 8)
    lib.three_buffer.side_effect = lambda session, size, out: setattr(out._obj, "value", 4096) or 0
    lib.three_open.side_effect = lambda config, table, out: setattr(out._obj, "value", 1) or 0
    lib.three_io.return_value = 0
    lib.three_transfer.return_value = 0
    with patch.object(threefs_backend, "_load", return_value=lib), patch.object(threefs_backend, "torch"):
        yield lib, acl.rt.memcpy


@pytest.fixture
def reader(sdk):
    backend = get_backend_class("threefs")(
        PARALLEL, extra_config=dict(CONFIG, use_layerwise=True, threefs_read_concurrency=2)
    )
    backend.register_buffer([BufferDescriptor(address=128, size_bytes=32)])
    yield backend
    backend.close()


def test_single_registration():
    assert resolve_backend({"backend": "threefs"}) == ("threefs", threefs_backend.ThreeFSBackend)
    assert get_backend_class("threefs_lw") is None
    assert get_backend_class("threefs").layerwise_data_plane == "block_key"


@pytest.mark.parametrize("options", [{}, {"use_layerwise": False}])
def test_whole_block(sdk, options):
    lib, copy = sdk
    with patch.object(threefs_layerwise, "ThreadPoolExecutor") as executor:
        store = get_backend_class("threefs")(PARALLEL, extra_config={**CONFIG, **options})
        executor.assert_not_called()
    with pytest.raises(RuntimeError, match="use_layerwise"):
        store.validate_layerwise_support()
    store.register_buffer([BufferDescriptor(address=128, size_bytes=8)])
    assert store.exists([]) == []
    lib.three_check.return_value = -1
    assert store.exists(["x"]) == [0]
    assert store.put(["x"], [[128]], [[8]]) == [True]
    copy.assert_called_once_with(4096, 8, 128, 8, 2)
    lib.three_io.return_value = -1
    assert store.get(["x"], [[128]], [[8]]) == [-1]
    assert copy.call_count == 1
    with pytest.raises(ValueError):
        store.get(["x"], [[129]], [[8]])
    store.close()
    store.close()
    lib.three_close.assert_called_once()


@pytest.mark.parametrize(
    "options, expected",
    [
        ({}, 16),
        ({"threefs_read_concurrency": 1}, 1),
        ({"threefs_read_concurrency": 4}, 4),
        ({"threefs_read_concurrency": 16}, 16),
    ],
)
def test_layerwise_read_concurrency(sdk, options, expected):
    config = dict(CONFIG, use_layerwise=True, **options)
    with patch.object(threefs_layerwise, "ThreadPoolExecutor") as executor:
        store = get_backend_class("threefs")(PARALLEL, extra_config=config)
        try:
            executor.assert_called_once_with(expected, thread_name_prefix="threefs")
            assert store._layers._depth == expected
        finally:
            store.close()


@pytest.mark.parametrize("depth", [0, 17, True, "2"])
def test_depth(depth):
    with pytest.raises(ValueError, match="threefs_read_concurrency"):
        get_backend_class("threefs")(
            PARALLEL, extra_config=dict(CONFIG, use_layerwise=True, threefs_read_concurrency=depth)
        )


def test_incomplete_or_revoked(reader):
    assert reader.batch_put_start(["x", "y"], [8, 8]) == [0, 0]
    reader.batch_copy_put(["x"], [[128]], [[4]], [[4]])
    assert reader.batch_revoke(["y"]) == [0]
    assert reader.batch_commit(["x", "y"]) == [-1, -1]
    assert reader.batch_get_start(["x", "y"]) == [-1, -1]


def test_disjoint_parallel_reads(reader, sdk):
    lib, copy = sdk
    keys = ["x", "y"]
    args = (keys, [[128], [136]], [[8], [8]], [[0], [0]])
    scheduler = reader.create_scheduler_client(PARALLEL)
    assert reader.batch_put_start(keys, [8, 8]) == [0, 0]
    assert reader.batch_copy_put(*args) == [0, 0]
    assert scheduler.batch_is_readable(keys) == [False, False]
    assert reader.batch_commit(keys) == [0, 0]
    assert scheduler.batch_is_readable(keys) == [True, True]
    assert reader.exists(keys + ["missing"]) == [1, 1, 0]
    lib.three_check.assert_not_called()
    barrier = Barrier(2, timeout=5)

    def read(session, key, offset, size, put):
        barrier.wait()
        return 0

    lib.three_transfer.side_effect = read
    copy.reset_mock()
    reader.batch_copy_get(*args)
    assert sorted(call.args[2] for call in lib.three_transfer.call_args_list) == [0, 8]
    assert [call.args for call in copy.call_args_list] == [(128, 8, 4096, 8, 1), (136, 8, 4104, 8, 1)]
    reader.close()
    assert scheduler.batch_is_readable(keys) == [False, False]


def test_shared_object_and_failure(reader, sdk):
    lib, copy = sdk
    args = (["x", "y"], [[128], [132]], [[4], [4]], [[0], [0]])
    reader.batch_put_start(args[0], [4, 4])
    reader.batch_copy_put(*args)
    reader.batch_commit(args[0])
    copy.reset_mock()
    lib.three_transfer.return_value = -1
    with pytest.raises(RuntimeError, match="read failed"):
        reader.batch_copy_get(*args)
    lib.three_transfer.assert_called_once()
    copy.assert_not_called()


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"use_layerwise": "false"}, "use_layerwise"),
        ({"use_layerwise": True, "use_scheduler_lookup": True}, "scheduler address"),
        ({"use_layerwise": True, "store_tp_size": 1}, "matching KV layouts"),
    ],
)
def test_invalid_mode(options, reason):
    with pytest.raises(ValueError, match=reason):
        get_backend_class("threefs")(PARALLEL, extra_config={**CONFIG, **options})


def test_layerwise_lazy_init(sdk):
    lib, _ = sdk
    store = get_backend_class("threefs")(PARALLEL, lazy_init=True, extra_config=dict(CONFIG, use_layerwise=True))
    lib.three_open.assert_not_called()
    store.validate_layerwise_support()
    store.ensure_initialized()
    lib.three_open.assert_called_once()
    store.close()
    store.close()
    lib.three_close.assert_called_once()
