# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise real load planning and reloading with CPU memory in place of HIXL."""

import gc
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import cached_property
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest
import ray
import ray.experimental
import torch

from vllm_ascend.distributed.weight_transfer.sharded_rdt_compat import SPLIT, missing_api

if missing := missing_api():
    pytest.skip(f"vLLM lacks sharded_rdt API {missing}", allow_module_level=True)

from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

if TYPE_CHECKING or SPLIT:
    from vllm.distributed.weight_transfer.sharded_common import box_slices
else:
    from vllm.distributed.weight_transfer.sharded_rdt_common import box_slices
from vllm.distributed.weight_transfer.sharded_rdt_engine import (
    ShardedRDTWeightTransferInitInfo,
    ShardedRDTWeightTransferUpdateInfo,
)
from vllm.model_executor.model_loader.reload import lifecycle
from vllm.model_executor.model_loader.reload.direct import track_loaded_params
from vllm.model_executor.model_loader.utils import process_weights_after_loading

from vllm_ascend.distributed.weight_transfer import sharded_rdt_engine as transport
from vllm_ascend.distributed.weight_transfer import sharded_rdt_trainer as tx
from vllm_ascend.distributed.weight_transfer.sharded_rdt_trainer import ShardedRDTTrainerInitInfo


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.local = torch.nn.Parameter(torch.zeros(2, 4), requires_grad=False)
        self.full = torch.nn.Parameter(torch.zeros(6, 4), requires_grad=False)
        self.loaded = []

    def load_weights(self, weights):
        loaded = set()
        for name, tensor in weights:
            if name == "unused":
                continue
            self.loaded.append((name, tuple(tensor.shape)))
            if name == "local":
                self.local.copy_(tensor[2:4])
            else:
                self.full.copy_(tensor + 1)
            loaded.add(name)
        return loaded


@pytest.fixture
def receiver(monkeypatch):
    # CI's CPU Ray can predate tensor transport. This loopback only exchanges
    # descriptors, so no NIXL target should ever be set, even with newer Ray.
    if not hasattr(ray.experimental, "set_target_for_ref"):
        import vllm.distributed.weight_transfer.sharded_rdt_engine as upstream

        monkeypatch.setattr(upstream, "check_ray_rdt_version", lambda: None)
        monkeypatch.setattr(ray.experimental, "set_target_for_ref", pytest.fail, raising=False)
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    monkeypatch.setattr(lifecycle, "_weight_update_active", False)
    monkeypatch.setattr(torch, "npu", MagicMock(), raising=False)
    actor = MagicMock()
    session = MagicMock()
    session.allocate.side_effect = lambda n: torch.empty(n, dtype=torch.uint8)
    monkeypatch.setattr(transport, "HixlSession", lambda device: session)
    monkeypatch.setattr(ray, "get_actor", lambda *a, **kw: actor)
    monkeypatch.setattr(ray, "get", lambda refs: refs)
    monkeypatch.setattr(ray, "wait", lambda refs, **kw: (refs[::-1], []))
    weights = {name: torch.arange(24, dtype=torch.float32).view(6, 4) for name in ("local", "full", "unused")}
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            word_embeddings_untied_by_checkpoint=False, quantization=None, dtype=torch.float32
        ),
        parallel_config=SimpleNamespace(
            distributed_executor_backend="ray", world_size=1, data_parallel_index=0, rank=0
        ),
    )
    model = _Model()
    track_loaded_params(model)
    model.load_weights(weights.items())
    device = torch.device("cpu")
    process_weights_after_loading(model, config.model_config, device)
    transfer_config = WeightTransferConfig(backend="sharded_rdt_hixl")
    engine = transport.ShardedRDTHixlWeightTransferEngine(transfer_config, config, device, model)
    return engine, actor, session, weights


@pytest.fixture
def loopback(receiver):
    return _connect(receiver)


def _connect(receiver):
    engine, actor, session, weights = receiver
    engine.init_transfer_engine(
        ShardedRDTWeightTransferInitInfo(
            trainer_actor_names=["rank0"],
            names=list(weights),
            dtype_names=["float32"] * 3,
            shapes=[[6, 4]] * 3,
            num_consumers=1,
            buffer_bytes=32,
            num_buffers=2,
        )
    )
    engine.start_weight_update()
    wire = actor.register_consumer.remote.call_args.args[1]
    actor.bucket.remote.side_effect = lambda consumer, seq, sync, generation: ("peer", seq, 32)

    def read(endpoint, target, seq, size):
        [(name, box)] = wire[seq]
        src = weights[name][box_slices(box)]
        target.copy_(src.flatten().view(torch.uint8))
        return seq

    session.read.side_effect = read
    return engine, actor, session, weights, wire


def test_slice_fallback_and_slot_reuse(loopback):
    engine, actor, session, weights, wire = loopback
    assert wire[0] == [("local", ((2, 4), (0, 4)))]
    assert [name for bucket in wire for name, _ in bucket] == ["local", "full", "full", "full"]
    model = engine.model
    for sync in (1, 2):
        if sync == 2:
            engine.start_weight_update()
        model.loaded.clear()
        for tensor in weights.values():
            tensor.add_(100)
        engine.receive_weights(ShardedRDTWeightTransferUpdateInfo(sync_idx=sync))
        engine.finish_weight_update()
        assert model.loaded == [("full", (6, 4))]
        torch.testing.assert_close(model.local, weights["local"][2:4])
        torch.testing.assert_close(model.full, weights["full"] + 1)
    actor.register_consumer.remote.assert_called_once()
    assert actor.release_bucket.remote.call_count == 8
    assert torch.npu.Event.return_value.synchronize.call_count == 6
    engine.shutdown()
    session.close.assert_called_once()
    actor.detach.remote.assert_called_once()


@pytest.mark.parametrize("bad_size", [True, False])
def test_failed_read_does_not_release_source(loopback, bad_size):
    engine, actor, session, _, _ = loopback
    if bad_size:
        actor.bucket.remote.side_effect = lambda consumer, seq, sync, generation: ("peer", seq, 16)
    else:
        session.wait.side_effect = TimeoutError("READ timeout")
    with pytest.raises(ValueError if bad_size else TimeoutError, match="bucket size|READ timeout"):
        engine.update_weights({"sync_idx": 1})
    assert not engine._pending
    actor.release_bucket.remote.assert_not_called()
    if bad_size:
        session.read.assert_not_called()


def test_reconnect_after_rejected_descriptor(receiver, monkeypatch):
    engine, actor, old, weights, _ = _connect(receiver)
    actor.bucket.remote.side_effect = lambda *args: ("peer", 0, 16)
    with pytest.raises(ValueError, match="bucket size"):
        engine.update_weights({"sync_idx": 1})
    old.read.assert_not_called()
    old_generation = engine._generation
    fresh = MagicMock()
    fresh.allocate.side_effect = old.allocate.side_effect
    monkeypatch.setattr(transport, "HixlSession", lambda device: fresh)
    _connect((engine, actor, fresh, weights))
    old.close.assert_called_once()
    actor.detach.remote.assert_called_once_with(0, old_generation)
    weights["local"].add_(5)
    engine.receive_weights(ShardedRDTWeightTransferUpdateInfo(sync_idx=2))
    engine.finish_weight_update()
    torch.testing.assert_close(engine.model.local, weights["local"][2:4])
    engine.shutdown()
    fresh.close.assert_called_once()


def test_close_failure_retains_producer_lease_and_arena(loopback):
    engine, actor, session, _, _ = loopback
    session.close.side_effect = RuntimeError("pending READ")
    with pytest.raises(RuntimeError, match="pending READ"):
        engine.shutdown()
    actor.detach.remote.assert_not_called()
    assert engine._arena is not None
    session.close.side_effect = None
    engine.shutdown()
    actor.detach.remote.assert_called_once()
    assert engine._arena is None


def test_partial_failure_only_acknowledges_completed_read(loopback, monkeypatch):
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    engine, actor, session, weights, _ = loopback
    session.wait.side_effect = [None, TimeoutError("second read")]
    with pytest.raises(TimeoutError, match="second read"):
        engine.update_weights({"sync_idx": 1})
    actor.release_bucket.remote.assert_called_once_with(1, 0, 1, engine._generation)
    assert not engine._pending
    actor.detach.remote.assert_not_called()
    with pytest.raises(RuntimeError):
        engine.update_weights({"sync_idx": 2})
    previous = engine._generation
    session.close.side_effect = RuntimeError("Unconfirmed HIXL READ")
    with pytest.raises(RuntimeError, match="Unconfirmed"):
        engine.shutdown()
    actor.detach.remote.assert_not_called()
    session.close.side_effect = None
    engine.shutdown()
    actor.detach.remote.assert_called_once_with(0, previous)

    replacement = MagicMock()
    replacement.allocate.side_effect = session.allocate.side_effect
    monkeypatch.setattr(transport, "HixlSession", lambda device: replacement)
    _connect((engine, actor, replacement, weights))
    assert engine._generation != previous
    weights["local"].add_(7)
    weights["full"].add_(9)
    engine.update_weights({"sync_idx": 2})
    engine.finish_weight_update()
    torch.testing.assert_close(engine.model.local, weights["local"][2:4])
    torch.testing.assert_close(engine.model.full, weights["full"] + 1)
    engine.shutdown()
    replacement.close.assert_called_once()


def test_publish_to_reload(receiver, monkeypatch):
    """Run both upstream loops, substituting CPU storage and in-process Ray calls."""
    engine, _, session, weights = receiver

    class Source(WeightSource):
        @cached_property
        def metadata(self):
            return [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in weights.items()]

        def iter_full(self):
            yield from weights.items()

    monkeypatch.setattr(gc, "freeze", lambda: None)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    if not SPLIT:
        monkeypatch.setattr(tx, "check_ray_rdt_version", lambda: None)
    torch.npu.current_device.return_value = 0
    cpu_to = torch.Tensor.to

    def to(t, *args, **kw):
        return t if args == ("npu",) else cpu_to(t, *args, **kw)

    monkeypatch.setattr(torch.Tensor, "to", to)
    shared = {}

    def export(t):
        shared[t.data_ptr()] = t
        return (None,) * 6 + (0, t.data_ptr(), t.nbytes, 0)

    def rebuild(*args):
        return shared[args[7]]

    monkeypatch.setattr(tx, "_reduce_npu_storage", export)
    monkeypatch.setattr(tx, "_ipc_device_index", lambda rebuild: 6)
    monkeypatch.setitem(
        sys.modules, "torch_npu.multiprocessing.reductions", SimpleNamespace(rebuild_npu_tensor=rebuild)
    )
    server: tx._HixlProducerServer | None = None

    def read(peer, target, ptr, nbytes):
        assert server is not None
        value = next(x for x in server._reads.values() if x.data_ptr() == ptr)
        target.copy_(value)
        return ptr

    session.read.side_effect = read
    session.endpoint = "peer"
    monkeypatch.setattr(tx, "HixlSession", lambda device: session)
    client = SimpleNamespace(
        is_paused=lambda: True,
        pause_generation=MagicMock(),
        resume_generation=pytest.fail,
        init_weight_transfer_engine=lambda d: engine.init_transfer_engine(engine.parse_init_info(d)),
        start_weight_update=engine.start_weight_update,
        update_weights=engine.update_weights,
        finish_weight_update=engine.finish_weight_update,
    )

    with ThreadPoolExecutor(12) as pool:

        class Actor:
            def __getattr__(self, name):
                return SimpleNamespace(remote=lambda *a: pool.submit(getattr(server, name), *a))

        actor = Actor()

        def create(**kwargs):
            nonlocal server
            cpu = torch.device("cpu")
            with monkeypatch.context() as patch:
                patch.setattr(torch, "device", lambda *a: cpu)
                server = tx._HixlProducerServer(**kwargs)
            return actor

        def get(fs):
            return [f.result(12) for f in fs] if isinstance(fs, list) else fs.result(12)

        def ready(fs, **kw):
            done, rest = wait(fs, timeout=kw.get("timeout", 10), return_when=FIRST_COMPLETED)
            return list(done), list(rest)

        monkeypatch.setattr(
            ray, "remote", lambda cls: SimpleNamespace(options=lambda **kw: SimpleNamespace(remote=create))
        )
        monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "ab" * 28))
        monkeypatch.setattr(ray, "get_actor", lambda *a, **kw: actor)
        monkeypatch.setattr(ray, "kill", lambda x: None)
        monkeypatch.setattr(ray, "get", get)
        monkeypatch.setattr(ray, "wait", ready)
        trainer = tx.ShardedRDTHixlTrainerWeightTransferEngine.trainer_init(
            ShardedRDTTrainerInitInfo(rank=0, num_consumers=1, buffer_bytes=32, num_buffers=2, stall_timeout_s=5),
            client=client,
            source=Source(),
        )
        for _ in range(5):
            for tensor in weights.values():
                tensor.add_(10)
            trainer.send_weights()
            torch.testing.assert_close(engine.model.local, weights["local"][2:4])
            torch.testing.assert_close(engine.model.full, weights["full"] + 1)
            assert server is not None
            assert not server._reads and not server._holds and not trainer._inflight
        engine.shutdown()
        trainer.shutdown()
