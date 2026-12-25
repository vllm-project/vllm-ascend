# SPDX-License-Identifier: Apache-2.0
"""Real shared mappings with simulated CANN initialization/cleanup failures."""

import gc
import logging
import weakref
from multiprocessing import shared_memory
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock

import pytest
import torch

from vllm_ascend.models.deepseek_v41.engram import aligned_shm, npu


@pytest.fixture
def shared_buffer_factory(monkeypatch):
    real_shm = shared_memory.SharedMemory
    names, owners = [], []
    lib = SimpleNamespace(
        aclrtHostRegisterV2=Mock(return_value=0),
        aclrtHostUnregister=Mock(return_value=0),
    )

    def device_pointer(pointer, output, flags):
        output._obj.value = pointer.value
        return 0

    lib.aclrtHostGetDevicePointer = Mock(side_effect=device_pointer)

    def make_shm(*args, **kwargs):
        shm = real_shm(*args, **kwargs)
        names.append(shm.name)
        return shm

    monkeypatch.setattr(npu, "_host_library", lambda: lib)
    monkeypatch.setattr(npu.DeviceOperator, "host_register_flags", lambda: 0)
    monkeypatch.setattr(npu.shared_memory, "SharedMemory", make_shm)
    monkeypatch.setattr(npu.dist, "get_global_rank", lambda group, rank: (1, 3)[rank])
    monkeypatch.setattr(npu.dist, "broadcast_object_list", lambda *a, **kw: None)
    monkeypatch.setattr(npu.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(npu.dist, "all_gather_object", lambda errors, error, **kw: errors.__setitem__(0, error))
    group = SimpleNamespace(cpu_group=None, rank_in_group=0, world_size=2)

    def construct(buffer_name="shared", checkpoint_layer_id=None, module=None, *, aligned=False):
        try:
            owner = npu.SharedUvaBuffer(
                (8, 32),
                torch.bfloat16,
                "cpu",
                group,
                buffer_name,
                module if module is not None else torch.nn.Module(),
                checkpoint_layer_id=checkpoint_layer_id,
                align_shared_engram=aligned,
            )
        except npu.HostUvaBufferCleanupError as exc:
            owners.append(weakref.ref(exc.host_buffer))
            raise
        owners.append(weakref.ref(owner))
        return owner

    yield construct, lib, names, real_shm
    lib.aclrtHostUnregister.return_value = 0
    for reference in owners:
        if (owner := reference()) is not None:
            owner.close()
    for name in names:
        try:
            shm = real_shm(name=name)
        except FileNotFoundError:
            continue
        shm.unlink()
        shm.close()


@pytest.mark.parametrize(("layer", "table", "rc"), [(1, "codes", 0), (14, "scales", 207001)])
def test_shared_engram_registration_events(shared_buffer_factory, monkeypatch, caplog, layer, table, rc):
    construct, lib, names, real_shm = shared_buffer_factory
    caplog.set_level(logging.INFO, logger=npu.logger.name)
    events = []
    clock = Mock(side_effect=[10.0, 11.25])
    monkeypatch.setattr(npu, "monotonic", clock)

    def log(fmt, *args):
        events.append(fmt % args)
        assert clock.call_count == (0 if len(events) == 1 else 2)

    def register(pointer, size, flags):
        assert len(events) == 1 and "registration start" in events[0]
        assert clock.call_count == 1
        return rc

    monkeypatch.setattr(npu.logger, "info", log)
    lib.aclrtHostRegisterV2.side_effect = register
    if rc:
        with pytest.raises(RuntimeError, match=f"rank 1: .*aclrtHostRegisterV2 failed: rc={rc}"):
            construct(f"_{table}_uva", layer)
        lib.aclrtHostGetDevicePointer.assert_not_called()
        lib.aclrtHostUnregister.assert_not_called()
    else:
        construct(f"_{table}_uva", layer).close()
        lib.aclrtHostUnregister.assert_called_once()
    key = f"rank=1 layer={layer} table={table} bytes=512 shm={names[0]}"
    assert events == [
        f"Shared Engram registration start {key}",
        f"Shared Engram registration end {key} elapsed=1.250000s rc={rc}",
    ]
    with pytest.raises(FileNotFoundError):
        real_shm(name=names[0])


def test_aligned_registration_reports_failed_range_and_unmaps(shared_buffer_factory, monkeypatch, caplog):
    construct, lib, names, real_shm = shared_buffer_factory
    caplog.set_level(logging.INFO, logger=npu.logger.name)
    events = []
    monkeypatch.setattr(npu.logger, "info", lambda fmt, *args: events.append(fmt % args))
    mapping = aligned_shm.AlignedSharedMapping
    close = Mock(side_effect=mapping.close)
    monkeypatch.setattr(mapping, "close", lambda self: close(self))
    lib.aclrtHostRegisterV2.return_value = 207001
    with pytest.raises(RuntimeError, match="rc=207001 size=2097152"):
        construct("_scales_uva", 14, aligned=True)
    pointer, size, _ = lib.aclrtHostRegisterV2.call_args.args
    assert size == 2 * 1024 * 1024 and pointer.value % size == 0
    reports = [event for event in events if "Shared Engram THP" in event]
    assert len(reports) == 2 and "before" in reports[0] and "after" in reports[1]
    assert all("rank=1 layer=14 table=scales bytes=512" in event and "coverage_pct=" in event for event in reports)
    lib.aclrtHostUnregister.assert_not_called()
    close.assert_called_once()
    with pytest.raises(FileNotFoundError):
        real_shm(name=names[0])


def test_failed_aligned_remap_releases_only_its_reservation(monkeypatch):
    base = 0x401000
    size = 2 * 1024 * 1024
    lib = Mock()
    lib.mmap.side_effect = [base, aligned_shm._MAP_FAILED]
    lib.munmap.return_value = 0
    monkeypatch.setattr(aligned_shm, "_libc", lambda: lib)
    with pytest.raises(OSError, match="Cannot map aligned Engram"):
        aligned_shm.AlignedSharedMapping(Mock(size=size, _fd=7), size)
    assert lib.mmap.call_args.args[0] == 0x600000
    assert lib.mmap.call_args.args[-2:] == (7, 0)
    lib.munmap.assert_called_once_with(base, size + aligned_shm.ALIGNMENT)


def test_pmd_coverage_excludes_aliases_and_distinguishes_missing_from_zero():
    # One unrelated alias followed by two contiguous VMAs in the registered range.
    lines = [
        "200000-400000 rw-s 00000000 00:01 1 /dev/shm/psm_1",
        "ShmemPmdMapped: 2048 kB",
        "600000-800000 rw-s 00000000 00:01 1 /dev/shm/psm_1",
        "ShmemPmdMapped: 0 kB",
        "800000-a00000 rw-s 00200000 00:01 1 /dev/shm/psm_1 (deleted)",
        "ShmemPmdMapped: 2048 kB",
    ]
    assert aligned_shm._pmd_kb(lines, 0x600000, 0x400000) == 2048
    assert aligned_shm._pmd_kb(lines, 0x600000, 0x200000) == 0
    assert aligned_shm._pmd_kb(lines[:-1], 0x600000, 0x400000) is None
    assert aligned_shm._pmd_kb(lines, 0x700000, 0x200000) is None


@pytest.mark.parametrize(("layer", "level"), [(None, logging.INFO), (14, logging.WARNING)])
def test_shared_registration_skips_disabled_diagnostics(shared_buffer_factory, monkeypatch, caplog, layer, level):
    construct, lib, _, _ = shared_buffer_factory
    caplog.set_level(level, logger=npu.logger.name)
    clock = Mock(side_effect=AssertionError("registration clock should only run for INFO diagnostics"))
    info = Mock()
    rank_lookup = Mock(return_value=0)
    monkeypatch.setattr(npu, "monotonic", clock)
    monkeypatch.setattr(npu.logger, "info", info)
    monkeypatch.setattr(npu.dist, "get_global_rank", rank_lookup)

    construct("_codes_uva", layer).close()

    clock.assert_not_called()
    info.assert_not_called()
    rank_lookup.assert_called_once_with(None, 0)  # Broadcast leader only.
    lib.aclrtHostRegisterV2.assert_called_once()
    lib.aclrtHostGetDevicePointer.assert_called_once()
    lib.aclrtHostUnregister.assert_called_once_with(lib.aclrtHostRegisterV2.call_args.args[0])


def test_completion_log_failure_releases_registered_range(shared_buffer_factory, monkeypatch, caplog):
    construct, lib, names, real_shm = shared_buffer_factory
    caplog.set_level(logging.INFO, logger=npu.logger.name)
    monkeypatch.setattr(npu.logger, "info", Mock(side_effect=[None, RuntimeError("log failed")]))
    with pytest.raises(RuntimeError, match="log failed"):
        construct("_codes_uva", 14)
    lib.aclrtHostGetDevicePointer.assert_not_called()
    lib.aclrtHostUnregister.assert_called_once()
    with pytest.raises(FileNotFoundError):
        real_shm(name=names[0])


def test_end_clock_failure_releases_registered_range(shared_buffer_factory, monkeypatch, caplog):
    construct, lib, names, real_shm = shared_buffer_factory
    caplog.set_level(logging.INFO, logger=npu.logger.name)
    monkeypatch.setattr(npu, "monotonic", Mock(side_effect=[10.0, OSError("end clock failed")]))

    with pytest.raises(RuntimeError, match="OSError: end clock failed"):
        construct("_codes_uva", 14)

    lib.aclrtHostRegisterV2.assert_called_once()
    lib.aclrtHostUnregister.assert_called_once_with(lib.aclrtHostRegisterV2.call_args.args[0])
    lib.aclrtHostGetDevicePointer.assert_not_called()
    with pytest.raises(FileNotFoundError):
        real_shm(name=names[0])


@pytest.mark.parametrize("reporter", ["clock", "logger"])
def test_failed_registration_preserves_cann_error_if_reporting_fails(
    shared_buffer_factory, monkeypatch, caplog, reporter
):
    construct, lib, names, real_shm = shared_buffer_factory
    caplog.set_level(logging.INFO, logger=npu.logger.name)
    lib.aclrtHostRegisterV2.return_value = 207001
    failure = OSError(f"end {reporter} failed")
    if reporter == "clock":
        monkeypatch.setattr(npu, "monotonic", Mock(side_effect=[10.0, failure]))
    else:
        monkeypatch.setattr(npu.logger, "info", Mock(side_effect=[None, failure]))

    with pytest.raises(RuntimeError, match=rf"rank 1: .*rc=207001.*end {reporter} failed"):
        construct("_scales_uva", 14)

    lib.aclrtHostGetDevicePointer.assert_not_called()
    lib.aclrtHostUnregister.assert_not_called()
    with pytest.raises(FileNotFoundError):
        real_shm(name=names[0])


@pytest.mark.parametrize("failure", ["register", "device_pointer", "peer"])
def test_failed_initialization_unlinks_shared_name(shared_buffer_factory, monkeypatch, failure):
    construct, lib, names, real_shm = shared_buffer_factory
    if failure == "register":
        lib.aclrtHostRegisterV2.return_value = 1
    elif failure == "device_pointer":
        lib.aclrtHostGetDevicePointer.side_effect = lambda *args: 1
    else:
        monkeypatch.setattr(
            npu.dist, "all_gather_object", lambda errors, error, **kw: errors.__setitem__(1, "peer failed")
        )
    failed_rank = 3 if failure == "peer" else 1
    with pytest.raises(RuntimeError, match=f"initialization failed: rank {failed_rank}:"):
        construct()
    with pytest.raises(FileNotFoundError):
        real_shm(name=names[0])
    assert lib.aclrtHostUnregister.call_count == int(failure != "register")


@pytest.mark.parametrize("aligned", [False, True])
def test_failed_unregister_retains_mapping_for_retry(shared_buffer_factory, aligned):
    construct, lib, names, real_shm = shared_buffer_factory
    lib.aclrtHostGetDevicePointer.side_effect = lambda *args: 1
    lib.aclrtHostUnregister.return_value = 1
    with pytest.raises(npu.HostUvaBufferCleanupError, match="cleanup failed") as caught:
        construct(aligned=aligned)
    owner = caught.value.host_buffer
    reference = weakref.ref(owner)
    del caught
    gc.collect()
    assert reference() is owner
    assert owner.pointer.value and owner.shm is not None
    if aligned:
        assert owner._aligned.address == owner.pointer.value
    with pytest.raises(FileNotFoundError):
        real_shm(name=names[0])
    lib.aclrtHostUnregister.return_value = 0
    owner.close()
    owner.close()
    assert owner.shm is None and not owner.pointer.value
    assert owner._aligned is None
    assert lib.aclrtHostUnregister.call_count == 2


def test_failed_name_publication_releases_shared_uva_once(shared_buffer_factory, monkeypatch):
    construct, lib, _, _ = shared_buffer_factory
    shm = Mock()
    monkeypatch.setattr(type(shm), "name", PropertyMock(side_effect=OSError("name unavailable")), raising=False)
    monkeypatch.setattr(npu.shared_memory, "SharedMemory", Mock(return_value=shm))

    with pytest.raises(RuntimeError, match="backing creation failed:.*name unavailable"):
        construct()

    shm.unlink.assert_called_once_with()
    shm.close.assert_called_once_with()
    lib.aclrtHostRegisterV2.assert_not_called()


@pytest.mark.parametrize("collective", ["broadcast_object_list", "all_gather_object", "barrier"])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_collective_failure_releases_shared_uva(shared_buffer_factory, monkeypatch, collective, error_type):
    construct, lib, names, real_shm = shared_buffer_factory
    failure = error_type(f"{collective} failed")
    monkeypatch.setattr(npu.dist, collective, Mock(side_effect=failure))
    module = torch.nn.Module()

    with pytest.raises(error_type) as caught:
        construct(module=module)

    assert caught.value is failure
    assert "shared_ptrs" not in dict(module.named_buffers())
    if collective == "broadcast_object_list":
        lib.aclrtHostRegisterV2.assert_not_called()
        lib.aclrtHostUnregister.assert_not_called()
    else:
        lib.aclrtHostUnregister.assert_called_once_with(lib.aclrtHostRegisterV2.call_args.args[0])
    with pytest.raises(FileNotFoundError):
        real_shm(name=names[0])


def test_collective_failure_with_failed_unregister_preserves_mapping(shared_buffer_factory, monkeypatch):
    construct, lib, names, real_shm = shared_buffer_factory
    lib.aclrtHostUnregister.side_effect = [1, 0]
    monkeypatch.setattr(npu.dist, "barrier", Mock(side_effect=RuntimeError("barrier failed")))

    with pytest.raises(npu.HostUvaBufferCleanupError, match="barrier failed.*cleanup failed") as caught:
        construct()

    owner = caught.value.host_buffer
    assert owner.pointer.value and owner.shm is not None
    with pytest.raises(FileNotFoundError):
        real_shm(name=names[0])

    owner.close()
    assert owner.shm is None
    assert lib.aclrtHostUnregister.call_count == 2
