import sys
import types
import unittest
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import (
    mooncake_host_pool as host_pool_module,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.mooncake_host_pool import (
    HostMemoryRegion,
    HostPoolTopology,
    MooncakeHostPool,
)

_shared_segment_stub: Any = types.ModuleType("mooncake.shared_segment")
_shared_segment_stub.create_shared_segment = MagicMock()
_shared_segment_stub.shared_segment_supported = MagicMock(return_value=True)
sys.modules.setdefault("mooncake.shared_segment", _shared_segment_stub)


class _TensorOwnedSegment:
    """Model the VMM view's ownership without a fictitious close/release API."""

    def __init__(self, failure: str | None) -> None:
        self.failure = failure

    def tensors(self, name: str) -> list[torch.Tensor]:
        if self.failure == "tensor":
            raise RuntimeError("tensor construction failed")
        dtype = torch.float32 if self.failure == "constructor" else torch.int8
        tensor = torch.arange(128, dtype=dtype)
        # Mooncake's VMM binding retains its SharedSegment on this root tensor.
        vars(tensor)["_mooncake_segment"] = self
        return [tensor]


@contextmanager
def _tracked_segment_factory(
    failure: str | None = None,
) -> Iterator[tuple[MagicMock, list[weakref.ReferenceType[_TensorOwnedSegment]]]]:
    released = MagicMock()
    segments: list[weakref.ReferenceType[_TensorOwnedSegment]] = []

    def create_segment(*args: Any, **kwargs: Any) -> _TensorOwnedSegment:
        segment = _TensorOwnedSegment(failure)
        segments.append(weakref.ref(segment))
        weakref.finalize(segment, released)
        return segment

    device = SimpleNamespace(type="cpu" if failure == "device" else "npu")
    with (
        patch.object(_shared_segment_stub, "create_shared_segment", side_effect=create_segment),
        patch.object(torch.Tensor, "device", new=property(lambda tensor: device)),
    ):
        yield released, segments


class TestMooncakeHostPool(unittest.TestCase):
    def test_allocates_aligned_views_from_one_region(self):
        raw = torch.empty(256, dtype=torch.int8)
        pool = MooncakeHostPool(
            HostMemoryRegion(raw),
            HostPoolTopology(tp_rank=0, tp_size=1),
        )

        first, second = pool.allocate_tensors([17, 23], alignment=32)

        self.assertEqual(first.numel(), 17)
        self.assertEqual(second.numel(), 23)
        self.assertEqual(first.data_ptr() % 32, 0)
        self.assertEqual(second.data_ptr() % 32, 0)
        self.assertGreaterEqual(second.data_ptr(), first.data_ptr() + first.numel())
        self.assertEqual(first.untyped_storage().data_ptr(), raw.untyped_storage().data_ptr())
        self.assertEqual(second.untyped_storage().data_ptr(), raw.untyped_storage().data_ptr())

    def test_exhausted_pool_is_rejected(self):
        pool = MooncakeHostPool(
            HostMemoryRegion(torch.empty(32, dtype=torch.int8)),
            HostPoolTopology(tp_rank=0, tp_size=1),
        )

        with self.assertRaisesRegex(MemoryError, "exhausted"):
            pool.allocate_tensors([64], alignment=16)

    def test_region_preserves_requested_capacity_after_alignment(self):
        requested_size = 32
        alignment = 16
        raw = MagicMock()
        raw.reshape.return_value = raw
        raw.data_ptr.return_value = 0x1001
        aligned = MagicMock()
        aligned.device = SimpleNamespace(type="npu")
        aligned.numel.return_value = requested_size
        raw.narrow.return_value = aligned
        segment = MagicMock()
        segment.tensors.return_value = [raw]

        with (
            patch.object(
                host_pool_module,
                "_select_shared_segment_mode",
                return_value=(False, False),
            ),
            patch.object(
                _shared_segment_stub,
                "create_shared_segment",
                return_value=segment,
            ) as create_segment,
        ):
            region = host_pool_module.allocate_mooncake_host_region(
                size_bytes=requested_size,
                alignment=alignment,
                topology=HostPoolTopology(
                    tp_rank=0,
                    tp_size=1,
                    device_id=7,
                ),
            )

        self.assertFalse(create_segment.call_args.kwargs["mmap"])
        self.assertFalse(create_segment.call_args.kwargs["host_register"])
        self.assertEqual(create_segment.call_args.kwargs["device_id"], 7)
        self.assertIn("comm_group", create_segment.call_args.kwargs)
        self.assertNotIn("tp_group", create_segment.call_args.kwargs)
        block = create_segment.call_args.kwargs["blocks"]["pool"]
        self.assertEqual(block["shape"], (1 << 30,))
        raw.narrow.assert_called_once_with(0, alignment - 1, requested_size)
        self.assertIs(region.tensor, aligned)
        self.assertEqual(region.tensor.numel(), requested_size)

    def test_vmm_reservation_size_covers_padding_and_heap_alignment(self):
        # Include the reported failure and both sides of the 1 GiB boundary
        # after adding the 15 bytes needed for a 16-byte-aligned tensor view.
        cases = (
            (0x4FFA00000, 0x500000000),
            ((1 << 30) - 15, 1 << 30),
            ((1 << 30) - 14, 2 << 30),
            (1 << 30, 2 << 30),
        )
        for requested_size, expected_allocation in cases:
            with self.subTest(size=requested_size):
                raw = MagicMock()
                raw.reshape.return_value = raw
                raw.data_ptr.return_value = 0x1001
                aligned = MagicMock()
                aligned.device = SimpleNamespace(type="npu")
                raw.narrow.return_value = aligned
                segment = MagicMock()
                segment.tensors.return_value = [raw]
                with patch.object(
                    _shared_segment_stub,
                    "create_shared_segment",
                    return_value=segment,
                ) as create_segment:
                    region = host_pool_module.allocate_mooncake_host_region(
                        size_bytes=requested_size,
                        alignment=16,
                        topology=HostPoolTopology(tp_rank=0, tp_size=1),
                    )

                block = create_segment.call_args.kwargs["blocks"]["pool"]
                self.assertEqual(block["shape"], (expected_allocation,))
                raw.narrow.assert_called_once_with(0, 15, requested_size)
                self.assertIs(region.tensor, aligned)

    def test_selects_vmm_without_host_registration(self):
        with patch.object(
            _shared_segment_stub,
            "shared_segment_supported",
            return_value=True,
        ) as supported:
            self.assertEqual(host_pool_module._select_shared_segment_mode(), (False, False))

        supported.assert_called_once_with(mmap=False, host_register=False)

    def test_no_supported_mode_raises(self):
        with (
            patch.object(
                _shared_segment_stub,
                "shared_segment_supported",
                return_value=False,
            ),
            self.assertRaisesRegex(
                RuntimeError,
                "requires Ascend VMM support",
            ),
        ):
            host_pool_module._select_shared_segment_mode()

    def test_factory_mapping_follows_pool_and_tensor_owners(self):
        for retain_view in (False, True):
            with self.subTest(retain_view=retain_view), _tracked_segment_factory() as (released, segments):
                pool = MooncakeHostPool.allocate(
                    size_bytes=32,
                    alignment=16,
                    topology=HostPoolTopology(tp_rank=0, tp_size=1),
                )
                view = pool.allocate_tensors([8], alignment=8)[0] if retain_view else None

                pool.close()
                pool.close()
                self.assertIsNone(pool.region.handle)
                released.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    pool.allocate_tensors([1], alignment=1)

                # The closed pool still owns its root view. Manager.close()
                # drops the allocator; any borrowed views must stay usable.
                del pool
                if view is not None:
                    released.assert_not_called()
                    self.assertEqual(view.tolist(), list(range(8)))
                view = None

                self.assertIsNone(segments[0]())
                released.assert_called_once_with()

    def test_factory_failures_drop_the_segment(self):
        for failure in ("tensor", "device", "constructor"):
            with self.subTest(failure=failure), _tracked_segment_factory(failure) as (released, segments):
                error_type = TypeError if failure == "constructor" else RuntimeError
                message = {
                    "tensor": "tensor construction failed",
                    "device": "did not expose an NPU tensor",
                    "constructor": "int8 byte tensor",
                }[failure]
                with self.assertRaisesRegex(error_type, message):
                    MooncakeHostPool.allocate(
                        size_bytes=32,
                        alignment=16,
                        topology=HostPoolTopology(tp_rank=0, tp_size=1),
                    )

                self.assertIsNone(segments[0]())
                released.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
