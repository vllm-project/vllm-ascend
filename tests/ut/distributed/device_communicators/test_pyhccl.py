import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.distributed.utils import StatelessProcessGroup

from tests.ut.base import TestBase
from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator
from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import hcclDataTypeEnum

_FP8_DTYPES = tuple(
    dtype
    for dtype in (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2fnuz", None),
        getattr(torch, "float8_e8m0fnu", None),
    )
    if dtype is not None
)


class MockHcclLib:
    pass


class MockUniqueId:
    pass


class TestPyHcclCommunicator(TestBase):
    @patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "1"})
    def test_world_size_1_return_early(self):
        comm = PyHcclCommunicator(
            group=StatelessProcessGroup(0, 1, None, None),
            device="npu:0",
        )
        self.assertTrue(comm.disabled)
        self.assertFalse(comm.available)

    @patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "2"})
    def test_load_hccl_fail(self):
        comm = PyHcclCommunicator(
            group=StatelessProcessGroup(0, 2, None, None), device="npu:0", library_path="/not/exist/path/libhccl.so"
        )
        self.assertTrue(comm.disabled)

    @patch("vllm_ascend.distributed.device_communicators.pyhccl_wrapper.HCCLLibrary", MockHcclLib)
    @patch("vllm_ascend.distributed.device_communicators.pyhccl_wrapper.hcclUniqueId", MockUniqueId)
    @patch("torch.npu.device")
    @patch("vllm_ascend.utils.current_stream", return_value=MagicMock(npu_stream=5678))
    def test_stateless_group(self, *_):
        group = StatelessProcessGroup(rank=3, world_size=4, store=None)

        comm = PyHcclCommunicator(group=group, device=3)

        self.assertEqual(comm.rank, 3)
        self.assertEqual(comm.world_size, 4)

    @patch.dict(os.environ, {"RANK": "1", "WORLD_SIZE": "2"})
    @patch("vllm_ascend.distributed.device_communicators.pyhccl_wrapper.HCCLLibrary", MockHcclLib)
    @patch("vllm_ascend.distributed.device_communicators.pyhccl_wrapper.hcclUniqueId", MockUniqueId)
    @patch("torch.distributed.is_initialized", return_value=True)
    @patch("torch.distributed.get_backend", return_value="nccl")
    @patch("torch.distributed.Backend.HCCL", "hccl", create=True)
    @patch("torch.distributed.get_rank", return_value=1)
    @patch("torch.distributed.get_world_size", return_value=2)
    @patch("torch.distributed.get_process_group_ranks", return_value=[0, 1])
    @patch("torch.distributed.broadcast")
    @patch("torch.npu.device")
    @patch("vllm_ascend.utils.current_stream", return_value=MagicMock(npu_stream=1234))
    def test_multi_gpu_pg_torch(
        self,
        *_,
    ):
        fake_pg = MagicMock()
        comm = PyHcclCommunicator(group=fake_pg, device="npu:1")

        self.assertEqual(comm.rank, 1)
        self.assertEqual(comm.world_size, 2)
        self.assertFalse(comm.available)
        self.assertTrue(comm.disabled)

    @patch("vllm_ascend.distributed.device_communicators.pyhccl.torch.npu.synchronize")
    @patch("vllm_ascend.distributed.device_communicators.pyhccl.torch.npu.device")
    def test_close_synchronizes_and_destroys_once(self, _mock_device, synchronize):
        comm = PyHcclCommunicator.__new__(PyHcclCommunicator)
        comm.available = True
        comm.disabled = False
        comm.device = "npu:0"
        comm.hccl = MagicMock()
        comm.comm = MagicMock()
        tensor = MagicMock(device=comm.device, dtype=torch.float32)
        tensor.data_ptr.return_value = 1
        tensor.numel.return_value = 1
        comm.broadcast(tensor, src=0, stream=MagicMock(npu_stream=1234))
        calls = MagicMock()
        calls.attach_mock(synchronize, "synchronize")
        calls.attach_mock(comm.hccl.hcclCommDestroy, "destroy")

        comm.close()
        comm.close()

        synchronize.assert_called_once_with(comm.device)
        comm.hccl.hcclCommDestroy.assert_called_once_with(comm.comm)
        self.assertEqual([call[0] for call in calls.mock_calls], ["synchronize", "destroy"])
        self.assertFalse(comm.available)
        for collective in (lambda: comm.broadcast(tensor, src=0), lambda: comm.all_reduce(tensor)):
            with self.assertRaisesRegex(RuntimeError, "closed"):
                collective()

    @patch.object(torch, "npu")
    def test_broadcast_generic_stream(self, npu):
        comm = PyHcclCommunicator.__new__(PyHcclCommunicator)
        comm.available = True
        comm.disabled = False
        comm.hccl = MagicMock()
        comm.comm = MagicMock()
        npu.Stream.return_value = SimpleNamespace(npu_stream=5678)

        for stream_id, device_index in ((0, 0), (7, 1)):
            with self.subTest(stream_id=stream_id, device_index=device_index):
                stream = torch.Stream(stream_id=stream_id, device_index=device_index, device_type=20)
                comm.device = f"npu:{device_index}"
                tensor = MagicMock(device=comm.device, dtype=torch.float32)
                tensor.data_ptr.return_value = 1
                tensor.numel.return_value = 1
                comm.broadcast(tensor, src=0, stream=stream)
                npu.Stream.assert_called_with(stream_id=stream_id, device_index=device_index, device_type=20)
                self.assertEqual(comm.hccl.hcclBroadcast.call_args.args[2], hcclDataTypeEnum.hcclFloat32)
                self.assertEqual(comm.hccl.hcclBroadcast.call_args.args[-1].value, 5678)

    @staticmethod
    def _make_cpu_communicator():
        comm = PyHcclCommunicator.__new__(PyHcclCommunicator)
        comm.available = True
        comm.disabled = False
        comm.device = torch.device("cpu")
        comm.hccl = MagicMock()
        comm.comm = MagicMock()
        return comm

    def test_broadcast_fp8_as_bytes(self):
        comm = self._make_cpu_communicator()
        stream = SimpleNamespace(npu_stream=1234)
        cases = [(dtype, (4, 8)) for dtype in _FP8_DTYPES]
        cases.append((torch.float8_e4m3fn, (0,)))
        for dtype, shape in cases:
            with self.subTest(dtype=dtype, shape=shape):
                tensor = torch.empty(shape, dtype=dtype, device=comm.device)
                original_ptr = tensor.data_ptr()
                numel = tensor.numel()
                comm.hccl.hcclBroadcast.reset_mock()
                comm.broadcast(tensor, src=0, stream=stream)

                self.assertEqual(tensor.dtype, dtype)
                self.assertEqual(tensor.data_ptr(), original_ptr)
                comm.hccl.hcclBroadcast.assert_called_once()
                args = comm.hccl.hcclBroadcast.call_args.args
                self.assertEqual(args[0].value, original_ptr or None)
                self.assertEqual(args[1], numel)
                self.assertEqual(args[2], hcclDataTypeEnum.hcclUint8)

    def test_all_reduce_rejects_fp8_before_calling_hccl(self):
        comm = self._make_cpu_communicator()
        stream = SimpleNamespace(npu_stream=1234)
        for dtype in _FP8_DTYPES:
            with self.subTest(dtype=dtype):
                tensor = torch.empty(1, dtype=dtype, device=comm.device)
                with self.assertRaisesRegex(ValueError, "Unsupported dtype"):
                    comm.all_reduce(tensor, stream=stream)
                comm.hccl.hcclAllReduce.assert_not_called()

    def test_broadcast_rejects_unsupported_byte_dtype(self):
        comm = self._make_cpu_communicator()
        tensor = torch.empty(1, dtype=torch.bool, device=comm.device)
        with self.assertRaisesRegex(ValueError, "Unsupported dtype"):
            comm.broadcast(tensor, src=0, stream=SimpleNamespace(npu_stream=1234))
        comm.hccl.hcclBroadcast.assert_not_called()

    def test_close_disabled_communicator(self):
        comm = PyHcclCommunicator(group=StatelessProcessGroup(0, 1, None, None), device="npu:0")
        comm.close()
        comm.close()
        self.assertTrue(comm.disabled)

    @patch("vllm_ascend.distributed.device_communicators.pyhccl.torch.npu.synchronize")
    @patch("vllm_ascend.distributed.device_communicators.pyhccl.torch.npu.device")
    def test_close_failure_propagates_without_retry(self, _mock_device, synchronize):
        for operation in ("synchronize", "destroy"):
            with self.subTest(operation=operation):
                synchronize.reset_mock(side_effect=True)
                comm = PyHcclCommunicator.__new__(PyHcclCommunicator)
                comm.available = True
                comm.device = "npu:0"
                comm.hccl = MagicMock()
                comm.comm = MagicMock()
                failing_call = synchronize if operation == "synchronize" else comm.hccl.hcclCommDestroy
                failing_call.side_effect = RuntimeError("close failed")

                with self.assertRaisesRegex(RuntimeError, "close failed"):
                    comm.close()
                comm.close()

                synchronize.assert_called_once_with(comm.device)
                if operation == "synchronize":
                    comm.hccl.hcclCommDestroy.assert_not_called()
                else:
                    comm.hccl.hcclCommDestroy.assert_called_once_with(comm.comm)
                self.assertFalse(comm.available)
