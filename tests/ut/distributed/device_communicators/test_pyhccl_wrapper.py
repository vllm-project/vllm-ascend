import struct
from unittest.mock import MagicMock, patch

import torch
from torch.distributed import ReduceOp

from tests.ut.base import TestBase
from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import (
    Function,
    HCCLLibrary,
    aclrtStream_t,
    buffer_type,
    hcclComm_t,
    hcclDataType_t,
    hcclDataTypeEnum,
    hcclRedOp_t,
    hcclRedOpTypeEnum,
    hcclResult_t,
    hcclUniqueId,
)


class TestHcclUniqueId(TestBase):
    def test_construct(self):
        uid = hcclUniqueId()
        uid.internal[0] = 12
        self.assertEqual(len(uid.internal), 4108)
        self.assertEqual(uid.internal[0], 12)


class TestHcclDataTypeEnum(TestBase):
    def test_torch_dtype_mapping(self):
        expected = {
            torch.int8: hcclDataTypeEnum.hcclInt8,
            torch.uint8: hcclDataTypeEnum.hcclUint8,
            torch.int32: hcclDataTypeEnum.hcclInt32,
            torch.int64: hcclDataTypeEnum.hcclInt64,
            torch.float16: hcclDataTypeEnum.hcclFloat16,
            torch.float32: hcclDataTypeEnum.hcclFloat32,
            torch.float64: hcclDataTypeEnum.hcclFloat64,
            torch.bfloat16: hcclDataTypeEnum.hcclBfloat16,
        }

        for torch_dtype, expected_enum in expected.items():
            with self.subTest(torch_dtype=torch_dtype):
                self.assertEqual(hcclDataTypeEnum.from_torch(torch_dtype), expected_enum)

    def test_unsupported_dtype_raises(self):
        with self.assertRaises(ValueError):
            hcclDataTypeEnum.from_torch(torch.complex64)


class TestHcclRedOpTypeEnum(TestBase):
    def test_torch_reduce_op_mapping(self):
        expected = {
            ReduceOp.SUM: hcclRedOpTypeEnum.hcclSum,
            ReduceOp.PRODUCT: hcclRedOpTypeEnum.hcclProd,
            ReduceOp.MAX: hcclRedOpTypeEnum.hcclMax,
            ReduceOp.MIN: hcclRedOpTypeEnum.hcclMin,
        }

        for torch_op, expected_enum in expected.items():
            with self.subTest(torch_op=torch_op):
                self.assertEqual(hcclRedOpTypeEnum.from_torch(torch_op), expected_enum)

    def test_unsupported_op_raises(self):
        unsupported_op = "NOT_EXIST"
        with self.assertRaises(ValueError):
            hcclRedOpTypeEnum.from_torch(unsupported_op)


class TestFunction(TestBase):
    def test_construct_with_valid_args(self):
        func = Function(name="foo", restype=int, argtypes=[int, str, float])
        self.assertEqual(func.name, "foo")
        self.assertIs(func.restype, int)
        self.assertEqual(func.argtypes, [int, str, float])


class TestHCLLLibrary(TestBase):
    def test_init_with_nonexistent_so(self):
        fake_path = "/definitely/not/exist/libhccl.so"
        with self.assertRaises(OSError):
            HCCLLibrary(fake_path)

    def test_comm_buffer_config(self):
        lib = HCCLLibrary.__new__(HCCLLibrary)
        lib.lib = MagicMock()
        default = MagicMock(return_value=0)
        lib._funcs = {"HcclCommInitRootInfo": default}
        init = lib.lib.HcclCommInitRootInfoConfig
        init.return_value = 0
        lib.lib.HcclGetCommConfigCapability.return_value = 12
        lib.hcclCommInitRank(2, hcclUniqueId(), 0, buffer_mib=8)
        config = init.call_args.args[3]
        self.assertEqual(struct.unpack_from("@NIIQII", config), (300, 0xF0F0F0F0, 5, 0, 8, 0xFFFFFFFF))
        default.assert_not_called()

        del lib.lib.HcclCommInitRootInfoConfig
        lib.hcclCommInitRank(2, hcclUniqueId(), 0, buffer_mib=8)
        default.assert_called_once()

    def test_hccl_check(self):
        lib = HCCLLibrary.__new__(HCCLLibrary)
        mock_fn = MagicMock()
        mock_fn.return_value = "fake error"
        lib.hcclGetErrorString = mock_fn
        result = hcclResult_t(123)
        with self.assertRaises(RuntimeError) as cm:
            lib.HCCL_CHECK(result)

        self.assertEqual(str(cm.exception), "HCCL error: fake error")

    @patch.object(HCCLLibrary, "HCCL_CHECK")
    def test_lib_entry_points_forward_args_and_check_status(self, mock_hccl_check):
        """Each wrapper calls its native symbol with the given args and checks the status with HCCL_CHECK.

        Forwarded-argument fidelity is the contract here: these ctypes shims
        exist to translate Python calls into the raw HCCL ABI.
        """
        comm = hcclComm_t()
        stream = aclrtStream_t()
        # (wrapper method, native symbol, args, forwarded-args assertion, result assertion)
        cases = [
            (
                "hcclGetUniqueId",
                "HcclGetRootInfo",
                (),
                # The wrapper passes ctypes.byref(unique_id), an opaque
                # pointer argument — only the call itself is assertable.
                lambda native: native.assert_called_once(),
                lambda result: self.assertIsInstance(result, hcclUniqueId),
            ),
            (
                "hcclCommInitRank",
                "HcclCommInitRootInfo",
                (4, hcclUniqueId(), 1),
                lambda native: native.assert_called_once(),
                lambda result: self.assertIsInstance(result, hcclComm_t),
            ),
            (
                "hcclAllReduce",
                "HcclAllReduce",
                (buffer_type(), buffer_type(), 10, hcclDataType_t(1), hcclRedOp_t(0), comm, stream),
                None,
                # hcclAllReduce returns None; the status goes through HCCL_CHECK.
                lambda result: self.assertIsNone(result),
            ),
            (
                "hcclBroadcast",
                "HcclBroadcast",
                (buffer_type(), 10, 1, 0, comm, stream),
                None,
                # hcclBroadcast returns None; the status goes through HCCL_CHECK.
                lambda result: self.assertIsNone(result),
            ),
            (
                "hcclCommDestroy",
                "HcclCommDestroy",
                (comm,),
                lambda native: native.assert_called_once_with(comm),
                # hcclCommDestroy returns None; the status goes through HCCL_CHECK.
                lambda result: self.assertIsNone(result),
            ),
        ]
        for method, symbol, args, check_args, check_result in cases:
            with self.subTest(symbol=symbol):
                lib = HCCLLibrary.__new__(HCCLLibrary)
                native = MagicMock(return_value=0)
                lib._funcs = {symbol: native}

                result = getattr(lib, method)(*args)

                if check_args is None:
                    native.assert_called_once_with(*args)
                else:
                    check_args(native)
                check_result(result)
                mock_hccl_check.assert_called_with(0)
