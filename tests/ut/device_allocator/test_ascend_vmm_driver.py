# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

import ctypes
import unittest
from unittest.mock import ANY, Mock, call, patch

from vllm_ascend.device_allocator import vmm_driver as vmm


class TestAscendVmmDriver(unittest.TestCase):
    def setUp(self):
        self.lib = Mock()
        with patch.object(vmm.AscendVmmDriver, "_load_library", return_value=self.lib):
            self.driver = vmm.AscendVmmDriver()
        for fn in self.driver._fns.values():
            fn.return_value = 0

    def test_abi_and_properties(self):
        self.assertEqual(ctypes.sizeof(vmm.AclrtPhysicalMemProp), 32)
        self.assertEqual(vmm.AclrtPhysicalMemProp.reserve.offset, 24)
        self.assertEqual(self.driver.dlpack_device_type, 12)

        def granularity(prop, option, out):
            # Read the ABI as five words, independently of the Python field names.
            self.assertEqual(ctypes.cast(prop, ctypes.POINTER(ctypes.c_uint32))[:5], [0, 0, 4, 7, 1])
            self.assertEqual(option, 0)
            ctypes.cast(out, ctypes.POINTER(ctypes.c_size_t))[0] = 2 << 20
            return 0

        self.lib.aclrtMemGetAllocationGranularity.side_effect = granularity
        self.assertEqual(self.driver.granularity(7), 2 << 20)

    def test_reservation_and_cleanup(self):
        def reserve(ptr, size, alignment, expected, flags):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0] = 1 << 42
            return 0

        self.lib.aclrtReserveMemAddress.side_effect = reserve
        size = 144 << 30
        ptr = self.driver.reserve(size)
        self.assertEqual(ptr, 1 << 42)
        self.lib.aclrtReserveMemAddress.assert_called_once_with(ANY, size, 0, None, 0)
        with self.assertRaisesRegex(ValueError, "export"):
            self.driver.create(4096, 0, 1)
        self.lib.reset_mock()
        self.driver.set_access(ptr, size, 0)
        self.driver.unmap(ptr, size)
        self.driver.free_reserved(ptr, size)
        self.assertEqual(self.lib.mock_calls, [call.aclrtUnmapMem(ptr), call.aclrtReleaseMemAddress(ptr)])

    def test_reservation_failure_reports_size_and_acl_error(self):
        self.lib.aclrtReserveMemAddress.return_value = 207001
        self.lib.aclGetRecentErrMsg.return_value = b"allocation failed"
        with self.assertRaisesRegex(RuntimeError, r"144\.00 GiB.*single-reservation limit.*207001: allocation failed"):
            self.driver.reserve(144 << 30)
        self.lib.aclrtReleaseMemAddress.assert_not_called()

    def test_probe_unwinds_after_second_map_failure(self):
        self.lib.aclrtMapMem.side_effect = [0, 207001]
        self.lib.aclGetRecentErrMsg.return_value = b"map failed"
        with (
            patch.object(vmm, "HAS_TRITON", True),
            patch.object(vmm, "get_current_hardware_profile"),
            patch.object(self.driver, "granularity", return_value=16),
            patch.object(self.driver, "reserve", return_value=1024),
            patch.object(self.driver, "create", side_effect=[1, 2]),
        ):
            self.assertIn("207001: map failed", self.driver.unusable_runtime_reason(0))
        self.assertEqual(self.lib.aclrtMapMem.call_args_list, [call(1024, 16, 0, 1, 0), call(1040, 32, 0, 2, 0)])
        self.assertEqual(self.lib.aclrtFreePhysical.call_args_list, [call(2), call(1)])
        self.lib.aclrtUnmapMem.assert_called_once_with(1024)
        self.lib.aclrtReleaseMemAddress.assert_called_once_with(1024)
