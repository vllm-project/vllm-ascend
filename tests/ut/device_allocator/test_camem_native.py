# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Exercise the actual C++ allocator with a fault-injectable host ACL shim.

This verifies native restore and teardown, not NPU graph correctness.
Run independently with --confcutdir=tests/ut/device_allocator if no Torch exists.
"""

import pathlib
import shutil
import subprocess
import sys
import sysconfig

import pytest

FAKE_ACL = r"""
#pragma once
typedef int aclError;
typedef void* aclrtContext;
typedef void* aclrtStream;
typedef void* aclrtDrvMemHandle;
struct aclrtPhysicalMemProp {
  int handleType, allocationType, memAttr;
  struct { int id, type; } location;
  int reserve;
};
enum { ACL_SUCCESS=0, ACL_MEM_HANDLE_TYPE_NONE=0,
       ACL_MEM_ALLOCATION_TYPE_PINNED=0, ACL_HBM_MEM_HUGE=0,
       ACL_MEM_LOCATION_TYPE_DEVICE=0, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM=0,
       ACL_ERROR_RT_MEMORY_ALLOCATION=100 };
static int fake_allocated=0, fake_mapped=0, fake_reserved=0;
static int fake_fail_alloc=0, fake_fail_map=0;
void fake_fail(int op) {
  if(op==1) fake_fail_alloc=1;
  if(op==2) fake_fail_map=1;
}
int fake_balance(int kind) {
  return kind==1 ? fake_allocated : kind==2 ? fake_mapped : fake_reserved;
}
aclError aclrtGetCurrentContext(aclrtContext* p) { *p=(void*)1; return 0; }
aclError aclrtCreateContext(aclrtContext* p, int d) { *p=(void*)1; return 0; }
aclError aclrtSetCurrentContext(aclrtContext p) { return 0; }
aclError aclrtMemGetAllocationGranularity(aclrtPhysicalMemProp*, int, size_t* n) {
  *n=4096; return 0;
}
aclError aclrtReserveMemAddress(void** p, size_t n, size_t, void*, int) {
  *p=malloc(n); ++fake_reserved; return 0;
}
aclError aclrtReleaseMemAddress(void* p) {
  free(p); --fake_reserved; return 0;
}
aclError aclrtMallocPhysical(aclrtDrvMemHandle* p, size_t, aclrtPhysicalMemProp*, int) {
  if(fake_fail_alloc) { fake_fail_alloc=0; return 100; }
  *p=malloc(1); ++fake_allocated; return 0;
}
aclError aclrtMapMem(void*, size_t, size_t, aclrtDrvMemHandle, int) {
  if(fake_fail_map) { fake_fail_map=0; return 101; }
  ++fake_mapped; return 0;
}
aclError aclrtUnmapMem(void*) {
  if(fake_mapped<=0) return 104;
  --fake_mapped; return 0;
}
aclError aclrtFreePhysical(aclrtDrvMemHandle p) {
  free(p); --fake_allocated; return 0;
}
"""


@pytest.fixture(scope="module")
def native_extension(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler or sys.platform != "linux":
        pytest.skip("native allocator shim needs Linux and g++")
    assert compiler is not None
    build = tmp_path_factory.mktemp("camem-native")
    (build / "acl").mkdir()
    (build / "acl/acl.h").write_text(FAKE_ACL)
    source = pathlib.Path(__file__).resolve().parents[3] / "csrc/camem_allocator.cpp"
    extension = build / ("vllm_ascend_C" + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-pthread",
            "-I" + str(build),
            "-I" + sysconfig.get_path("include"),
            str(source),
            "-o",
            str(extension),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return extension


# The fake ACL symbols must be isolated from any real torch-npu runtime already
# loaded by other tests in the parent pytest process.
NATIVE_CHILD = r"""
import ctypes, importlib.util, sys
extension, case = sys.argv[1:]
spec = importlib.util.spec_from_file_location("vllm_ascend_C", extension)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
lib = ctypes.PyDLL(extension)
lib.my_malloc.argtypes = [ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
lib.my_malloc.restype = ctypes.c_void_p
lib.my_free.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
lib.my_free.restype = None
allocations = {}
def remember(handle):
    allocations[handle[2]] = handle
def lookup(ptr):
    return allocations.pop(ptr)
module.init_module(remember, lookup)
if case.startswith("repeat-"):
    ptr = lib.my_malloc(100, 0, None)
    handle = allocations[ptr]
    assert handle[:3] == (0, 4096, ptr)
    for _ in range(3):
        module.python_unmap_and_release(*handle)
        module.python_unmap_and_release(*handle)
        assert [lib.fake_balance(i) for i in (1, 2)] == [0, 0]
        module.python_create_and_map(*handle)
        assert [lib.fake_balance(i) for i in (1, 2)] == [1, 1]
    if case == "repeat-asleep":
        module.python_unmap_and_release(*handle)
    lib.my_free(ptr, 100, 0, None)
    assert not allocations
    assert [lib.fake_balance(i) for i in (1, 2, 3)] == [0, 0, 0]
else:
    ptr = lib.my_malloc(100, 0, None)
    handle = allocations[ptr]
    module.python_unmap_and_release(*handle)
    lib.fake_fail(int(case.split("-")[1]))
    try:
        module.python_create_and_map(*handle)
    except RuntimeError as error:
        assert "aclrtMallocPhysical" in str(error) or "aclrtMapMem" in str(error)
    else:
        raise AssertionError("restore error was not propagated")
    assert [lib.fake_balance(i) for i in (1, 2)] == [0, 0]
    lib.my_free(ptr, 100, 0, None)
    assert not allocations and lib.fake_balance(3) == 0
print("native isolated case passed: " + case, flush=True)
"""


def _run_native_child(native_extension, case):
    result = subprocess.run(
        [sys.executable, "-c", NATIVE_CHILD, str(native_extension), case],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "native isolated case passed: " + case in result.stdout


@pytest.mark.parametrize("asleep", [False, True])
def test_free_after_repeated_sleep_wake(native_extension, asleep):
    _run_native_child(native_extension, "repeat-asleep" if asleep else "repeat-awake")


@pytest.mark.parametrize("operation", [1, 2])
def test_failed_restore_propagates_and_allows_teardown(native_extension, operation):
    _run_native_child(native_extension, f"restore-{operation}")
