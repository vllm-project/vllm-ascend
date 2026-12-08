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
static int fake_allocated=0, fake_mapped=0, fake_reserved=0, fake_host_allocated=0;
static int fake_fail_alloc=0, fake_fail_map=0, fake_fail_unmap=0, fake_fail_host=0;
void fake_fail(int op) {
  if(op==1) fake_fail_alloc=1;
  if(op==2) fake_fail_map=1;
  if(op==3) fake_fail_unmap=1;
  if(op==4) fake_fail_host=1;
}
int fake_balance(int kind) {
  return kind==1 ? fake_allocated : kind==2 ? fake_mapped : kind==3 ? fake_reserved : fake_host_allocated;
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
  if(fake_fail_unmap) { fake_fail_unmap=0; return 103; }
  if(fake_mapped<=0) return 104;
  --fake_mapped; return 0;
}
aclError aclrtFreePhysical(aclrtDrvMemHandle p) {
  free(p); --fake_allocated; return 0;
}
static void* fake_host_malloc(size_t size) {
  if(fake_fail_host) { fake_fail_host=0; return nullptr; }
  void* ptr=malloc(size);
  if(ptr) ++fake_host_allocated;
  return ptr;
}
static void fake_host_free(void* ptr) {
  if(ptr) --fake_host_allocated;
  free(ptr);
}
#define malloc fake_host_malloc
#define free fake_host_free
"""

CHECKED_MALLOC = r"""
#include <Python.h>
#include <exception>
#include <sys/types.h>

extern "C" void* my_malloc(ssize_t size, int device, void* stream);
extern "C" void* checked_malloc(ssize_t size, int device, void* stream) {
  try {
    return my_malloc(size, device, stream);
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
    return nullptr;
  }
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
    probe = build / "checked_malloc.cpp"
    probe.write_text(CHECKED_MALLOC)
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
            str(probe),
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
lib.checked_malloc.argtypes = lib.my_malloc.argtypes
lib.checked_malloc.restype = lib.my_malloc.restype
lib.my_free.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
lib.my_free.restype = None
allocations = {}
def remember(handle):
    if case == "malloc-callback":
        raise RuntimeError("allocation callback failed")
    allocations[handle[2]] = handle
def lookup(ptr):
    return allocations.pop(ptr)
if case != "malloc-uninitialized":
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
elif case == "host-storage":
    lib.fake_fail(4)
    assert lib.my_malloc(100, 0, None) is None
    assert not allocations and [lib.fake_balance(i) for i in (1, 2, 3)] == [0, 0, 0]
elif case == "null-handle":
    ptr = lib.my_malloc(100, 0, None)
    handle = allocations[ptr]
    module.python_unmap_and_release(*handle)
    try:
        module.python_create_and_map(*handle[:3], 0)
    except RuntimeError as error:
        assert "physical handle storage is null" in str(error)
    else:
        raise AssertionError("null handle storage was accepted")
    assert [lib.fake_balance(i) for i in (1, 2, 3)] == [0, 0, 1]
    lib.my_free(ptr, 100, 0, None)
    assert not allocations and lib.fake_balance(3) == 0
elif case == "unmap":
    ptr = lib.my_malloc(100, 0, None)
    handle = allocations[ptr]
    lib.fake_fail(3)
    try:
        module.python_unmap_and_release(*handle)
    except RuntimeError as error:
        assert "aclrtUnmapMem" in str(error)
    else:
        raise AssertionError("unmap error was not propagated")
    assert [lib.fake_balance(i) for i in (1, 2, 3)] == [1, 1, 1]
    module.python_unmap_and_release(*handle)
    lib.my_free(ptr, 100, 0, None)
    assert not allocations and [lib.fake_balance(i) for i in (1, 2, 3)] == [0, 0, 0]
elif case.startswith("malloc-"):
    if case == "malloc-callback":
        assert lib.checked_malloc(100, 0, None) is None
    else:
        failure = {
            "malloc-uninitialized": (0, "g_python_malloc_callback not set"),
            "malloc-physical": (1, "aclrtMallocPhysical"),
            "malloc-map": (2, "aclrtMapMem"),
        }
        operation, message = failure[case]
        lib.fake_fail(operation)
        try:
            lib.checked_malloc(100, 0, None)
        except RuntimeError as error:
            assert message in str(error), error
        else:
            raise AssertionError("malloc error was not propagated")
    assert not allocations
    assert [lib.fake_balance(i) for i in (1, 2, 3, 4)] == [0, 0, 0, 0]
    def remember_retry(handle):
        allocations[handle[2]] = handle
    module.init_module(remember_retry, lookup)
    ptr = lib.checked_malloc(100, 0, None)
    assert ptr in allocations
    lib.my_free(ptr, 100, 0, None)
    assert not allocations
    assert [lib.fake_balance(i) for i in (1, 2, 3, 4)] == [0, 0, 0, 0]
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
    module.python_create_and_map(*handle)
    assert [lib.fake_balance(i) for i in (1, 2)] == [1, 1]
    lib.my_free(ptr, 100, 0, None)
    assert not allocations and [lib.fake_balance(i) for i in (1, 2, 3)] == [0, 0, 0]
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
def test_failed_restore_propagates_and_can_retry(native_extension, operation):
    _run_native_child(native_extension, f"restore-{operation}")


@pytest.mark.parametrize("case", ["host-storage", "null-handle", "unmap"])
def test_fails_safely_with_no_handle_storage_or_unmap_error(native_extension, case):
    _run_native_child(native_extension, case)


@pytest.mark.parametrize("case", ["malloc-uninitialized", "malloc-physical", "malloc-map", "malloc-callback"])
def test_failed_malloc_releases_resources_and_can_retry(native_extension, case):
    _run_native_child(native_extension, case)
