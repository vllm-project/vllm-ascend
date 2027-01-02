/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cstdio>
#include <iostream>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>

extern "C" {

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <sys/types.h>
#include "acl/acl.h"

#ifdef VLLM_ASCEND_GUARD_DIRECT_KERNEL_SOC
extern "C" bool direct_kernel_soc_query_failed() noexcept;
#endif

// The fourth Python handle field is an opaque pointer to this state.
struct CaMemAllocation {
  aclrtDrvMemHandle physical = nullptr;
  bool mapped = false;
};

// Global references to Python callables
// NOTE: this is borrowed reference, so we don't need to DECREF them.
// This brings the limitation that the allocator needs to be singleton.
static PyObject* g_python_malloc_callback = nullptr;
static PyObject* g_python_free_callback = nullptr;


// ---------------------------------------------------------------------------
// Helper functions:

void ensure_context(unsigned long long device) {
  aclrtContext pctx;
  aclrtGetCurrentContext(&pctx);
  if (!pctx) {
    // Ensure device context.
    aclrtCreateContext(&pctx, device);
    aclrtSetCurrentContext(pctx);
  }
}

static void release_physical(CaMemAllocation* allocation) {
  if (allocation->physical == nullptr) {
    return;
  }
  aclError error_code = aclrtFreePhysical(allocation->physical);
  if (error_code != ACL_SUCCESS) {
    throw std::runtime_error("aclrtFreePhysical failed with acl error code: " +
                            std::to_string(error_code));
  }
  allocation->physical = nullptr;
}

void create_and_map(unsigned long long device, ssize_t size, void* d_mem,
                    CaMemAllocation* allocation) {
  if (allocation == nullptr) {
    throw std::invalid_argument("CaMem physical handle storage is null");
  }
  if (allocation->mapped) {
    throw std::runtime_error("CaMem allocation is already mapped");
  }
  ensure_context(device);
  // A failed map may also have failed to release the physical handle.
  release_physical(allocation);
  // Define memory allocation properties
  aclrtPhysicalMemProp prop = {};
  prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
  prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
  prop.memAttr = ACL_HBM_MEM_HUGE;
  prop.location.id = device;
  prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
  prop.reserve = 0;

  // Allocate memory using aclrtMallocPhysical
  aclrtDrvMemHandle physical = nullptr;
  aclError error_code = aclrtMallocPhysical(&physical, size, &prop, 0);
  if (error_code != 0) {
    if (error_code == ACL_ERROR_RT_MEMORY_ALLOCATION) {
      throw std::runtime_error("aclrtMallocPhysical failed with acl error code: " + 
                              std::to_string(error_code) + "(OOM: Out of Memory, allocation failed) " + 
                              __FILE__ + ":" + std::to_string(__LINE__));
    } else {
      throw std::runtime_error("aclrtMallocPhysical failed with acl error code: " +
                              std::to_string(error_code) + " " + __FILE__ + ":" + std::to_string(__LINE__));
    }
  }

  allocation->physical = physical;
  error_code = aclrtMapMem(d_mem, size, 0, physical, 0);
  if (error_code != 0) {
    if (aclrtFreePhysical(physical) == ACL_SUCCESS) {
      allocation->physical = nullptr;
    }
    throw std::runtime_error("aclrtMapMem failed with acl error code: " +
                            std::to_string(error_code) + " " + __FILE__ + ":" + std::to_string(__LINE__));
  }
  allocation->mapped = true;
}

void unmap_and_release(unsigned long long device, void* d_mem,
                       CaMemAllocation* allocation) {
  // A tensor freed while asleep only has a virtual address to release.
  if (allocation == nullptr || allocation->physical == nullptr) {
    return;
  }

  ensure_context(device);
  if (allocation->mapped) {
    aclError error_code = aclrtUnmapMem(d_mem);
    if (error_code != ACL_SUCCESS) {
      throw std::runtime_error("aclrtUnmapMem failed with acl error code: " +
                              std::to_string(error_code));
    }
    allocation->mapped = false;
  }
  release_physical(allocation);
}

PyObject* create_tuple_from_c_integers(unsigned long long a,
                                       unsigned long long b,
                                       unsigned long long c,
                                       unsigned long long d) {
  return Py_BuildValue("(KKKK)", a, b, c, d);
}

// ---------------------------------------------------------------------------
// Our exported C functions that call Python:

__attribute__ ((visibility("default"))) void* my_malloc(ssize_t size, int device, aclrtStream stream) {
  ensure_context(device);
  if (!g_python_malloc_callback) {
    throw std::runtime_error("my_malloc ERROR: g_python_malloc_callback not set." +
                            std::string(" ") + __FILE__ + ":" + std::to_string(__LINE__));
  }

  // first allocation, align the size, and reserve an address, and also allocate
  // a aclrtDrvMemHandle

  // Define memory allocation properties
  aclrtPhysicalMemProp prop = {};
  prop.handleType = ACL_MEM_HANDLE_TYPE_NONE ;
  prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
  prop.memAttr = ACL_HBM_MEM_HUGE;
  prop.location.id = device;
  prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
  prop.reserve = 0;

  // Check if the allocation is supported
  size_t granularity;
  aclError error_code = aclrtMemGetAllocationGranularity(&prop,
                                   ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM,
                                   &granularity);
  if (error_code != 0) {
    throw std::runtime_error("aclrtMemGetAllocationGranularity failed with acl error code: " +
                            std::to_string(error_code) + " " + __FILE__ + ":" + std::to_string(__LINE__));
  }
  size_t alignedSize = ((size + granularity - 1) / granularity) * granularity;
  std::unique_ptr<CaMemAllocation, decltype(&free)> allocation(
      static_cast<CaMemAllocation*>(malloc(sizeof(CaMemAllocation))), &free);
  if (!allocation) {
    return nullptr;
  }
  new (allocation.get()) CaMemAllocation{};

  void *d_mem;
  error_code = aclrtReserveMemAddress(&d_mem, alignedSize, 0, nullptr, 0);
  if (error_code != 0) {
    if (error_code == ACL_ERROR_RT_MEMORY_ALLOCATION) {
      throw std::runtime_error("aclrtReserveMemAddress failed with acl error code: " + 
                              std::to_string(error_code) + "(OOM: Out of Memory, allocation failed) " + 
                              __FILE__ + ":" + std::to_string(__LINE__));
    } else {
      throw std::runtime_error("aclrtReserveMemAddress failed with acl error code: " +
                              std::to_string(error_code) + " " + __FILE__ + ":" + std::to_string(__LINE__));
    }
  }

  auto release_reservation = [&allocation, device](void* address) {
    try {
      unmap_and_release(device, address, allocation.get());
    } catch (const std::exception& error) {
      std::fprintf(stderr, "CaMem allocation rollback: %s\n", error.what());
      if (allocation->mapped || allocation->physical != nullptr) {
        return;
      }
    }
    aclError error = aclrtReleaseMemAddress(address);
    if (error != ACL_SUCCESS) {
      std::fprintf(stderr, "CaMem allocation rollback: aclrtReleaseMemAddress failed (%d)\n", error);
    }
  };
  std::unique_ptr<void, decltype(release_reservation)> reservation(d_mem, release_reservation);

  // Publish the allocation to Python only after its physical mapping exists.
  create_and_map(device, alignedSize, d_mem, allocation.get());

  PyGILState_STATE gstate = PyGILState_Ensure();
  PyObject* arg_tuple = create_tuple_from_c_integers(
      device, alignedSize, reinterpret_cast<unsigned long long>(d_mem),
      reinterpret_cast<unsigned long long>(allocation.get()));
  PyObject* py_result = arg_tuple ? PyObject_CallOneArg(g_python_malloc_callback, arg_tuple) : nullptr;
  Py_XDECREF(arg_tuple);

  if (!py_result) {
    PyErr_WriteUnraisable(g_python_malloc_callback);
    PyGILState_Release(gstate);
    return nullptr;
  }
  Py_DECREF(py_result);
  PyGILState_Release(gstate);

  reservation.release();
  allocation.release();
  return d_mem;
}

__attribute__ ((visibility("default"))) void my_free(void* ptr, ssize_t size, int device, aclrtStream stream) {
  // get memory handle from the pointer
  if (!g_python_free_callback) {
    throw std::runtime_error("aclrtDrvMemHandle ERROR: g_python_malloc_callback not set." +
                            std::string(" ") + __FILE__ + ":" + std::to_string(__LINE__));
  }

  // Acquire GIL (not in stable ABI officially, but often works)
  PyGILState_STATE gstate = PyGILState_Ensure();

  PyObject* py_ptr =
      PyLong_FromUnsignedLongLong(reinterpret_cast<unsigned long long>(ptr));

  PyObject* py_result =
      PyObject_CallFunctionObjArgs(g_python_free_callback, py_ptr, NULL);

  if (!py_result || !PyTuple_Check(py_result) || PyTuple_Size(py_result) != 4) {
    PyErr_SetString(PyExc_TypeError, "Expected a tuple of size 4");
    return;
  }

  unsigned long long recv_device, recv_size;
  unsigned long long recv_d_mem, recv_allocation;
  // Unpack the tuple into four C integers
  if (!PyArg_ParseTuple(py_result, "KKKK", &recv_device, &recv_size,
                        &recv_d_mem, &recv_allocation)) {
    // PyArg_ParseTuple sets an error if it fails
    return;
  }

  PyGILState_Release(gstate);

  // recv_size == size
  // recv_device == device

  // Free memory

  void *d_mem = (void*)recv_d_mem;
  auto* allocation = reinterpret_cast<CaMemAllocation*>(recv_allocation);
  unmap_and_release(device, d_mem, allocation);

  // Release the VA and its bookkeeping only after physical cleanup succeeds.
  aclError error_code = aclrtReleaseMemAddress(d_mem);
  if (error_code != 0) {
    throw std::runtime_error("aclrtReleaseMemAddress failed with acl error code: " +
                            std::to_string(error_code) + " " + __FILE__ + ":" + std::to_string(__LINE__));
  }
  free(allocation);
}

// ---------------------------------------------------------------------------
// Python extension boilerplate:

// Python-exposed function: init_module(python_malloc, python_free)
static PyObject* py_init_module(PyObject* self, PyObject* args) {
  PyObject* malloc_callback = nullptr;
  PyObject* free_callback = nullptr;

  if (!PyArg_ParseTuple(args, "OO", &malloc_callback, &free_callback)) {
    return nullptr;
  }

  if (!PyCallable_Check(malloc_callback) || !PyCallable_Check(free_callback)) {
    PyErr_SetString(PyExc_TypeError, "Both arguments must be callables");
    return nullptr;
  }

  // Save the Python callables
  // This module does not handle GC of these objects, so they must be kept alive
  // outside of this module.
  g_python_malloc_callback = malloc_callback;
  g_python_free_callback = free_callback;

  Py_RETURN_NONE;
}

static PyObject* python_is_mapped(PyObject* self, PyObject* args) {
  unsigned long long recv_allocation;
  if (!PyArg_ParseTuple(args, "K", &recv_allocation)) {
    return nullptr;
  }
  const auto* allocation = reinterpret_cast<const CaMemAllocation*>(recv_allocation);
  if (allocation == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "CaMem physical handle storage is null");
    return nullptr;
  }
  return PyBool_FromLong(allocation->mapped);
}

static PyObject* python_unmap_and_release(PyObject* self, PyObject* args) {
  if (!args || !PyTuple_Check(args) || PyTuple_Size(args) != 4) {
    PyErr_SetString(PyExc_TypeError, "Expected a tuple of size 4");
    return nullptr;
  }

  unsigned long long recv_device, recv_size;
  unsigned long long recv_d_mem, recv_allocation;
  // Unpack the tuple into four C integers
  if (!PyArg_ParseTuple(args, "KKKK", &recv_device, &recv_size, &recv_d_mem,
                        &recv_allocation)) {
    // PyArg_ParseTuple sets an error if it fails
    return nullptr;
  }

  void *d_mem_ptr = (void*)recv_d_mem;
  auto* allocation = reinterpret_cast<CaMemAllocation*>(recv_allocation);

  try {
    unmap_and_release(recv_device, d_mem_ptr, allocation);
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
    return nullptr;
  }

  Py_RETURN_NONE;
}

static PyObject* python_create_and_map(PyObject* self, PyObject* args) {
  if (!args || !PyTuple_Check(args) || PyTuple_Size(args) != 4) {
    PyErr_SetString(PyExc_TypeError, "Expected a tuple of size 4");
    return nullptr;
  }

  unsigned long long recv_device, recv_size;
  unsigned long long recv_d_mem, recv_allocation;
  // Unpack the tuple into four C integers
  if (!PyArg_ParseTuple(args, "KKKK", &recv_device, &recv_size, &recv_d_mem,
                        &recv_allocation)) {
    // PyArg_ParseTuple sets an error if it fails
    return nullptr;
  }

  void *d_mem_ptr = (void*)recv_d_mem;
  auto* allocation = reinterpret_cast<CaMemAllocation*>(recv_allocation);

  try {
    create_and_map(recv_device, recv_size, d_mem_ptr, allocation);
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
    return nullptr;
  }

  Py_RETURN_NONE;
}

static PyMethodDef module_methods[] = {
    {"init_module", (PyCFunction)py_init_module, METH_VARARGS,
     "Initialize module with python_malloc and python_free callables."},
    {"python_create_and_map", (PyCFunction)python_create_and_map, METH_VARARGS,
     "Create and map memory on the device."},
    {"python_is_mapped", (PyCFunction)python_is_mapped, METH_VARARGS,
     "Check whether this allocation still has a device mapping."},
    {"python_unmap_and_release", (PyCFunction)python_unmap_and_release,
     METH_VARARGS, "Unmap and release memory on the device."},
    {NULL, NULL, 0, NULL}  // sentinel
};

static struct PyModuleDef camem_allocator_module = {
    PyModuleDef_HEAD_INIT, "camem_allocator",
    "CANN-mem-based allocator for NPUPluggableAllocator", -1, module_methods};

PyMODINIT_FUNC PyInit_vllm_ascend_C(void) {
#ifdef VLLM_ASCEND_GUARD_DIRECT_KERNEL_SOC
  if (direct_kernel_soc_query_failed()) {
    PyErr_SetString(PyExc_ImportError,
                    "aclrtGetSocName returned no SoC name while initializing "
                    "Ascend direct kernels. Check the CANN runtime and NPU device access.");
    return nullptr;
  }
#endif
  // Initialize the module
  PyObject* module = PyModule_Create(&camem_allocator_module);
  if (!module) {
    return NULL;
  }
  return module;
}
}  // extern "C"
