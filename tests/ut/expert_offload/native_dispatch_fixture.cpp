// SPDX-License-Identifier: Apache-2.0
// Test-only native task: proves dispatch proceeds while Python holds its GIL.
#include <pybind11/pybind11.h>
#include <atomic>
#include <chrono>
#include <dlfcn.h>
#include "kt_dispatch_api.h"
namespace py = pybind11;
struct Task {
  std::atomic<unsigned> executed{0};
  const int32_t* rows = nullptr;
  int topk = 0;
  const int32_t* ids = nullptr;
  const float *weights = nullptr, *inputs = nullptr;
  float* output = nullptr;
};
static void entry(void* arg) {
  auto* task = static_cast<Task*>(arg);
  // A scalar expert with weight (ID + 1) makes stale inputs and duplicate
  // routes visible in the merged output, including while Python holds the GIL.
  if (task->rows) for (int r = 0; r < *task->rows; ++r) {
    float sum = 0;
    for (int k = 0; k < task->topk; ++k) {
      const int i = r * task->topk + k;
      if (task->ids[i] >= 0) sum += (task->ids[i] + 1) * task->weights[i] * task->inputs[r];
    }
    task->output[r] = sum;
  }
  task->executed.fetch_add(1, std::memory_order_release);
}
PYBIND11_MODULE(_native_dispatch_fixture, m) {
  m.def("task", [] {
    auto* task = new Task;
    return py::capsule(task, [](void* p) { delete static_cast<Task*>(p); });
  });
  m.def("address", [](py::capsule task) { return reinterpret_cast<uintptr_t>(task.get_pointer()); });
  m.def("set_scalar_experts", [](py::capsule owner, uintptr_t rows, int topk, uintptr_t ids,
                                 uintptr_t weights, uintptr_t inputs, uintptr_t output) {
    auto* t = static_cast<Task*>(owner.get_pointer());
    t->rows = reinterpret_cast<const int32_t*>(rows); t->topk = topk;
    t->ids = reinterpret_cast<const int32_t*>(ids); t->weights = reinterpret_cast<const float*>(weights);
    t->inputs = reinterpret_cast<const float*>(inputs); t->output = reinterpret_cast<float*>(output);
  });
  m.def("entry", [] { return reinterpret_cast<uintptr_t>(&entry); });
  // Hold the GIL across publication itself so an already-complete task
  // cannot accidentally satisfy the test before the GIL-held wait starts.
  m.def("publish_and_wait_holding_gil", [](uintptr_t flag, uint32_t generation,
                                           uintptr_t weight_ready, uintptr_t output_ready) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    __atomic_store_n(reinterpret_cast<uint32_t*>(flag), generation, __ATOMIC_RELEASE);
    while (!__atomic_load_n(reinterpret_cast<uint64_t*>(weight_ready), __ATOMIC_ACQUIRE) ||
           !__atomic_load_n(reinterpret_cast<uint64_t*>(output_ready), __ATOMIC_ACQUIRE)) {
      if (std::chrono::steady_clock::now() > until) return false;
    }
    return true;
  });
  m.def("api", [] {
    static const KtDispatchApi api{1,
      [](uintptr_t, uintptr_t fn, uintptr_t arg) { reinterpret_cast<void (*)(void*)>(fn)(reinterpret_cast<void*>(arg)); },
      [](uintptr_t) {}, [](int) -> uint64_t { return 1; }, [](uint64_t, int) {}, [](const char*) {}};
    return py::capsule(const_cast<KtDispatchApi*>(&api));
  });
  // Intentionally no gil_scoped_release/call_guard here.
  m.def("wait_holding_gil", [](py::capsule task, unsigned target) {
    auto* ptr = static_cast<Task*>(task.get_pointer());
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (ptr->executed.load(std::memory_order_acquire) < target)
      if (std::chrono::steady_clock::now() > end) return false;
    return ptr->executed.load() == target;
  });
  // A host sentinel written by DMA after the device-ready wait: Python stays
  // inside this C++ call holding GIL until the entire pipeline completes.
  m.def("wait_value_holding_gil", [](uintptr_t address, uint64_t target) {
    auto* ptr = reinterpret_cast<uint64_t*>(address);
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (__atomic_load_n(ptr, __ATOMIC_ACQUIRE) != target)
      if (std::chrono::steady_clock::now() > end) return false;
    return true;
  });
}
