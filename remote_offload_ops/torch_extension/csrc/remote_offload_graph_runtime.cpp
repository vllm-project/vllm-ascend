#include "remote_offload_graph_runtime.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>

#include <acl/acl.h>
#include <torch/extension.h>
#include <torch/library.h>

namespace custom {
namespace {

struct GraphRuntime {
    GraphRuntime()
        : ioStream(c10_npu::getNPUStreamFromPool(
              c10_npu::getCurrentNPUStream().device_index()))
    {
        TORCH_CHECK(
            aclrtCreateEventExWithFlag(&forkEvent, ACL_EVENT_SYNC) ==
                ACL_SUCCESS,
            "创建 Graph IO fork event 失败");
        TORCH_CHECK(
            aclrtCreateEventExWithFlag(&joinEvent, ACL_EVENT_SYNC) ==
                ACL_SUCCESS,
            "创建 Graph IO join event 失败");
    }

    ~GraphRuntime()
    {
        (void)aclrtDestroyEvent(joinEvent);
        (void)aclrtDestroyEvent(forkEvent);
    }

    c10_npu::NPUStream ioStream;
    aclrtEvent forkEvent{};
    aclrtEvent joinEvent{};
};

std::mutex gMutex;
std::unordered_map<int64_t, std::unique_ptr<GraphRuntime>> gRuntimes;
std::atomic<int64_t> gNextHandle{1};

GraphRuntime& GetRuntime(int64_t handle)
{
    std::lock_guard<std::mutex> lock(gMutex);
    return *gRuntimes.at(handle);
}

int64_t CreateRuntime()
{
    const int64_t handle = gNextHandle.fetch_add(1);
    std::lock_guard<std::mutex> lock(gMutex);
    gRuntimes.emplace(handle, std::make_unique<GraphRuntime>());
    return handle;
}

void DestroyRuntime(int64_t handle)
{
    std::lock_guard<std::mutex> lock(gMutex);
    gRuntimes.erase(handle);
}

void GraphIoFork(at::Tensor, int64_t handle)
{
    GraphRuntime& runtime = GetRuntime(handle);
    const aclrtStream compute =
        c10_npu::getCurrentNPUStream().stream(false);
    TORCH_CHECK(aclrtRecordEvent(runtime.forkEvent, compute) == ACL_SUCCESS &&
            aclrtStreamWaitEvent(
                runtime.ioStream.stream(false), runtime.forkEvent) ==
                ACL_SUCCESS,
        "记录 Graph IO fork event 失败");
}

void GraphIoJoin(at::Tensor, int64_t handle)
{
    GraphRuntime& runtime = GetRuntime(handle);
    TORCH_CHECK(
        aclrtRecordEvent(
            runtime.joinEvent, runtime.ioStream.stream(false)) ==
                ACL_SUCCESS &&
            aclrtStreamWaitEvent(
                c10_npu::getCurrentNPUStream().stream(false),
                runtime.joinEvent) == ACL_SUCCESS,
        "记录 Graph IO join event 失败");
}

void GraphIoEventMeta(at::Tensor, int64_t)
{
}

}  // namespace

c10_npu::NPUStream GraphIoStream(int64_t handle)
{
    return GetRuntime(handle).ioStream;
}

void RegisterRemoteOffloadGraphRuntime(pybind11::module& module)
{
    module.def("create_remote_offload_graph_runtime", &CreateRuntime);
    module.def("destroy_remote_offload_graph_runtime", &DestroyRuntime);
}

}  // namespace custom

TORCH_LIBRARY_FRAGMENT(custom, m)
{
    m.def("graph_io_fork(Tensor(a!) ordering_ticket, int runtime_handle) -> ()");
    m.def("graph_io_join(Tensor(a!) ordering_ticket, int runtime_handle) -> ()");
}

TORCH_LIBRARY_IMPL(custom, PrivateUse1, m)
{
    m.impl("graph_io_fork", &custom::GraphIoFork);
    m.impl("graph_io_join", &custom::GraphIoJoin);
}

TORCH_LIBRARY_IMPL(custom, Meta, m)
{
    m.impl("graph_io_fork", &custom::GraphIoEventMeta);
    m.impl("graph_io_join", &custom::GraphIoEventMeta);
}
