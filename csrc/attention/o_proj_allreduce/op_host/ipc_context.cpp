// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include <ATen/ATen.h>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <acl/acl.h>

#include "o_proj_allreduce.h"

extern "C" bool direct_kernel_soc_query_failed() noexcept;

namespace vllm_ascend::o_proj {
namespace {
constexpr size_t kPageBytes = 4096;
constexpr size_t kKeyBytes = 65;
constexpr int64_t kDescriptorBytes = sizeof(int32_t) + kKeyBytes;
using IpcKey = std::array<char, kKeyBytes>;

struct Peer {
    int64_t rank;
    IpcKey key{};
    bool imported = false;
};

struct Workspace {
    int64_t rank;
    int64_t world;
    c10::Device device;
    void* allocation = nullptr;
    IpcKey key{};
    bool exported = false;
    std::vector<Peer> peers;
    at::Tensor view;
    aclrtStream stream = nullptr;
    bool stream_bound = false;
};

// The worker closes mappings collectively. A tensor view cannot own the allocation.
std::mutex instance_mutex;
std::weak_ptr<Workspace> active;

void check_acl(aclError rc, const char* operation)
{
    TORCH_CHECK(rc == ACL_SUCCESS, operation, " failed: ", rc);
}

bool available_locked()
{
    int32_t device = -1;
    int64_t cubes = 0;
    int64_t vectors = 0;
    return active.expired() && !direct_kernel_soc_query_failed() &&
           aclrtGetDevice(&device) == ACL_SUCCESS &&
           aclGetDeviceCapability(device, ACL_DEVICE_INFO_AI_CORE_NUM, &cubes) == ACL_SUCCESS &&
           aclGetDeviceCapability(device, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &vectors) == ACL_SUCCESS &&
           cubes >= OProj::kMaxTiles && vectors >= OProj::kMaxTiles * OProj::kLanes;
}

class OProjIpcContext : public torch::CustomClassHolder {
public:
    bool available() const
    {
        std::lock_guard<std::mutex> lock(instance_mutex);
        return available_locked();
    }

    at::Tensor export_workspace(int64_t rank, int64_t world)
    {
        std::lock_guard<std::mutex> lock(instance_mutex);
        TORCH_CHECK(available_locked() && OProj::IsValidTpGroup(rank, world), "Invalid o_proj IPC group or device");
        int32_t pid = 0;
        check_acl(aclrtDeviceGetBareTgid(&pid), "aclrtDeviceGetBareTgid");
        const c10::Device device(c10::DeviceType::PrivateUse1, c10_npu::current_device());
        workspace_ = std::make_shared<Workspace>(Workspace{rank, world, device});
        active = workspace_;
        auto& ws = *workspace_;

        // Share dedicated normal pages, including zeroed padding. Never export
        // a slice of a Torch allocator block that may also contain model data.
        const size_t size = (o_proj_workspace_size(world) + kPageBytes - 1) / kPageBytes * kPageBytes;
        check_acl(aclrtMalloc(&ws.allocation, size, ACL_MEM_MALLOC_NORMAL_ONLY_P2P), "aclrtMalloc");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(ws.allocation) % kPageBytes == 0, "Unaligned o_proj IPC allocation");
        check_acl(aclrtMemset(ws.allocation, size, 0, size), "aclrtMemset");
        check_acl(aclrtIpcMemGetExportKey(ws.allocation, size, ws.key.data(), ws.key.size(),
                                          ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT), "aclrtIpcMemGetExportKey");
        ws.exported = true;

        // Exchange only the host PID and key. A device pointer is process-local.
        auto bytes = at::empty({kDescriptorBytes}, at::TensorOptions().device(at::kCPU).dtype(at::kByte));
        auto* data = bytes.data_ptr<uint8_t>();
        std::memcpy(data, &pid, sizeof(pid));
        std::memcpy(data + sizeof(pid), ws.key.data(), kKeyBytes);
        return bytes;
    }

    void allow_peers(const std::vector<at::Tensor>& descriptors)
    {
        std::lock_guard<std::mutex> lock(instance_mutex);
        TORCH_CHECK(workspace_ && workspace_->exported && workspace_->peers.empty(), "Invalid o_proj IPC export");
        auto& ws = *workspace_;
        c10_npu::NPUGuard guard(ws.device);
        TORCH_CHECK(descriptors.size() == static_cast<size_t>(ws.world), "Invalid o_proj IPC group size");
        std::vector<int32_t> pids;
        // The butterfly graph is symmetric. Only XOR neighbors write into our workspace.
        for (int64_t mask = 1; mask < ws.world; mask <<= 1) {
            Peer peer{ws.rank ^ mask};
            const auto& bytes = descriptors[peer.rank];
            TORCH_CHECK(bytes.device().is_cpu() && bytes.scalar_type() == at::kByte && bytes.is_contiguous() &&
                        bytes.numel() == kDescriptorBytes, "Invalid o_proj IPC descriptor");
            int32_t pid = 0;
            auto* data = bytes.data_ptr<uint8_t>();
            std::memcpy(&pid, data, sizeof(pid));
            std::memcpy(peer.key.data(), data + sizeof(pid), kKeyBytes);
            TORCH_CHECK(pid > 0 && peer.key.front() && !peer.key.back() && peer.key != ws.key,
                        "Invalid o_proj IPC peer ", peer.rank);
            pids.push_back(pid);
            ws.peers.push_back(peer);
        }
        check_acl(aclrtIpcMemSetImportPid(ws.key.data(), pids.data(), pids.size()), "aclrtIpcMemSetImportPid");
    }

    at::Tensor map_peers()
    {
        std::lock_guard<std::mutex> lock(instance_mutex);
        TORCH_CHECK(workspace_ && !workspace_->peers.empty() && !workspace_->view.defined(),
                    "Invalid o_proj IPC mapping state");
        auto& ws = *workspace_;
        c10_npu::NPUGuard guard(ws.device);
        std::vector<uint64_t> bases(ws.world, 0);
        bases[ws.rank] = reinterpret_cast<uintptr_t>(ws.allocation);
        for (auto& peer : ws.peers) {
            void* ptr = nullptr;
            TORCH_CHECK(!peer.imported, "Duplicate o_proj IPC import");
            const auto rc = aclrtIpcMemImportByKey(&ptr, peer.key.data(), ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS);
            TORCH_CHECK(rc == ACL_SUCCESS, "aclrtIpcMemImportByKey failed for peer ", peer.rank, ": ", rc);
            peer.imported = true;
            TORCH_CHECK(ptr && reinterpret_cast<uintptr_t>(ptr) % OProj::kCacheLine == 0, "Invalid o_proj peer mapping");
            bases[peer.rank] = reinterpret_cast<uintptr_t>(ptr);
        }
        const int64_t size = o_proj_workspace_size(ws.world);
        check_acl(aclrtMemcpy(ws.allocation, size, bases.data(), bases.size() * sizeof(uint64_t),
                              ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy");
        auto options = at::TensorOptions().dtype(at::kByte).device(ws.device);
        ws.view = at_npu::native::from_blob(ws.allocation, {size}, {1}, 0, [](void*) {}, options, ws.device);
        return ws.view;
    }

    // The worker drains all streams before closing imports, including partial setups.
    void close_imports()
    {
        std::lock_guard<std::mutex> lock(instance_mutex);
        if (!workspace_) {
            return;
        }
        auto& ws = *workspace_;
        c10_npu::NPUGuard guard(ws.device);
        ws.view = at::Tensor();
        for (auto& peer : ws.peers) {
            if (peer.imported) {
                check_acl(aclrtIpcMemClose(peer.key.data()), "aclrtIpcMemClose(import)");
                peer.imported = false;
            }
        }
        ws.peers.clear();
    }

    // Only release the export after the entire TP group has closed its imports.
    void close()
    {
        std::lock_guard<std::mutex> lock(instance_mutex);
        if (!workspace_) {
            return;
        }
        auto& ws = *workspace_;
        c10_npu::NPUGuard guard(ws.device);
        TORCH_CHECK(ws.peers.empty(), "Close o_proj IPC imports first");
        if (ws.exported) {
            check_acl(aclrtIpcMemClose(ws.key.data()), "aclrtIpcMemClose(export)");
            ws.exported = false;
        }
        if (ws.allocation) {
            check_acl(aclrtFree(ws.allocation), "aclrtFree");
        }
        workspace_.reset();
    }

private:
    std::shared_ptr<Workspace> workspace_;
};
}  // namespace

void check_workspace(const at::Tensor& view, int64_t rank, int64_t world, aclrtStream stream)
{
    std::lock_guard<std::mutex> lock(instance_mutex);
    const auto ws = active.lock();
    TORCH_CHECK(ws && ws->rank == rank && ws->world == world && ws->device == view.device() &&
                ws->view.is_same(view) && ws->allocation == view.data_ptr(), "Invalid o_proj IPC workspace");
    TORCH_CHECK(!ws->stream_bound || ws->stream == stream, "o_proj IPC requires one submission stream");
    ws->stream = stream;
    ws->stream_bound = true;
}

TORCH_LIBRARY_FRAGMENT(_C_ascend, m)
{
    m.class_<OProjIpcContext>("OProjIpcContext")
        .def(torch::init<>())
        .def("available", &OProjIpcContext::available)
        .def("export_workspace", &OProjIpcContext::export_workspace)
        .def("allow_peers", &OProjIpcContext::allow_peers)
        .def("map_peers", &OProjIpcContext::map_peers)
        .def("close_imports", &OProjIpcContext::close_imports)
        .def("close", &OProjIpcContext::close);
}
}  // namespace vllm_ascend::o_proj
