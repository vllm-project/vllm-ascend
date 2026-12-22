// SPDX-License-Identifier: Apache-2.0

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
#include <hccl/hccl_comm.h>

#include "o_proj_allreduce.h"

extern "C" bool direct_kernel_soc_query_failed() noexcept;

namespace vllm_ascend::o_proj {
namespace {
struct Workspace {
    int64_t rank;
    int64_t world;
    c10::Device device;
    HcclComm comm = nullptr;
    void* base = nullptr;
    at::Tensor view;
    aclrtStream stream = nullptr;
    bool stream_bound = false;
};

// The worker owns the communicator until every TP rank has drained its device.
std::mutex instance_mutex;
std::weak_ptr<Workspace> active;

void check_hccl(HcclResult rc, const char* operation)
{
    TORCH_CHECK(rc == HCCL_SUCCESS, operation, " failed: ", static_cast<int>(rc));
}

void check_window(void* base, uint64_t available, uint32_t required)
{
    TORCH_CHECK(base && reinterpret_cast<uintptr_t>(base) % OProj::kCacheLine == 0 && available >= required,
                "Invalid o_proj HCCL window: need ", required, " bytes, got ", available);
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

class OProjHcclContext : public torch::CustomClassHolder {
public:
    bool available() const
    {
        std::lock_guard<std::mutex> lock(instance_mutex);
        return available_locked();
    }

    at::Tensor root_info() const
    {
        HcclRootInfo root{};
        check_hccl(HcclGetRootInfo(&root), "HcclGetRootInfo");
        auto options = at::TensorOptions().device(at::kCPU).dtype(at::kByte);
        auto bytes = at::empty({static_cast<int64_t>(sizeof(root))}, options);
        std::memcpy(bytes.data_ptr(), &root, sizeof(root));
        return bytes;
    }

    void init_comm(int64_t rank, int64_t world, const at::Tensor& bytes)
    {
        std::lock_guard<std::mutex> lock(instance_mutex);
        TORCH_CHECK(available_locked() && OProj::IsValidTpGroup(rank, world), "Invalid o_proj TP group or device");
        HcclRootInfo root{};
        TORCH_CHECK(bytes.device().is_cpu() && bytes.scalar_type() == at::kByte && bytes.is_contiguous() &&
                        bytes.numel() == static_cast<int64_t>(sizeof(root)), "Invalid o_proj HCCL root info");
        std::memcpy(&root, bytes.data_ptr(), sizeof(root));
        const c10::Device device(c10::DeviceType::PrivateUse1, c10_npu::current_device());
        workspace_ = std::make_shared<Workspace>(Workspace{rank, world, device});
        active = workspace_;
        auto& ws = *workspace_;

        // Ordinary TP collectives must never overwrite the persistent epochs and inboxes.
        constexpr uint32_t mib = 1024 * 1024;
        const uint32_t size = o_proj_workspace_size(world);
        HcclCommConfig config{};
        HcclCommConfigInit(&config);
        config.hcclBufferSize = (size + mib - 1) / mib;
        check_hccl(HcclCommInitRootInfoConfig(world, &root, rank, &config, &ws.comm), "HcclCommInitRootInfoConfig");
        uint64_t capacity = 0;
        check_hccl(HcclGetHcclBuffer(ws.comm, &ws.base, &capacity), "HcclGetHcclBuffer");
        check_window(ws.base, capacity, size);
    }

    at::Tensor connect()
    {
        std::lock_guard<std::mutex> lock(instance_mutex);
        TORCH_CHECK(workspace_ && workspace_->comm && workspace_->base && !workspace_->view.defined(),
                    "Invalid o_proj HCCL connection state");
        auto& ws = *workspace_;
        c10_npu::NPUGuard guard(ws.device);
        const uint32_t count = OProj::Rounds(ws.world);
        std::vector<HcclChannelDesc> descs(count);
        std::vector<ChannelHandle> channels(count);
        check_hccl(HcclChannelDescInit(descs.data(), count), "HcclChannelDescInit");
        for (uint32_t step = 0; step < count; ++step) {
            descs[step].remoteRank = ws.rank ^ (1U << step);
            descs[step].channelProtocol = COMM_PROTOCOL_HCCS;
        }
        // A3 uses AICPU_TS to establish HCCS channels once. The fused AIVs access the windows directly.
        check_hccl(HcclChannelAcquire(ws.comm, COMM_ENGINE_AICPU_TS, descs.data(), count, channels.data()),
                   "HcclChannelAcquire");
        const uint32_t size = o_proj_workspace_size(ws.world);
        std::vector<uint64_t> bases(ws.world, 0);
        bases[ws.rank] = reinterpret_cast<uintptr_t>(ws.base);
        for (uint32_t step = 0; step < count; ++step) {
            void* peer = nullptr;
            uint64_t capacity = 0;
            check_hccl(HcclChannelGetHcclBuffer(ws.comm, channels[step], &peer, &capacity),
                       "HcclChannelGetHcclBuffer");
            check_window(peer, capacity, size);
            bases[descs[step].remoteRank] = reinterpret_cast<uintptr_t>(peer);
        }
        auto rc = aclrtMemset(ws.base, size, 0, size);
        TORCH_CHECK(rc == ACL_SUCCESS, "Cannot clear o_proj HCCL window: ", rc);
        rc = aclrtMemcpy(ws.base, size, bases.data(), bases.size() * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE);
        TORCH_CHECK(rc == ACL_SUCCESS, "Cannot initialize o_proj peer addresses: ", rc);
        auto options = at::TensorOptions().dtype(at::kByte).device(ws.device);
        ws.view = at_npu::native::from_blob(ws.base, {size}, {1}, 0, [](void*) {}, options, ws.device);
        return ws.view;
    }

    // The runner synchronizes all streams before graph warmup. Keep the window and epochs intact.
    void reset_stream()
    {
        std::lock_guard<std::mutex> lock(instance_mutex);
        TORCH_CHECK(workspace_ && workspace_->view.defined(), "Missing o_proj HCCL workspace");
        workspace_->stream_bound = false;
    }

    void close()
    {
        std::lock_guard<std::mutex> lock(instance_mutex);
        if (!workspace_) {
            return;
        }
        auto& ws = *workspace_;
        c10_npu::NPUGuard guard(ws.device);
        ws.view = at::Tensor();
        if (ws.comm) {
            check_hccl(HcclCommDestroy(ws.comm), "HcclCommDestroy");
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
                ws->view.is_same(view) && ws->base == view.data_ptr(), "Invalid o_proj HCCL workspace");
    TORCH_CHECK(!ws->stream_bound || ws->stream == stream, "o_proj HCCL requires one submission stream");
    ws->stream = stream;
    ws->stream_bound = true;
}

TORCH_LIBRARY_FRAGMENT(_C_ascend, m)
{
    m.class_<OProjHcclContext>("OProjHcclContext")
        .def(torch::init<>())
        .def("available", &OProjHcclContext::available)
        .def("root_info", &OProjHcclContext::root_info)
        .def("init_comm", &OProjHcclContext::init_comm)
        .def("connect", &OProjHcclContext::connect)
        .def("reset_stream", &OProjHcclContext::reset_stream)
        .def("close", &OProjHcclContext::close);
}
}  // namespace vllm_ascend::o_proj
