#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "acl/acl.h"
#include "hccl/hccl_comm.h"
#include "hccl/hccl_res.h"
#include "aclrtlaunch_moe_gmm_finalize_allreduce.h"
#include "moe_gmm_finalize_config.h"

namespace py = pybind11;

// MC2 resource APIs used by ops-transformer's KFC context builder. These
// declarations keep the binding independent of the AscendC device headers;
// the opaque context is owned by HCCL and is never decoded or freed here.
extern "C" {
HcclResult HcclKfcAllocOpArgs(void **opArgs);
HcclResult HcclKfcFreeOpArgs(void *opArgs);
HcclResult HcclKfcOpArgsSetAlgConfig(void *opArgs, char *algConfig);
HcclResult HcclKfcOpArgsSetCommEngine(void *opArgs, uint8_t commEngine);
HcclResult HcclCreateOpResCtx(HcclComm comm, uint8_t opType, void *opArgs, void **opResCtx);
HcclResult HcclGetRemoteIpcHcclBuf(HcclComm comm, uint64_t remoteRank, void **addr, uint64_t *size);
}

namespace {

using MoeGmmFinalize::kArenaBytes;
using MoeGmmFinalize::kBlockDim;
using MoeGmmFinalize::kConfigWords;
using MoeGmmFinalize::kWorkspaceWords;

constexpr uint32_t kRankSize = 16U;

void CheckHccl(HcclResult result, const char *operation) {
    if (result != HCCL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed, error=" + std::to_string(result));
    }
}

void CheckAcl(aclError result, const char *operation) {
    if (result != ACL_ERROR_NONE) {
        throw std::runtime_error(std::string(operation) + " failed, error=" + std::to_string(result));
    }
}

class HcclCommunicator {
public:
    HcclCommunicator(uint32_t rank, const std::string &rootInfo, uint32_t layerCount)
        : layerCount_(layerCount) {
        if (rank >= kRankSize || layerCount == 0 || rootInfo.size() != sizeof(HcclRootInfo)) {
            throw std::invalid_argument("invalid fused MoE HCCL rank, layer count or root info");
        }
        CheckAcl(aclrtGetDevice(&device_), "aclrtGetDevice");
        CheckAcl(aclrtGetCurrentContext(&context_), "aclrtGetCurrentContext");
        if (context_ == nullptr) {
            throw std::runtime_error("fused MoE requires an active NPU context");
        }
        HcclRootInfo root{};
        std::memcpy(&root, rootInfo.data(), sizeof(root));
        void *opArgs = nullptr;
        try {
            // Own a separate domain: ordinary framework collectives must not
            // reuse these windows while a layer retains epoch notifications.
            CheckHccl(HcclCommInitRootInfo(kRankSize, &root, rank, &comm_), "HcclCommInitRootInfo");
            CheckHccl(HcclKfcAllocOpArgs(&opArgs), "HcclKfcAllocOpArgs");
            constexpr uint8_t kAivEngine = 4U;
            constexpr uint8_t kAllToAllResources = 8U;
            char algorithm[] = "AlltoAll=level0:fullmesh;level1:pairwise";
            CheckHccl(HcclKfcOpArgsSetCommEngine(opArgs, kAivEngine), "HcclKfcOpArgsSetCommEngine");
            CheckHccl(HcclKfcOpArgsSetAlgConfig(opArgs, algorithm), "HcclKfcOpArgsSetAlgConfig");
            void *context = nullptr;
            CheckHccl(HcclCreateOpResCtx(comm_, kAllToAllResources, opArgs, &context), "HcclCreateOpResCtx");
            // This creates full-mesh resources, not an AlltoAll operation.
            const auto freed = HcclKfcFreeOpArgs(opArgs);
            opArgs = nullptr;
            CheckHccl(freed, "HcclKfcFreeOpArgs");
            if (context == nullptr) {
                throw std::runtime_error("HCCL returned an empty fused MoE resource context");
            }

            const uint64_t bytes = static_cast<uint64_t>(layerCount_) * kArenaBytes;
            for (uint32_t peer = 0; peer < kRankSize; ++peer) {
                void *address = nullptr;
                uint64_t size = 0;
                const auto result = peer == rank
                    ? HcclGetHcclBuffer(comm_, &address, &size)
                    : HcclGetRemoteIpcHcclBuf(comm_, peer, &address, &size);
                CheckHccl(result, peer == rank ? "HcclGetHcclBuffer" : "HcclGetRemoteIpcHcclBuf");
                const auto base = reinterpret_cast<uintptr_t>(address);
                if (address == nullptr || base % 64U != 0U || size < bytes || base > UINTPTR_MAX - bytes) {
                    throw std::runtime_error("invalid or undersized fused MoE HCCL window for rank=" +
                        std::to_string(peer) + ", required bytes=" + std::to_string(bytes) +
                        ", available bytes=" + std::to_string(size));
                }
                windows_[peer] = base;
            }
            // Only our local, exclusively owned layer arenas are cleared.
            // The caller synchronizes all ranks before the first launch.
            CheckAcl(aclrtMemset(reinterpret_cast<void *>(windows_[rank]), bytes, 0, bytes), "aclrtMemset");
        } catch (...) {
            if (opArgs != nullptr) {
                (void)HcclKfcFreeOpArgs(opArgs);
            }
            if (comm_ != nullptr) {
                (void)HcclCommDestroy(comm_);
                comm_ = nullptr;
            }
            throw;
        }
    }

    HcclCommunicator(const HcclCommunicator &) = delete;
    HcclCommunicator &operator=(const HcclCommunicator &) = delete;

    ~HcclCommunicator() {
        // Prepared launches retain this owner. Do not free receive windows
        // until their device work is finished. Reuse the original context;
        // do not reinitialize a device whose runtime has already shut down.
        aclrtContext current = nullptr;
        if (comm_ == nullptr || aclrtGetCurrentContext(&current) != ACL_ERROR_NONE || current == nullptr) {
            return;
        }
        if (current != context_ && aclrtSetCurrentContext(context_) != ACL_ERROR_NONE) {
            return;
        }
        if (aclrtSynchronizeDevice() == ACL_ERROR_NONE) {
            (void)HcclCommDestroy(comm_);
        }
        if (current != context_) {
            (void)aclrtSetCurrentContext(current);
        }
    }

    std::array<uint64_t, kRankSize> AllocateWindow() {
        if (nextLayer_ >= layerCount_) {
            throw std::runtime_error("all fused MoE HCCL layer windows are already allocated");
        }
        auto addresses = windows_;
        for (auto &address : addresses) {
            address += static_cast<uint64_t>(nextLayer_) * kArenaBytes;
        }
        ++nextLayer_;
        return addresses;
    }

    int32_t DeviceId() const { return device_; }

private:
    HcclComm comm_ = nullptr;
    int32_t device_ = -1;
    aclrtContext context_ = nullptr;
    uint32_t layerCount_;
    uint32_t nextLayer_ = 0;
    std::array<uint64_t, kRankSize> windows_{};
};

std::string Device(const py::object &tensor) {
    return py::str(tensor.attr("device")).cast<std::string>();
}

void CheckTensor(const py::object &tensor, const char *name, const char *dtype,
                 const std::string &device, std::initializer_list<int64_t> shape,
                 bool internalFormat = false) {
    if (tensor.is_none() || !py::hasattr(tensor, "data_ptr") ||
        !py::hasattr(tensor, "dim") || !py::hasattr(tensor, "size") ||
        !py::hasattr(tensor, "is_contiguous")) {
        throw std::invalid_argument(std::string(name) + " must be a tensor");
    }
    const auto actualDevice = Device(tensor);
    if (actualDevice.compare(0, 3, "npu") != 0 || actualDevice != device) {
        throw std::invalid_argument(std::string(name) + " must be on " + device);
    }
    const std::string expected = std::string("torch.") + dtype;
    const std::string actual = py::str(tensor.attr("dtype")).cast<std::string>();
    if (actual != expected) {
        throw std::invalid_argument(std::string(name) + " must have dtype " + expected);
    }
    if (tensor.attr("dim")().cast<size_t>() != shape.size()) {
        throw std::invalid_argument(std::string(name) + " has an invalid shape");
    }
    size_t axis = 0;
    for (const auto size : shape) {
        if (tensor.attr("size")(axis++).cast<int64_t>() != size) {
            throw std::invalid_argument(std::string(name) + " has an invalid shape");
        }
    }
    if (internalFormat) {
        if (py::module_::import("torch_npu").attr("get_npu_format")(tensor).cast<int64_t>() != 29) {
            throw std::invalid_argument(std::string(name) + " must use FRACTAL_NZ (format 29)");
        }
    } else if (!tensor.attr("is_contiguous")().cast<bool>()) {
        throw std::invalid_argument(std::string(name) + " must be contiguous");
    }
}

void *Pointer(const py::object &tensor) {
    return tensor.is_none() ? nullptr : reinterpret_cast<void *>(tensor.attr("data_ptr")().cast<uint64_t>());
}

void CheckSharedInputs(const py::object &x, const py::object &scale,
                       bool enabled, const std::string &device) {
    if (enabled) {
        CheckTensor(x, "shared_x", "int8", device, {1, 128});
        CheckTensor(scale, "shared_token_scale", "float32", device, {1});
    } else if (!x.is_none() || !scale.is_none()) {
        throw std::invalid_argument("shared down inputs require prepared shared weights");
    }
}

void CheckSourceOutput(const void *source, const void *output) {
    const auto sourceBegin = reinterpret_cast<uintptr_t>(source);
    const auto outputBegin = reinterpret_cast<uintptr_t>(output);
    constexpr size_t bytes = 6144 * sizeof(uint16_t);
    if (sourceBegin < outputBegin + bytes && outputBegin < sourceBegin + bytes) {
        throw std::invalid_argument("shared_output and output must not overlap");
    }
}

struct PreparedLaunch {
    std::array<py::object, 16> tensors;
    std::array<void *, 16> pointers;
    aclrtStream stream;
    std::shared_ptr<HcclCommunicator> communicator;
    std::string device;
};

PreparedLaunch Prepare(
    const py::object &x, const py::object &w2, const py::object &w2Scale,
    const py::object &perTokenScale, const py::object &topkWeights,
    const py::object &expandedRowIdx,
    const py::object &workspace, const py::object &commWindows,
    const py::object &sharedOutput,
    const py::object &output, const py::object &config,
    uint64_t streamPtr, const std::shared_ptr<HcclCommunicator> &communicator, const py::object &topkIds,
    const py::object &sharedX, const py::object &sharedW2,
    const py::object &sharedW2Scale, const py::object &sharedTokenScale) {
    if (x.is_none() || !py::hasattr(x, "device")) {
        throw std::invalid_argument("x must be an NPU tensor");
    }
    const auto device = Device(x);
    if (!communicator || device != "npu:" + std::to_string(communicator->DeviceId())) {
        throw std::invalid_argument("communicator and tensors must use the same NPU");
    }
    CheckTensor(x, "x", "int8", device, {8, 128});
    CheckTensor(w2, "w2", "int8", device, {256, 128, 6144}, true);
    CheckTensor(w2Scale, "w2_scale", "bfloat16", device, {256, 6144});
    CheckTensor(perTokenScale, "per_token_scale", "float32", device, {8});
    CheckTensor(topkWeights, "topk_weights", "float32", device, {1, 8});
    CheckTensor(expandedRowIdx, "expanded_row_idx", "int32", device, {8});
    CheckTensor(workspace, "workspace", "int64", device, {kWorkspaceWords});
    CheckTensor(commWindows, "comm_windows", "int64", device, {kRankSize});
    CheckTensor(output, "output", "bfloat16", device, {1, 6144});
    CheckTensor(config, "config", "int64", device, {kConfigWords});
    CheckTensor(topkIds, "topk_ids", "int32", device, {1, 8});
    const bool sharedDown = !sharedW2.is_none() || !sharedW2Scale.is_none();
    CheckSharedInputs(sharedX, sharedTokenScale, sharedDown, device);
    if (sharedDown) {
        CheckTensor(sharedW2, "shared_w2", "int8", device, {128, 6144}, true);
        CheckTensor(sharedW2Scale, "shared_w2_scale", "bfloat16", device, {6144});
    } else {
        CheckTensor(sharedOutput, "shared_output", "bfloat16", device, {1, 6144});
        CheckSourceOutput(Pointer(sharedOutput), Pointer(output));
    }
    const std::array<py::object, 16> tensors = {{
        x, w2, w2Scale, perTokenScale, topkWeights, expandedRowIdx,
        workspace, commWindows, sharedOutput, output, config, topkIds,
        sharedX, sharedW2, sharedW2Scale, sharedTokenScale}};
    std::array<void *, 16> pointers;
    for (size_t i = 0; i < tensors.size(); ++i) {
        pointers[i] = Pointer(tensors[i]);
    }
    return {tensors, pointers, reinterpret_cast<aclrtStream>(streamPtr),
            communicator, device};
}

py::object Launch(const PreparedLaunch &prepared) {
    const auto &p = prepared.pointers;
    const auto result = ACLRT_LAUNCH_KERNEL(moe_gmm_finalize_allreduce)(
        kBlockDim, prepared.stream, p[0], p[1], p[2], p[3], p[4], p[5], p[6],
        p[7], p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]);
    if (result != ACL_ERROR_NONE) {
        throw std::runtime_error("fused MoE kernel launch failed, error=" + std::to_string(result));
    }
    return prepared.tensors[9];
}

py::object LaunchWithInputs(
    PreparedLaunch &prepared, const py::object &x, const py::object &perTokenScale,
    const py::object &topkWeights,
    const py::object &expandedRowIdx, const py::object &sharedOutput,
    const py::object &topkIds, const py::object &sharedX,
    const py::object &sharedTokenScale) {
    const auto &device = prepared.device;
    CheckTensor(x, "x", "int8", device, {8, 128});
    CheckTensor(perTokenScale, "per_token_scale", "float32", device, {8});
    CheckTensor(topkWeights, "topk_weights", "float32", device, {1, 8});
    CheckTensor(expandedRowIdx, "expanded_row_idx", "int32", device, {8});
    CheckTensor(topkIds, "topk_ids", "int32", device, {1, 8});
    const bool sharedDown = !prepared.tensors[13].is_none();
    CheckSharedInputs(sharedX, sharedTokenScale, sharedDown, device);
    if (!sharedDown) {
        CheckTensor(sharedOutput, "shared_output", "bfloat16", device, {1, 6144});
        CheckSourceOutput(Pointer(sharedOutput), prepared.pointers[9]);
    }
    constexpr std::array<size_t, 8> slots = {{0, 3, 4, 5, 8, 11, 12, 15}};
    const std::array<py::object, 8> inputs = {{x, perTokenScale, topkWeights,
        expandedRowIdx, sharedOutput, topkIds, sharedX, sharedTokenScale}};
    auto tensors = prepared.tensors;
    auto pointers = prepared.pointers;
    for (size_t i = 0; i < slots.size(); ++i) {
        tensors[slots[i]] = inputs[i];
        pointers[slots[i]] = Pointer(inputs[i]);
    }
    // Update owners only after every input has passed validation. The caller
    // retains the plan and uses all inputs on its prepared stream.
    prepared.tensors = std::move(tensors);
    prepared.pointers = pointers;
    return Launch(prepared);
}

}  // namespace

PYBIND11_MODULE(moe_gmm_finalize_allreduce_C, m) {
    m.doc() = "B1 TopK8 K128 N6144 TP16 fused MoE with UB butterfly allreduce.";
    m.attr("fused_moe_abi") = 3;
    py::class_<HcclCommunicator, std::shared_ptr<HcclCommunicator>>(m, "HcclCommunicator")
        .def("allocate_window", &HcclCommunicator::AllocateWindow);
    m.def("hccl_unique_id", []() {
        HcclRootInfo root{};
        {
            py::gil_scoped_release release;
            CheckHccl(HcclGetRootInfo(&root), "HcclGetRootInfo");
        }
        return py::bytes(reinterpret_cast<const char *>(&root), sizeof(root));
    });
    m.def("create_communicator", [](uint32_t rank, const py::bytes &rootInfo, uint32_t layerCount) {
        const auto bytes = rootInfo.cast<std::string>();
        py::gil_scoped_release release;
        return std::make_shared<HcclCommunicator>(rank, bytes, layerCount);
    }, py::arg("rank"), py::arg("root_info"), py::arg("layer_count"));
    py::class_<PreparedLaunch>(m, "PreparedLaunch");
    m.def("prepare", &Prepare,
        py::arg("x"), py::arg("w2"), py::arg("w2_scale"),
        py::arg("per_token_scale"), py::arg("topk_weights"),
        py::arg("expanded_row_idx"),
        py::arg("workspace"), py::arg("comm_windows"),
        py::arg("shared_output"), py::arg("output"), py::arg("config"),
        py::arg("stream_ptr"), py::arg("communicator"),
        py::kw_only(), py::arg("topk_ids"), py::arg("shared_x") = py::none(),
        py::arg("shared_w2") = py::none(), py::arg("shared_w2_scale") = py::none(),
        py::arg("shared_token_scale") = py::none(),
        "Validate and retain tensors; their storage and the stream must remain valid until completion.");
    m.def("launch", &Launch, py::arg("prepared"),
        "Launch retained inputs asynchronously on the prepared stream.");
    m.def("launch_with_inputs", &LaunchWithInputs,
        py::arg("prepared"), py::arg("x"), py::arg("per_token_scale"),
        py::arg("topk_weights"), py::arg("expanded_row_idx"),
        py::arg("shared_output"), py::kw_only(), py::arg("topk_ids"),
        py::arg("shared_x") = py::none(), py::arg("shared_token_scale") = py::none(),
        "Validate and retain new inputs, then launch asynchronously on the prepared stream.");
}
