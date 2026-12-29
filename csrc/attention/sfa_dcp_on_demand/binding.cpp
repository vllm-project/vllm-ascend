// SPDX-License-Identifier: Apache-2.0
#include <ATen/core/Tensor.h>
#include <torch/library.h>
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cstring>
#include <initializer_list>
#include <limits>

#include "kernels.h"

namespace {
using at::Tensor;
using namespace sfa_dcp;

bool supported_soc(const char* soc)
{
    return soc && (std::strcmp(soc, "Ascend910_9382") == 0 || std::strcmp(soc, "Ascend910_9391") == 0);
}

bool supported_owners(int64_t owners)
{
    return owners == 2 || owners == 4 || owners == 8;
}

bool supports_sfa_dcp_on_demand(int64_t device, int64_t owners)
{
    TORCH_CHECK(device >= 0 && device <= std::numeric_limits<c10::DeviceIndex>::max(),
                "Invalid NPU device index ", device);
    if (!supported_owners(owners)) {
        return false;
    }
    const c10::Device npu(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(device));
    const c10_npu::NPUGuard guard(npu);
    return supported_soc(aclrtGetSocName());
}

uint32_t vector_cores(int device)
{
    // A worker normally stays on one device. Re-query after a device switch.
    static thread_local int cached_device = -1;
    static thread_local uint32_t cached_cores = 0;
    if (device != cached_device) {
        const char* soc = aclrtGetSocName();
        TORCH_CHECK(supported_soc(soc), "SFA DCP on demand does not support ", soc ? soc : "<unknown>");
        int64_t cores = 0;
        TORCH_CHECK(aclGetDeviceCapability(device, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &cores) == ACL_SUCCESS &&
                        cores > 0 && cores <= UINT32_MAX,
                    "Unable to query the vector core count of NPU ", device);
        cached_cores = static_cast<uint32_t>(cores);
        cached_device = device;
    }
    return cached_cores;
}

template <typename Kernel, typename... Args>
void submit(const char* name, c10::Device device, Kernel kernel, Args... args)
{
    const auto cores = vector_cores(device.index());
    const auto stream = c10_npu::getCurrentNPUStream();
    // Only the ordered torch-npu queue consumer may bypass queue draining.
    // Capture addresses and scalar descriptors by value on the producer thread.
    auto launch = [=]() -> int {
        kernel(stream.stream(false), args..., cores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2(name, launch);
}

c10::Device npu_device(const Tensor& t)
{
    TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1, "SFA DCP requires NPU tensors");
    return t.device();
}

void check_nd(c10::Device device, std::initializer_list<const Tensor*> tensors, at::ScalarType dtype,
              bool contiguous = true)
{
    for (auto* t : tensors) {
        TORCH_CHECK(t->device() == device && t->scalar_type() == dtype && (!contiguous || t->is_contiguous()) &&
                        at_npu::native::custom_ops::get_npu_format(*t) == ACL_FORMAT_ND,
                    "Expected ", contiguous ? "contiguous " : "", dtype, " ND tensors on ", device);
    }
}

void check_output(const Tensor& output, std::initializer_list<const Tensor*> others)
{
    for (auto* t : others) {
        TORCH_CHECK(!output.is_alias_of(*t), "SFA DCP outputs must have separate storage");
    }
}

void check_aligned(const Tensor& t)
{
    TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 31) == 0, "SFA DCP requires 32-byte alignment");
}

void mark(const Tensor& tokens, const Tensor& requests, const Tensor& visible, const Tensor& table, Tensor& scratch)
{
    const auto device = npu_device(tokens);
    const c10_npu::OptionalNPUGuard guard(device);
    check_nd(device, {&tokens, &table}, at::kInt, false);
    check_nd(device, {&requests, &visible, &scratch}, at::kInt);
    check_output(scratch, {&tokens, &requests, &visible, &table});
    TORCH_CHECK((tokens.dim() == 2 || (tokens.dim() == 3 && tokens.size(1) == 1)) &&
                    tokens.size(0) <= INT32_MAX && tokens.size(-1) > 0 && tokens.size(-1) <= kMaxTopK &&
                    tokens.stride(-1) == 1 && tokens.stride(0) >= tokens.size(-1) && tokens.stride(0) <= UINT32_MAX / 4,
                "Expected [T,K] or [T,1,K] TopK, unit column stride, K <= 4096");
    TORCH_CHECK(requests.dim() == 1 && visible.dim() == 1 && tokens.size(0) == requests.numel() &&
                    requests.numel() == visible.numel(),
                "Expected one request ID and visible length per row");
    TORCH_CHECK(table.dim() == 2 && table.size(0) > 0 && table.size(0) <= INT32_MAX &&
                    table.size(1) > 0 && table.size(1) <= kMaxCols && table.stride(1) == 1,
                "Expected [requests,1..6144] compact page table with unit column stride");
    TORCH_CHECK(scratch.dim() == 1 && scratch.numel() > 1 && scratch.numel() - 1 <= INT32_MAX &&
                    (scratch.numel() - 1) % kPage == 0,
                "Expected whole pages of 128 and one sentinel");
    check_aligned(scratch);
    if (tokens.size(0) > 0) {
        submit("SfaDcpMark", device, launch_sfa_dcp_mark, tokens.data_ptr(), requests.data_ptr(), visible.data_ptr(),
               table.data_ptr(), scratch.data_ptr(), tokens.size(0), tokens.size(-1), tokens.stride(0),
               table.size(0), table.size(1), table.stride(0), (scratch.numel() - 1) / kPage);
    }
}

int64_t check_plan(const Tensor& mask, const Tensor& tile_ends)
{
    check_nd(mask.device(), {&mask, &tile_ends}, at::kInt);
    // The full mask bounds all INT32 destinations, prefix sums and tile counts.
    TORCH_CHECK(mask.dim() == 2 && supported_owners(mask.size(0)) && mask.size(1) > 0 &&
                    mask.size(1) % kPage == 0 && mask.numel() <= INT32_MAX,
                "Expected mask [D,L] with D in {2,4,8} and whole pages of 128 rows per owner");
    TORCH_CHECK(tile_ends.dim() == 2 && tile_ends.size(0) == mask.size(0) &&
                    tile_ends.size(1) == (mask.size(1) + kTile - 1) / kTile,
                "Expected inclusive tile counts [D,ceil(L/2048)]");
    return mask.size(0);
}

void count_and_scan(const Tensor& mask, Tensor& tile_ends, Tensor& owner_totals)
{
    const auto device = npu_device(mask);
    const c10_npu::OptionalNPUGuard guard(device);
    const auto owners = check_plan(mask, tile_ends);
    check_nd(device, {&owner_totals}, at::kInt);
    TORCH_CHECK(owner_totals.dim() == 1 && owner_totals.size(0) == owners, "Expected one total per owner");
    check_output(tile_ends, {&mask});
    check_output(owner_totals, {&mask, &tile_ends});
    submit("SfaDcpCountAndScan", device, launch_sfa_dcp_count_and_scan_by_owner, mask.data_ptr(), tile_ends.data_ptr(),
           owner_totals.data_ptr(), mask.size(1), tile_ends.size(1), owners);
}

void slots(const Tensor& mask, const Tensor& tile_ends, const Tensor& ids, int64_t rank, Tensor& local, Tensor& dest)
{
    const auto device = npu_device(mask);
    const c10_npu::OptionalNPUGuard guard(device);
    const auto owners = check_plan(mask, tile_ends);
    check_nd(device, {&ids}, ids.scalar_type());
    check_nd(device, {&local}, at::kLong);
    check_nd(device, {&dest}, at::kInt);
    TORCH_CHECK(ids.dim() == 1 && ids.numel() == mask.size(1) / kPage &&
                    (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong),
                "Expected INT32 or INT64 physical page IDs [L/128]");
    TORCH_CHECK(rank >= 0 && rank < owners && local.dim() == 1 && local.numel() > 0 &&
                    local.numel() <= mask.size(1) && dest.dim() == 1 && dest.numel() == local.numel() * owners,
                "Expected rank in [0,D), local slots [R] and destination slots [D*R], 0 < R <= L");
    check_output(local, {&mask, &tile_ends, &ids});
    check_output(dest, {&mask, &tile_ends, &ids, &local});
    submit("SfaDcpSlots", device, launch_sfa_dcp_slots_by_owner, mask.data_ptr(), tile_ends.data_ptr(), ids.data_ptr(),
           local.data_ptr(), dest.data_ptr(), mask.size(1), rank, local.numel(), ids.scalar_type() == at::kLong,
           owners);
}

void check_payload(const Tensor& main, const Tensor& rope, const Tensor& wire, const Tensor& slots, bool packing)
{
    const auto device = main.device();
    const auto dtype = main.scalar_type();
    TORCH_CHECK((dtype == at::kBFloat16 || dtype == at::kHalf) && rope.scalar_type() == dtype &&
                    rope.device() == device && main.dim() == 4 && rope.dim() == 4 &&
                    main.size(0) > 0 && main.size(1) > 0 && main.size(0) == rope.size(0) &&
                    main.size(1) == rope.size(1) && main.size(2) == 1 && rope.size(2) == 1 &&
                    main.size(3) == kMain && rope.size(3) == kRope,
                "Expected matching BF16 or FP16 caches [pages,P,1,512] and [pages,P,1,64]");
    check_nd(device, {&wire}, dtype);
    check_nd(device, {&slots}, packing ? at::kLong : at::kInt);
    TORCH_CHECK(slots.dim() == 1 && slots.numel() > 0 && slots.numel() <= INT32_MAX &&
                    wire.dim() == 3 && wire.size(0) == slots.numel() && wire.size(1) == 1 && wire.size(2) == kWidth,
                "Expected one slot per wire row [N,1,576]");
    check_aligned(main);
    check_aligned(rope);
    check_aligned(wire);
}

void pack(const Tensor& main, const Tensor& rope, const Tensor& local, int64_t live, Tensor& wire)
{
    const auto device = npu_device(main);
    const c10_npu::OptionalNPUGuard guard(device);
    check_payload(main, rope, wire, local, true);
    check_output(wire, {&main, &rope, &local});
    const int64_t block = main.size(1);
    TORCH_CHECK(block <= INT32_MAX && (block & (block - 1)) == 0, "Expected power-of-two page size");
    TORCH_CHECK(live >= 0 && live <= local.numel(), "Invalid live row count");
    for (auto* t : {&main, &rope}) {
        const auto format = at_npu::native::custom_ops::get_npu_format(*t);
        TORCH_CHECK(format == ACL_FORMAT_ND || (format == ACL_FORMAT_NCHW && t->is_contiguous()),
                    "Expected ND cache views or contiguous NCHW storage");
        TORCH_CHECK(t->stride(3) == 1 && t->stride(1) == t->size(3) &&
                        t->stride(0) >= block * t->size(3) && t->stride(0) % 16 == 0,
                    "Pack needs dense rows and a 32-byte-aligned page pitch");
    }
    submit("SfaDcpPack", device, launch_sfa_dcp_pack, main.data_ptr(), rope.data_ptr(), local.data_ptr(),
           wire.data_ptr(), main.stride(0), rope.stride(0), main.numel() / kMain,
           __builtin_ctz(static_cast<uint32_t>(block)), live, local.numel());
}

void scatter(const Tensor& wire, const Tensor& dest, Tensor& main, Tensor& rope, int64_t owners)
{
    const auto device = npu_device(main);
    const c10_npu::OptionalNPUGuard guard(device);
    check_payload(main, rope, wire, dest, false);
    check_nd(device, {&main, &rope}, wire.scalar_type());
    check_output(main, {&wire, &dest, &rope});
    check_output(rope, {&wire, &dest});
    const int64_t rows = main.numel() / kMain;
    TORCH_CHECK(supported_owners(owners) && rows <= INT32_MAX && dest.numel() % owners == 0 && dest.numel() <= rows,
                "Expected [D*R] destinations within the INT32 cache row range with D in {2,4,8}");
    submit("SfaDcpScatter", device, launch_sfa_dcp_scatter_by_owner, wire.data_ptr(), dest.data_ptr(),
           main.data_ptr(), rope.data_ptr(), dest.numel() / owners, rows, owners);
}

// All outputs are supplied by the caller and keep their original metadata.
void mark_meta(const Tensor&, const Tensor&, const Tensor&, const Tensor&, Tensor&) {}
void count_and_scan_meta(const Tensor&, Tensor&, Tensor&) {}
void slots_meta(const Tensor&, const Tensor&, const Tensor&, int64_t, Tensor&, Tensor&) {}
void pack_meta(const Tensor&, const Tensor&, const Tensor&, int64_t, Tensor&) {}
void scatter_meta(const Tensor&, const Tensor&, Tensor&, Tensor&, int64_t) {}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def("supports_sfa_dcp_on_demand(int device, int owners) -> bool");
    ops.impl("supports_sfa_dcp_on_demand", c10::DispatchKey::CompositeExplicitAutograd, &supports_sfa_dcp_on_demand);

    ops.def("sfa_dcp_mark_(Tensor tokens, Tensor requests, Tensor visible, Tensor table, Tensor(a!) scratch) -> ()");
    ops.def("sfa_dcp_count_and_scan_(Tensor mask, Tensor(a!) tile_ends, Tensor(b!) owner_totals) -> ()");
    ops.def(
        "sfa_dcp_slots_(Tensor mask, Tensor tile_ends, Tensor ids, int rank, Tensor(a!) local, Tensor(b!) dest) -> ()");
    ops.def("sfa_dcp_pack_(Tensor main, Tensor rope, Tensor local, int live, Tensor(a!) wire) -> ()");
    ops.def("sfa_dcp_scatter_(Tensor wire, Tensor dest, Tensor(a!) main, Tensor(b!) rope, int owners) -> ()");
    ops.impl("sfa_dcp_mark_", c10::DispatchKey::PrivateUse1, &mark);
    ops.impl("sfa_dcp_count_and_scan_", c10::DispatchKey::PrivateUse1, &count_and_scan);
    ops.impl("sfa_dcp_slots_", c10::DispatchKey::PrivateUse1, &slots);
    ops.impl("sfa_dcp_pack_", c10::DispatchKey::PrivateUse1, &pack);
    ops.impl("sfa_dcp_scatter_", c10::DispatchKey::PrivateUse1, &scatter);
    ops.impl("sfa_dcp_mark_", c10::DispatchKey::Meta, &mark_meta);
    ops.impl("sfa_dcp_count_and_scan_", c10::DispatchKey::Meta, &count_and_scan_meta);
    ops.impl("sfa_dcp_slots_", c10::DispatchKey::Meta, &slots_meta);
    ops.impl("sfa_dcp_pack_", c10::DispatchKey::Meta, &pack_meta);
    ops.impl("sfa_dcp_scatter_", c10::DispatchKey::Meta, &scatter_meta);
}
