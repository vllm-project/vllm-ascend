#include "acl_shared_buffer.h"

#include <cstring>
#include <mutex>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <torch/extension.h>

#include "acl/acl.h"
#include "shmem.h"

namespace ascend_moonep {

namespace {

// Track which buffer-backed bootstrap initialized SHMEM. Repeating the
// same bootstrap is idempotent; mixing bootstraps or runtimes is rejected.
enum class InitPath : int {
    NONE = 0,
    BUFFERED,      // Group-wide UID
    BUFFERED_IPP   // Shared config store
};
InitPath g_init_path = InitPath::NONE;
int g_finalize_failure_rc = 0;
// Published only after successful collective init; immutable until finalize.
UdmaQpLayout g_udma_qp_layout;
std::mutex g_state_mutex;

static_assert(sizeof(aclshmemx_buffer_optional_attr_t) == 64,
              "unexpected aclshmemx_buffer_optional_attr_t ABI size");
static_assert(alignof(aclshmemx_buffer_optional_attr_t) == alignof(uint64_t),
              "unexpected aclshmemx_buffer_optional_attr_t ABI alignment");
static_assert(sizeof(aclshmemx_buffer_desc_t) == 64,
              "unexpected aclshmemx_buffer_desc_t ABI size");
static_assert(alignof(aclshmemx_buffer_desc_t) == alignof(uint64_t),
              "unexpected aclshmemx_buffer_desc_t ABI alignment");
static_assert(std::is_same_v<
                  decltype(aclshmemx_buffer_optional_attr_t::mem_handle),
                  aclshmemx_drv_mem_handle_t>,
              "unexpected aclshmemx buffer mem_handle field type");
static_assert(std::is_same_v<
                  decltype(aclshmemx_buffer_optional_attr_t::fabric_handle),
                  aclshmemx_mem_fabric_handle_t>,
              "unexpected aclshmemx buffer fabric_handle field type");

// Return false only when this bootstrap has already succeeded.
bool acquire_init_path(InitPath requested) {
    TORCH_CHECK(g_finalize_failure_rc == 0,
        "shmem process is poisoned by a prior aclshmem_finalize failure (rc=",
        g_finalize_failure_rc,
        "); do not reinitialize or release caller-owned VMM backing");
    if (aclshmemx_init_status() != ACLSHMEM_STATUS_IS_INITIALIZED) {
        return true;
    }
    if (g_init_path == InitPath::NONE) {
        TORCH_CHECK(false,
            "SHMEM was initialized outside MoonEP. Initialize all registered "
            "buffers together through ShmemRuntime.");
    }
    TORCH_CHECK(g_init_path == requested,
        "shmem already initialized via a different path (requested path ",
        static_cast<int>(requested), ", current path ",
        static_cast<int>(g_init_path),
        "); two shmem init paths must not mix");
    return false;
}

}  // namespace

// The host selects the NPU before allocating tensors. A subgroup rank need
// not match that device ID. Accept an already initialized ACL runtime when
// the selected device can be verified.
void ensure_acl_ready(int device_id) {
    aclError acl_err = aclInit(nullptr);
    int32_t current_device = -1;
    aclError get_err = aclrtGetDevice(&current_device);
    TORCH_CHECK(get_err == ACL_SUCCESS && current_device >= 0,
                "aclrtGetDevice failed with ", get_err,
                " after aclInit returned ", acl_err,
                "; the host must select a physical NPU before shmem init");
    TORCH_CHECK(device_id < 0 || current_device == device_id,
                "current physical NPU ", current_device,
                " does not match device_id ", device_id,
                "; EP my_pe must not be used as a device id");
}

int acl_shmem_finalize() {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    TORCH_CHECK(g_finalize_failure_rc == 0,
                "shmem process is poisoned by a prior aclshmem_finalize failure (rc=",
                g_finalize_failure_rc, ")");
    if (aclshmemx_init_status() != ACLSHMEM_STATUS_IS_INITIALIZED) {
        return 0;
    }
    TORCH_CHECK(g_init_path != InitPath::NONE,
                "refusing to finalize SHMEM initialized outside MoonEP");
    const int rc = aclshmem_finalize();
    if (rc == 0) {
        g_init_path = InitPath::NONE;
        g_finalize_failure_rc = 0;
        g_udma_qp_layout = {};
    } else {
        g_finalize_failure_rc = rc;
    }
    return rc;
}

// Rank zero generates the binary UID and broadcasts it through the EP group.
std::string acl_shmem_get_unique_id() {
    aclshmemx_uniqueid_t uid = ACLSHMEM_UNIQUEID_INITIALIZER;
    const int rc = aclshmemx_get_uniqueid(&uid);
    TORCH_CHECK(rc == 0, "aclshmemx_get_uniqueid failed with ", rc);
    return std::string(reinterpret_cast<char*>(&uid), sizeof(uid));
}

void acl_shmem_barrier_all() {
    aclshmem_barrier_all();
}

aclrtPhysicalMemProp vmm_mem_prop(int64_t device_id) {
    aclrtPhysicalMemProp prop{};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = ACL_HBM_MEM_HUGE;
    prop.location = aclrtMemLocation{
        static_cast<uint32_t>(device_id), ACL_MEM_LOCATION_TYPE_DEVICE};
    prop.reserve = 0;
    return prop;
}

int64_t acl_vmm_granularity(int64_t device_id) {
    aclrtPhysicalMemProp prop = vmm_mem_prop(device_id);
    size_t gran = 0;
    const aclError rc = aclrtMemGetAllocationGranularity(
        &prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &gran);
    TORCH_CHECK(rc == ACL_SUCCESS && gran > 0,
                "aclrtMemGetAllocationGranularity failed with ", rc,
                " (device_id=", device_id, ")");
    return static_cast<int64_t>(gran);
}

int64_t acl_vmm_malloc_physical(int64_t size, int64_t device_id) {
    TORCH_CHECK(size > 0, "vmm physical size must be positive, got ", size);
    aclrtDrvMemHandle handle = nullptr;
    aclrtPhysicalMemProp prop = vmm_mem_prop(device_id);
    const aclError rc = aclrtMallocPhysical(
        &handle, static_cast<size_t>(size), &prop, 0);
    TORCH_CHECK(rc == ACL_SUCCESS && handle != nullptr,
                "aclrtMallocPhysical(", size, ", device_id=", device_id,
                ") failed with ", rc);
    return reinterpret_cast<int64_t>(handle);
}

void acl_vmm_free_physical(int64_t handle) {
    TORCH_CHECK(handle > 0, "vmm physical handle must be positive, got ", handle);
    const aclError rc =
        aclrtFreePhysical(reinterpret_cast<aclrtDrvMemHandle>(handle));
    TORCH_CHECK(rc == ACL_SUCCESS,
                "aclrtFreePhysical failed with ", rc);
}

int64_t acl_vmm_reserve(int64_t size) {
    TORCH_CHECK(size > 0, "vmm reserve size must be positive, got ", size);
    void* va = nullptr;
    const aclError rc = aclrtReserveMemAddress(&va, static_cast<size_t>(size),
                                               0, nullptr, 0);
    TORCH_CHECK(rc == ACL_SUCCESS && va != nullptr,
                "aclrtReserveMemAddress(", size, ") failed with ", rc);
    return reinterpret_cast<int64_t>(va);
}

void acl_vmm_release(int64_t va) {
    TORCH_CHECK(va > 0, "vmm virtual address must be positive, got ", va);
    const aclError rc =
        aclrtReleaseMemAddress(reinterpret_cast<void*>(va));
    TORCH_CHECK(rc == ACL_SUCCESS,
                "aclrtReleaseMemAddress failed with ", rc);
}

void acl_vmm_map(int64_t va, int64_t size, int64_t handle, int64_t offset) {
    TORCH_CHECK(va > 0 && size > 0 && handle > 0 && offset >= 0,
                "invalid vmm map args: va=", va, " size=", size,
                " handle=", handle, " offset=", offset);
    const aclError rc = aclrtMapMem(
        reinterpret_cast<void*>(va), static_cast<size_t>(size),
        static_cast<size_t>(offset),
        reinterpret_cast<aclrtDrvMemHandle>(handle), 0);
    TORCH_CHECK(rc == ACL_SUCCESS,
                "aclrtMapMem(va=", va, ", size=", size, ", offset=", offset,
                ") failed with ", rc);
}

void acl_vmm_unmap(int64_t va) {
    TORCH_CHECK(va > 0, "vmm virtual address must be positive, got ", va);
    const aclError rc = aclrtUnmapMem(reinterpret_cast<void*>(va));
    TORCH_CHECK(rc == ACL_SUCCESS,
                "aclrtUnmapMem(va=", va, ") failed with ", rc);
}

void acl_vmm_set_access(int64_t va, int64_t size, int64_t device_id) {
    aclrtMemAccessDesc desc{};
    desc.flags = ACL_RT_MEM_ACCESS_FLAGS_READWRITE;
    desc.location = aclrtMemLocation{
        static_cast<uint32_t>(device_id), ACL_MEM_LOCATION_TYPE_DEVICE};
    const aclError rc = aclrtMemSetAccess(
        reinterpret_cast<void*>(va), static_cast<size_t>(size), &desc, 1);
    TORCH_CHECK(rc == ACL_SUCCESS,
                "aclrtMemSetAccess(va=", va, ", size=", size,
                ") failed with ", rc);
}

std::string acl_vmm_export_fabric(int64_t handle) {
    aclrtMemFabricHandle fabric{};
    const aclError rc = aclrtMemExportToShareableHandleV2(
        reinterpret_cast<aclrtDrvMemHandle>(handle),
        ACL_RT_VMM_EXPORT_FLAG_DISABLE_PID_VALIDATION,
        ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, &fabric);
    TORCH_CHECK(rc == ACL_SUCCESS,
                "aclrtMemExportToShareableHandleV2(FABRIC) failed with ", rc);
    return std::string(reinterpret_cast<const char*>(&fabric), sizeof(fabric));
}

std::tuple<int64_t, int64_t, int64_t, int64_t, std::string> acl_vmm_alloc_source(
    int64_t size, int64_t device_id) {
    const int64_t gran = acl_vmm_granularity(device_id);
    TORCH_CHECK(size > 0 && size % gran == 0,
                "vmm source size must be a positive multiple of granularity ",
                gran, ", got ", size);
    // Export once and pass the Fabric V2 handle to SHMEM during registration.
    int64_t handle = 0;
    int64_t va = 0;
    bool mapped = false;
    try {
        handle = acl_vmm_malloc_physical(size, device_id);
        va = acl_vmm_reserve(size);
        acl_vmm_map(va, size, handle, 0);
        mapped = true;
        acl_vmm_set_access(va, size, device_id);
        return {va, handle, 0, size, acl_vmm_export_fabric(handle)};
    } catch (...) {
        if (mapped) {
            try { acl_vmm_unmap(va); } catch (...) {}
        }
        if (va != 0) {
            try { acl_vmm_release(va); } catch (...) {}
        }
        if (handle != 0) {
            try { acl_vmm_free_physical(handle); } catch (...) {}
        }
        throw;
    }
}

void acl_vmm_free_source(int64_t va, int64_t handle) {
    // Release the mapping before the physical allocation.
    // Attempt every cleanup step even if unmapping fails. Report the error
    // after releasing the reserved address and the physical handle.
    std::string error;
    try {
        acl_vmm_unmap(va);
    } catch (const std::exception& e) {
        error += "unmap: ";
        error += e.what();
        error += "; ";
    }
    try {
        acl_vmm_release(va);
    } catch (const std::exception& e) {
        error += "release: ";
        error += e.what();
        error += "; ";
    }
    try {
        acl_vmm_free_physical(handle);
    } catch (const std::exception& e) {
        error += "free_physical: ";
        error += e.what();
        error += "; ";
    }
    if (!error.empty()) {
        TORCH_CHECK(false, "acl_vmm_free_source partially failed: ", error);
    }
}

// ================================================================
// shmem buffer-heap
// ================================================================

int64_t acl_shmem_get_buffer_ptr(int64_t local_va) {
    void* sym = aclshmemx_get_buffer_ptr(reinterpret_cast<void*>(local_va));
    if (sym == nullptr) {
        return 0;
    }
    return reinterpret_cast<int64_t>(sym);
}

// Both bootstrap methods register the same VMM descriptors.
static int init_with_buffers_impl(
    InitPath path,
    aclshmemx_bootstrap_t bootstrap_flags,
    int my_pe,
    int n_pes,
    int64_t tail_bytes,
    int data_op_engine_type,
    const std::string& ip_port,
    const std::string& uid_bytes,
    const std::vector<std::tuple<int64_t, int64_t, int64_t, std::string>>& descriptors,
    int device_id,
    bool enable_udma,
    uint32_t qp_count,
    bool prefetch_overlap) {
    const auto layout = MakeUdmaQpLayout(enable_udma, qp_count, prefetch_overlap);
    std::lock_guard<std::mutex> lock(g_state_mutex);
    if (!acquire_init_path(path)) {
        TORCH_CHECK(SameUdmaQpLayout(layout, g_udma_qp_layout),
                    "SHMEM already initialized with a different UDMA QP layout; restart required");
        return 0;
    }
    TORCH_CHECK(n_pes > 0 && my_pe >= 0 && my_pe < n_pes,
                "invalid shmem init args: my_pe=", my_pe, " n_pes=", n_pes);
    TORCH_CHECK(tail_bytes >= 0,
                "tail_bytes must be non-negative, got ", tail_bytes);
    TORCH_CHECK(enable_udma ==
                    ((data_op_engine_type & ACLSHMEM_DATA_OP_UDMA) != 0),
                "enable_udma must match the UDMA data-op engine flag");
    TORCH_CHECK(!prefetch_overlap || enable_udma,
                "prefetch_overlap requires enable_udma=True");
    TORCH_CHECK(!descriptors.empty(),
                "buffer-backed shmem init requires at least one descriptor");
    if (bootstrap_flags == ACLSHMEMX_INIT_WITH_DEFAULT) {
        TORCH_CHECK(!ip_port.empty(),
                    "ip_port must be provided for IP-port buffer-backed shmem init");
        TORCH_CHECK(ip_port.size() + 1 <= ACLSHMEM_MAX_IP_PORT_LEN,
                    "ip_port too long: ", ip_port);
    } else {
        TORCH_CHECK(uid_bytes.size() == sizeof(aclshmemx_uniqueid_t),
                    "uid_bytes size (", uid_bytes.size(),
                    ") != sizeof(aclshmemx_uniqueid_t) (",
                    sizeof(aclshmemx_uniqueid_t), ")");
    }
    ensure_acl_ready(device_id);

    // Keep UID storage alive until ACLSHMEM has copied the attributes.  The
    // SHMEM setter stores the pointer in attr.comm_args instead of copying it.
    aclshmemx_uniqueid_t uid{};
    aclshmemx_uniqueid_t default_uid{};
    aclshmemx_init_attr_t attr{}; // Keep the versioned option defaults.
    if (bootstrap_flags == ACLSHMEMX_INIT_WITH_UNIQUEID) {
        std::memcpy(&uid, uid_bytes.data(), sizeof(uid));
        int rc = aclshmemx_set_attr_uniqueid_args(
            my_pe, n_pes, tail_bytes, &uid, &attr);
        TORCH_CHECK(rc == 0, "aclshmemx_set_attr_uniqueid_args failed with ", rc);
    } else {
        // The config store uses attr.ip_port and needs no UID in comm_args.
        attr.my_pe = my_pe;
        attr.n_pes = n_pes;
        attr.local_mem_size = static_cast<uint64_t>(tail_bytes);
        std::copy_n(ip_port.data(), ip_port.size(), attr.ip_port);
        attr.ip_port[ip_port.size()] = '\0';
        attr.comm_args = nullptr;
    }
    attr.option_attr.data_op_engine_type =
        static_cast<data_op_engine_type_t>(data_op_engine_type);

    std::vector<aclshmemx_buffer_optional_attr_t> optional_attrs(descriptors.size());
    std::vector<aclshmemx_buffer_desc_t> native_buffers(descriptors.size());
    // Keep the handles alive until SHMEM copies the descriptors during initialization.
    std::vector<aclrtMemFabricHandle> fabric_handles(descriptors.size());
    for (size_t i = 0; i < descriptors.size(); ++i) {
        const int64_t addr = std::get<0>(descriptors[i]);
        const int64_t size = std::get<1>(descriptors[i]);
        const int64_t mem_handle = std::get<2>(descriptors[i]);
        const std::string& fabric_bytes = std::get<3>(descriptors[i]);
        TORCH_CHECK(addr > 0 && size > 0,
                    "descriptor[", i, "] requires a non-null addr and positive size");
        if (!fabric_bytes.empty()) {
            TORCH_CHECK(fabric_bytes.size() == sizeof(aclrtMemFabricHandle),
                        "descriptor[", i, "] fabric handle bytes size (",
                        fabric_bytes.size(), ") != sizeof(aclrtMemFabricHandle) (",
                        sizeof(aclrtMemFabricHandle), ")");
            std::memcpy(&fabric_handles[i], fabric_bytes.data(),
                        sizeof(aclrtMemFabricHandle));
        }

        auto& nb = native_buffers[i];
        nb.addr = reinterpret_cast<void*>(addr);
        nb.size = static_cast<uint64_t>(size);
        if (mem_handle != 0 || !fabric_bytes.empty()) {
            auto& optional = optional_attrs[i];
            optional.mem_handle = reinterpret_cast<aclshmemx_drv_mem_handle_t>(
                static_cast<uintptr_t>(mem_handle));
            if (!fabric_bytes.empty()) {
                // Supplying the handle avoids exporting the allocation again.
                optional.fabric_handle = &fabric_handles[i];
            }
            nb.optional_attr = &optional;
        } else {
            // With only a VA, SHMEM retains the allocation handle itself.
            nb.optional_attr = nullptr;
        }
    }

    bool qp_configured = false;
    if (enable_udma && layout.qp_count > 0) {
        int qp_rc = aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, layout.qp_count);
        TORCH_CHECK(qp_rc == 0,
                    "aclshmemx_set_qp_num failed with ", qp_rc,
                    " (qp_count=", layout.qp_count, ")");
        qp_configured = true;
        // UDMA requires comm_args to be a valid pointer (even for DEFAULT bootstrap).
        if (attr.comm_args == nullptr) {
            attr.comm_args = &default_uid;
        }
    }

    int init_rc = 0;
    try {
        init_rc = aclshmemx_init_attr_with_buffers(
            bootstrap_flags, &attr, native_buffers.data(), native_buffers.size());
        TORCH_CHECK(init_rc == 0,
                    "aclshmemx_init_attr_with_buffers failed with ", init_rc,
                    " (my_pe=", my_pe, ", n_pes=", n_pes, ", buffers=",
                    native_buffers.size(), ")");
    } catch (...) {
        if (qp_configured) {
            (void)aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1);
        }
        throw;
    }
    g_udma_qp_layout = layout;
    g_init_path = path;
    return init_rc;
}

int acl_shmem_init_with_buffers(
    int my_pe, int n_pes, int64_t tail_bytes, int data_op_engine_type,
    const std::string& uid_bytes,
    const std::vector<std::tuple<int64_t, int64_t, int64_t, std::string>>& descriptors,
    int device_id, bool enable_udma, uint32_t qp_count, bool prefetch_overlap) {
    return init_with_buffers_impl(
        InitPath::BUFFERED, ACLSHMEMX_INIT_WITH_UNIQUEID, my_pe, n_pes,
        tail_bytes, data_op_engine_type, /*ip_port=*/"", uid_bytes,
        descriptors, device_id, enable_udma, qp_count, prefetch_overlap);
}

int acl_shmem_init_with_buffers_ip_port(
    int my_pe, int n_pes, int64_t tail_bytes, int data_op_engine_type,
    const std::string& ip_port,
    const std::vector<std::tuple<int64_t, int64_t, int64_t, std::string>>& descriptors,
    int device_id, bool enable_udma, uint32_t qp_count, bool prefetch_overlap) {
    return init_with_buffers_impl(
        InitPath::BUFFERED_IPP, ACLSHMEMX_INIT_WITH_DEFAULT, my_pe, n_pes,
        tail_bytes, data_op_engine_type, ip_port, /*uid_bytes=*/"",
        descriptors, device_id, enable_udma, qp_count, prefetch_overlap);
}

TORCH_LIBRARY_FRAGMENT(_moonep_runtime, library) {
    library.def("communication_state() -> (int, int, int, int)", []() {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        TORCH_CHECK(aclshmemx_init_status() == ACLSHMEM_STATUS_IS_INITIALIZED &&
                        g_finalize_failure_rc == 0,
                    "Initialize MoonEP SHMEM before using a communication operator");
        return std::make_tuple(int64_t{aclshmem_my_pe()}, int64_t{aclshmem_n_pes()},
                               int64_t{g_udma_qp_layout.dispatch_qp_count}, int64_t{g_udma_qp_layout.prefetch_qp});
    });
}

std::vector<int64_t> acl_shmem_plan_udma_qp_layout(
    bool enable_udma, uint32_t qp_count, bool prefetch_overlap) {
    const auto layout = MakeUdmaQpLayout(enable_udma, qp_count, prefetch_overlap);
    return {layout.qp_count, layout.dispatch_qp_count, layout.prefetch_qp};
}

std::vector<int64_t> acl_shmem_udma_qp_layout() {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    TORCH_CHECK(g_init_path == InitPath::BUFFERED || g_init_path == InitPath::BUFFERED_IPP,
                "Buffer-backed SHMEM is not initialized");
    return {g_udma_qp_layout.qp_count, g_udma_qp_layout.dispatch_qp_count,
            g_udma_qp_layout.prefetch_qp};
}

}  // namespace ascend_moonep
