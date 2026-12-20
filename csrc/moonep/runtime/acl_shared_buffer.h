#pragma once

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>
#include "ascend_moonep/udma_qp_layout.h"

namespace ascend_moonep {

int acl_shmem_finalize();

// Generate bootstrap bytes on rank 0 for broadcast to the SHMEM group.
std::string acl_shmem_get_unique_id();

// Wait for all SHMEM ranks and outstanding remote memory operations.
void acl_shmem_barrier_all();

// VMM handles cross the Python boundary as opaque integers.
int64_t acl_vmm_granularity(int64_t device_id);
int64_t acl_vmm_malloc_physical(int64_t size, int64_t device_id);
void acl_vmm_free_physical(int64_t handle);
int64_t acl_vmm_reserve(int64_t size);
void acl_vmm_release(int64_t va);
void acl_vmm_map(int64_t va, int64_t size, int64_t handle, int64_t offset);
void acl_vmm_unmap(int64_t va);
void acl_vmm_set_access(int64_t va, int64_t size, int64_t device_id);
// Export the raw 64-byte Fabric V2 handle for SHMEM registration.
std::string acl_vmm_export_fabric(int64_t handle);
// Return (source_va, mem_handle, reserved, size, fabric_bytes).
// Roll back the allocation and mapping on failure.
std::tuple<int64_t, int64_t, int64_t, int64_t, std::string> acl_vmm_alloc_source(
    int64_t size, int64_t device_id);
void acl_vmm_free_source(int64_t va, int64_t handle);

// Translate a registered VA to its local symmetric address, or zero if unregistered.
int64_t acl_shmem_get_buffer_ptr(int64_t local_va);
// Each descriptor holds (addr, size, mem_handle, fabric_bytes). With only an
// address and size, SHMEM retains the allocation handle from the mapping.
// All ranks must share a UID or connect to the same config store.
int acl_shmem_init_with_buffers(
    int my_pe, int n_pes, int64_t tail_bytes, int data_op_engine_type,
    const std::string& uid_bytes,
    const std::vector<std::tuple<int64_t, int64_t, int64_t, std::string>>& descriptors,
    int device_id, bool enable_udma = false, uint32_t qp_count = 0,
    bool prefetch_overlap = false);
int acl_shmem_init_with_buffers_ip_port(
    int my_pe, int n_pes, int64_t tail_bytes, int data_op_engine_type,
    const std::string& ip_port,
    const std::vector<std::tuple<int64_t, int64_t, int64_t, std::string>>& descriptors,
    int device_id, bool enable_udma = false, uint32_t qp_count = 0,
    bool prefetch_overlap = false);
std::vector<int64_t> acl_shmem_plan_udma_qp_layout(
    bool enable_udma, uint32_t qp_count, bool prefetch_overlap);
std::vector<int64_t> acl_shmem_udma_qp_layout();
}
