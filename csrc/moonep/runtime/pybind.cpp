#include <torch/extension.h>

#include "acl_shared_buffer.h"
#include "shmem.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "MoonEP NPU symmetric-memory extension (shmem C++ backend)";
    m.attr("SHMEM_BUFFER_DESC_ABI_BYTES") =
        py::int_(sizeof(aclshmemx_buffer_desc_t));
    m.attr("SHMEM_BUFFER_OPTIONAL_ATTR_ABI_BYTES") =
        py::int_(sizeof(aclshmemx_buffer_optional_attr_t));

    using py::arg;

    m.def("acl_shmem_finalize", &ascend_moonep::acl_shmem_finalize,
          py::call_guard<py::gil_scoped_release>(), "Finalize ACLSHMEM");

    // Rank 0 generates a UID for the buffer-backed bootstrap.
    // A UID is arbitrary binary data. Converting std::string to str would decode it as UTF-8.
    m.def("acl_shmem_get_unique_id",
          []() { return py::bytes(ascend_moonep::acl_shmem_get_unique_id()); },
          "Generate a UID on rank 0 (raw bytes for dist broadcast)");

    m.def("acl_shmem_barrier_all", &ascend_moonep::acl_shmem_barrier_all,
          py::call_guard<py::gil_scoped_release>(),
          "Global shmem barrier (waits for all ranks + pending RMA)");

    m.def("acl_vmm_granularity", &ascend_moonep::acl_vmm_granularity,
          arg("device_id"), "VMM minimum allocation granularity (bytes)");
    m.def("acl_vmm_reserve", &ascend_moonep::acl_vmm_reserve,
          arg("size"), "Reserve a contiguous virtual address range");
    m.def("acl_vmm_release", &ascend_moonep::acl_vmm_release,
          arg("va"), "Release a reserved virtual address range");
    m.def("acl_vmm_map", &ascend_moonep::acl_vmm_map,
          arg("va"), arg("size"), arg("handle"), arg("offset"),
          "Map a physical handle (or subrange) into a reserved VA");
    m.def("acl_vmm_unmap", &ascend_moonep::acl_vmm_unmap,
          arg("va"), "Unmap the backing of a VA range");
    m.def("acl_vmm_set_access", &ascend_moonep::acl_vmm_set_access,
          arg("va"), arg("size"), arg("device_id"),
          "Set read/write access on a mapped VA range");
    m.def("acl_vmm_alloc_source",
          [](int64_t size, int64_t device_id) {
              auto [va, handle, reserved, sz, fabric] =
                  ascend_moonep::acl_vmm_alloc_source(size, device_id);
              return py::make_tuple(va, handle, reserved, sz, py::bytes(fabric));
          },
          arg("size"), arg("device_id"),
          "Allocate a VMM source (source_va + mem handle + reserved + size + fabric bytes)");
    m.def("acl_vmm_free_source", &ascend_moonep::acl_vmm_free_source,
          arg("va"), arg("handle"),
          "Free a VMM source (unmap -> release -> free_physical)");

    m.def("acl_shmem_get_buffer_ptr", &ascend_moonep::acl_shmem_get_buffer_ptr,
          arg("local_va"),
          "Translate a registered local VA to its local symmetric address (0 if unregistered)");
    m.def("acl_shmem_init_with_buffers",
          &ascend_moonep::acl_shmem_init_with_buffers,
          py::call_guard<py::gil_scoped_release>(),
          arg("my_pe"), arg("n_pes"), arg("tail_bytes"),
          arg("data_op_engine_type"), arg("uid_bytes"), arg("descriptors"),
          arg("device_id") = -1,
          arg("enable_udma") = false, arg("qp_count") = 0,
          arg("prefetch_overlap") = false,
          "Initialize ACLSHMEM with caller-mapped VMM buffers "
          "(UID bootstrap)");
    m.def("acl_shmem_init_with_buffers_ip_port",
          &ascend_moonep::acl_shmem_init_with_buffers_ip_port,
          py::call_guard<py::gil_scoped_release>(),
          arg("my_pe"), arg("n_pes"), arg("tail_bytes"),
          arg("data_op_engine_type"), arg("ip_port"), arg("descriptors"),
          arg("device_id") = -1,
          arg("enable_udma") = false, arg("qp_count") = 0,
          arg("prefetch_overlap") = false,
          "Initialize ACLSHMEM with caller-mapped VMM buffers via ip_port/DEFAULT "
          "bootstrap (multi-node)");
    m.def("acl_shmem_plan_udma_qp_layout",
          &ascend_moonep::acl_shmem_plan_udma_qp_layout,
          arg("enable_udma"), arg("qp_count"), arg("prefetch_overlap"),
          "Plan UDMA queues without initializing SHMEM or an NPU");
    m.def("acl_shmem_udma_qp_layout", &ascend_moonep::acl_shmem_udma_qp_layout,
          "Return initialized [allocated QPs, dispatch QPs, prefetch QP]");
}
