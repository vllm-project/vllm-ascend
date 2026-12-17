#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_res.h>

#include <c10/core/DeviceGuard.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace py = pybind11;

#define SYMM_ACL_CHECK(cmd)                                                     \
  do {                                                                          \
    const aclError _err = (cmd);                                                \
    TORCH_CHECK(_err == ACL_SUCCESS, #cmd " failed with aclError=",             \
                static_cast<int>(_err));                                        \
  } while (0)

#define SYMM_HCCL_CHECK(cmd)                                                    \
  do {                                                                          \
    const HcclResult _res = (cmd);                                              \
    TORCH_CHECK(_res == HCCL_SUCCESS, #cmd " failed: ",                         \
                static_cast<int>(_res), " (", HcclGetErrorString(_res), ")");   \
  } while (0)

namespace {

class HCCLSymmetricBuffer {
 public:
  void* buffer = nullptr;
  std::vector<uint64_t> peer_ptrs;

 private:
  std::string group_name;
  HcclComm comm = nullptr;
  HcclMemHandle memory_handle = nullptr;
  uint32_t rank_idx = 0;
  uint32_t num_ranks = 0;
  uint64_t num_bytes = 0;
  bool leased = false;
  std::string memory_tag;

  struct Pool {
    std::mutex mutex;
    std::vector<HCCLSymmetricBuffer*> buffers;
  };

 public:
  static std::shared_ptr<HCCLSymmetricBuffer> acquire(
      const std::string& group_name,
      uint32_t rank_idx,
      uint32_t num_ranks,
      uint64_t num_bytes) {
    TORCH_CHECK(num_bytes > 0, "num_bytes must be > 0");
    TORCH_CHECK(num_ranks > 0 && rank_idx < num_ranks, "invalid rank_idx/num_ranks");

    HcclComm comm = nullptr;
    SYMM_HCCL_CHECK(HcclCommGetHandleWithName(group_name.c_str(), &comm));
    auto& pool = get_pool();
    std::lock_guard<std::mutex> lock(pool.mutex);
    HCCLSymmetricBuffer* selected = nullptr;
    for (auto* candidate : pool.buffers) {
      if (candidate->leased || candidate->group_name != group_name ||
          candidate->comm != comm || candidate->rank_idx != rank_idx ||
          candidate->num_ranks != num_ranks || candidate->num_bytes < num_bytes) {
        continue;
      }
      if (selected == nullptr || candidate->num_bytes < selected->num_bytes) {
        selected = candidate;
      }
    }
    if (selected == nullptr) {
      selected = new HCCLSymmetricBuffer(group_name, comm, rank_idx, num_ranks, num_bytes);
      pool.buffers.push_back(selected);
    } else {
      SYMM_ACL_CHECK(aclrtMemset(selected->buffer, num_bytes, 0, num_bytes));
    }
    selected->leased = true;
    return std::shared_ptr<HCCLSymmetricBuffer>(selected, [](HCCLSymmetricBuffer* buf) {
      auto& p = HCCLSymmetricBuffer::get_pool();
      std::lock_guard<std::mutex> g(p.mutex);
      buf->leased = false;
    });
  }

  HCCLSymmetricBuffer(const HCCLSymmetricBuffer&) = delete;
  HCCLSymmetricBuffer& operator=(const HCCLSymmetricBuffer&) = delete;

 private:
  HCCLSymmetricBuffer(
      const std::string& group_name,
      HcclComm comm,
      uint32_t rank_idx,
      uint32_t num_ranks,
      uint64_t num_bytes)
      : peer_ptrs(num_ranks, 0),
        group_name(group_name),
        comm(comm),
        rank_idx(rank_idx),
        num_ranks(num_ranks),
        num_bytes(num_bytes) {
    SYMM_ACL_CHECK(aclrtMalloc(&buffer, num_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    SYMM_ACL_CHECK(aclrtMemset(buffer, num_bytes, 0, num_bytes));

    CommMem memory{};
    memory.type = COMM_MEM_TYPE_DEVICE;
    memory.addr = buffer;
    memory.size = num_bytes;

    static std::atomic<uint32_t> next_tag_idx{0};
    memory_tag = "dsv41_tp_symm_" + std::to_string(next_tag_idx.fetch_add(1));
    SYMM_HCCL_CHECK(HcclCommMemReg(comm, memory_tag.c_str(), &memory, &memory_handle));

    peer_ptrs[rank_idx] = reinterpret_cast<uint64_t>(buffer);
    if (num_ranks == 1) {
      return;
    }

    uint32_t* layers = nullptr;
    uint32_t num_layers = 0;
    SYMM_HCCL_CHECK(HcclRankGraphGetLayers(comm, &layers, &num_layers));
    TORCH_CHECK(num_layers > 1, "UBMEM requires network layer 1; got ", num_layers, " layers");
    const uint32_t layer = layers[1];

    std::vector<HcclChannelDesc> descriptors;
    descriptors.reserve(num_ranks - 1);
    for (uint32_t peer_rank_idx = 0; peer_rank_idx < num_ranks; ++peer_rank_idx) {
      if (peer_rank_idx == rank_idx) {
        continue;
      }
      descriptors.push_back(make_peer_descriptor(comm, layer, rank_idx, peer_rank_idx, &memory_handle));
    }

    std::vector<ChannelHandle> channels(descriptors.size(), 0);
    SYMM_HCCL_CHECK(HcclChannelAcquire(
        comm,
        CommEngine::COMM_ENGINE_AIV,
        descriptors.data(),
        static_cast<uint32_t>(descriptors.size()),
        channels.data()));

    for (size_t idx = 0; idx < descriptors.size(); ++idx) {
      uint32_t num_remote_memories = 0;
      CommMem* remote_memories = nullptr;
      char** memory_tags = nullptr;
      SYMM_HCCL_CHECK(HcclChannelGetRemoteMems(
          comm,
          channels[idx],
          &num_remote_memories,
          &remote_memories,
          &memory_tags));
      TORCH_CHECK(num_remote_memories > 0 && remote_memories != nullptr && memory_tags != nullptr,
                  "HcclChannelGetRemoteMems returned empty result");
      bool found = false;
      for (uint32_t m_idx = 0; m_idx < num_remote_memories; ++m_idx) {
        if (memory_tags[m_idx] == nullptr || memory_tag != memory_tags[m_idx]) {
          continue;
        }
        TORCH_CHECK(remote_memories[m_idx].size == num_bytes, "remote memory size mismatch");
        peer_ptrs[descriptors[idx].remoteRank] = reinterpret_cast<uint64_t>(remote_memories[m_idx].addr);
        found = true;
        break;
      }
      TORCH_CHECK(found, "remote memory tag not found: ", memory_tag);
    }
  }

  static Pool& get_pool() {
    static auto* pool = new Pool;
    return *pool;
  }

  static HcclChannelDesc make_peer_descriptor(
      HcclComm comm,
      uint32_t layer,
      uint32_t rank_idx,
      uint32_t peer_rank_idx,
      HcclMemHandle* mem_handle) {
    CommLink* links = nullptr;
    uint32_t num_links = 0;
    SYMM_HCCL_CHECK(HcclRankGraphGetLinks(comm, layer, rank_idx, peer_rank_idx, &links, &num_links));
    for (uint32_t link_idx = 0; link_idx < num_links; ++link_idx) {
      const auto& link = links[link_idx];
      if (link.linkAttr.linkProtocol != COMM_PROTOCOL_UB_MEM) {
        continue;
      }
      HcclChannelDesc descriptor;
      SYMM_HCCL_CHECK(HcclChannelDescInit(&descriptor, 1));
      descriptor.remoteRank = peer_rank_idx;
      descriptor.channelProtocol = link.linkAttr.linkProtocol;
      descriptor.localEndpoint.protocol = link.srcEndpointDesc.protocol;
      descriptor.localEndpoint.commAddr = link.srcEndpointDesc.commAddr;
      descriptor.localEndpoint.loc = link.srcEndpointDesc.loc;
      descriptor.remoteEndpoint.protocol = link.dstEndpointDesc.protocol;
      descriptor.remoteEndpoint.commAddr = link.dstEndpointDesc.commAddr;
      descriptor.remoteEndpoint.loc = link.dstEndpointDesc.loc;
      descriptor.notifyNum = 3;
      descriptor.memHandles = mem_handle;
      descriptor.memHandleNum = 1;
      return descriptor;
    }
    TORCH_CHECK(false, "No UBMEM link from rank ", rank_idx, " to peer ", peer_rank_idx,
                " on layer ", layer, " (", num_links, " links)");
    return {};
  }
};

struct SymmBuffer {
  torch::Tensor buffer;
  torch::Tensor buffer_offsets;
  std::vector<int64_t> buffer_ptrs;

  SymmBuffer(uint32_t rank_idx, uint32_t num_ranks, const std::string& hccl_group_name, int64_t num_bytes) {
    TORCH_CHECK(num_bytes > 0 && num_ranks > 0 && rank_idx < num_ranks, "invalid SymmBuffer args");
    auto allocation = HCCLSymmetricBuffer::acquire(hccl_group_name, rank_idx, num_ranks, static_cast<uint64_t>(num_bytes));
    int32_t device_idx = 0;
    SYMM_ACL_CHECK(aclrtGetDevice(&device_idx));
    const c10::Device device(c10::DeviceType::PrivateUse1, device_idx);
    buffer_ptrs.reserve(allocation->peer_ptrs.size());
    for (uint64_t p : allocation->peer_ptrs) {
      buffer_ptrs.push_back(static_cast<int64_t>(p));
    }
    buffer_offsets = torch::tensor(buffer_ptrs, torch::TensorOptions().dtype(torch::kInt64))
                         .sub_(buffer_ptrs[rank_idx])
                         .to(device);
    buffer = torch::from_blob(
        allocation->buffer,
        {num_bytes},
        [allocation, device, offsets = buffer_offsets](void*) {
          const c10::DeviceGuard guard(device);
          (void)aclrtSynchronizeDevice();
        },
        torch::TensorOptions().dtype(torch::kInt8).device(device));
  }
};

}  // namespace

PYBIND11_MODULE(_symm_buffer_ext, m) {
  py::class_<SymmBuffer>(m, "SymmBuffer")
      .def(py::init<uint32_t, uint32_t, const std::string&, int64_t>(),
           py::arg("rank_idx"),
           py::arg("num_ranks"),
           py::arg("hccl_group_name"),
           py::arg("num_bytes"))
      .def_readonly("buffer", &SymmBuffer::buffer)
      .def_readonly("buffer_offsets", &SymmBuffer::buffer_offsets)
      .def_readonly("buffer_ptrs", &SymmBuffer::buffer_ptrs);
}
