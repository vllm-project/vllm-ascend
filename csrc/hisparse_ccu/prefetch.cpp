// SPDX-License-Identifier: Apache-2.0
#include <acl/acl.h>
#include <ccu_memcpy.h>
#include <pybind11/pybind11.h>
#include <atomic>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <thread>
#include <vector>

void Pack(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t, uint32_t);
void Wait(uintptr_t, uintptr_t, uintptr_t);

namespace {
constexpr size_t ROW_BYTES = 656;
constexpr size_t FOLLOWERS = 3;

void Check(int status, const char* operation) {
  if (status != 0) {
    throw std::runtime_error(std::string(operation) + " failed with " + std::to_string(status));
  }
}

struct Layer {
  CcuMemHandle host;
  CcuMemHandle hot;
  const uint8_t* src;
  uint8_t* dst;
  size_t rows;
  size_t block;
  size_t stride;
  void* ready;
  std::vector<uint64_t> stamps;
};

struct Group {
  uint8_t* flag;
  uint64_t* header;
  void* generation;
  size_t capacity;
  uint64_t seen = 0;
  std::vector<Layer> layers;
};

// One rank-local submission stream and one poller, independent of the number of layers.
class Prefetch {
 public:
  Prefetch() {
    CcuConfig config{};
    Check(ccuGetDefaultConfig(&config), "ccuGetDefaultConfig");
    config.backend = CCU_BACKEND_READWRITE;
    config.dieMask = 3;
    config.portMode = CCU_PORT_DUAL;
    Check(ccuConfigure(&config), "ccuConfigure");
    Check(aclrtGetCurrentContext(&context_), "aclrtGetCurrentContext");
    Check(aclrtCreateStream(&stream_), "aclrtCreateStream");
  }

  ~Prefetch() {
    stop_ = true;
    if (worker_.joinable()) {
      worker_.join();
    }
    aclrtSynchronizeStream(stream_);
    for (auto& entry : pools_) {
      ccuMemUnregister(entry.second);
    }
    ccuUnregisterKernel();
    aclrtDestroyStream(stream_);
  }

  void AddGroup(uintptr_t mailbox, uintptr_t generation, size_t capacity) {
    if (worker_.joinable() || !capacity || !mailbox || !generation) {
      throw std::invalid_argument("Invalid CCU group");
    }
    groups_.push_back({reinterpret_cast<uint8_t*>(mailbox), reinterpret_cast<uint64_t*>(mailbox + 64),
                       reinterpret_cast<void*>(generation), capacity});
    if (pairs_.size() < capacity) {
      pairs_.resize(capacity);
    }
  }

  void AddLayer(uintptr_t pool, size_t bytes, uintptr_t host, size_t rows, uintptr_t slab, size_t slabBytes,
                uintptr_t hot, size_t pages, size_t stride, size_t block, uintptr_t ready) {
    if (worker_.joinable() || groups_.empty() || !pages || !block || !rows || !ready || host < pool ||
        host - pool > bytes || rows > (bytes - (host - pool)) / ROW_BYTES || hot < slab || hot - slab > slabBytes ||
        block > stride / ROW_BYTES || block > (slabBytes - (hot - slab)) / ROW_BYTES ||
        pages - 1 > (slabBytes - (hot - slab) - block * ROW_BYTES) / stride) {
      throw std::invalid_argument("Invalid HiSparse CCU cache view");
    }
    // HMA interleaves layers inside one slab. Register each backing allocation only once.
    auto& src = pools_[pool];
    if (!src) {
      Check(ccuMemAttach(reinterpret_cast<void*>(pool), bytes, nullptr, &src), "ccuMemAttach");
    }
    auto& dst = pools_[slab];
    if (!dst) {
      Check(ccuMemRegister(reinterpret_cast<void*>(slab), slabBytes, CCU_MEM_DEVICE, &dst), "ccuMemRegister");
    }
    groups_.back().layers.push_back({src, dst, reinterpret_cast<const uint8_t*>(host), reinterpret_cast<uint8_t*>(hot),
                                     rows, block, stride, reinterpret_cast<void*>(ready),
                                     std::vector<uint64_t>(pages * block)});
  }

  void Start() {
    if (worker_.joinable() || groups_.empty()) {
      throw std::logic_error("Invalid CCU poller state");
    }
    for (const auto& group : groups_) {
      if (group.layers.size() != FOLLOWERS) {
        throw std::logic_error("Expected three HiSparse followers");
      }
    }
    worker_ = std::thread(&Prefetch::Run, this);
  }

 private:
  void Submit(Group& group) {
    uint64_t generation = __atomic_load_n(group.header, __ATOMIC_ACQUIRE);
    uint64_t count = group.header[1];
    if (generation != group.seen + 1 || count > group.capacity) {
      throw std::runtime_error("Invalid CCU plan header");
    }
    const auto* indices = reinterpret_cast<const int32_t*>(group.header + 8);
    for (auto& layer : group.layers) {
      // Submit the nearest follower before constructing the next descriptor list.
      for (size_t i = 0; i < count; ++i) {
        size_t src = indices[2 * i];
        size_t dst = indices[2 * i + 1];
        if (src >= layer.rows || dst >= layer.stamps.size() || layer.stamps[dst] == generation) {
          throw std::runtime_error("Invalid or duplicate CCU row");
        }
        layer.stamps[dst] = generation;
        pairs_[i] = {layer.src + src * ROW_BYTES,
                     layer.dst + (dst / layer.block) * layer.stride + (dst % layer.block) * ROW_BYTES, ROW_BYTES};
      }
      if (count) {
        CcuTaskConfig task{};
        task.portMode = CCU_PORT_DUAL;
        task.totalBytes = count * ROW_BYTES;
        Check(ccuMemcpyAsync(layer.host, layer.hot, pairs_.data(), count, ACL_MEMCPY_HOST_TO_DEVICE, stream_, &task),
              "ccuMemcpyAsync");
        CcuTaskStats stats{};
        Check(ccuGetTaskStats(&stats), "ccuGetTaskStats");
        if (stats.backend != CCU_BACKEND_READWRITE || stats.portMode != CCU_PORT_DUAL || stats.dieMask != 3 ||
            !stats.rwAvailable || stats.payloadBytes != task.totalBytes) {
          throw std::runtime_error("Expected dual-port CCU Read/Write");
        }
      }
      // V7 rejoins the submission stream. Publish completion even for an empty plan.
      Check(aclrtMemcpyAsync(layer.ready, 8, group.generation, 8, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_),
            "aclrtMemcpyAsync");
    }
    group.seen = generation;
  }

  void Run() try {
    Check(aclrtSetCurrentContext(context_), "aclrtSetCurrentContext");
    while (!stop_) {
      for (auto& group : groups_) {
        // URMA publishes one byte after the body so a torn 64-bit carry cannot wake us.
        if (__atomic_load_n(group.flag, __ATOMIC_ACQUIRE) != static_cast<uint8_t>(group.seen)) {
          Submit(group);
        }
      }
      asm volatile("yield");
    }
  } catch (const std::exception& error) {
    // A captured wait is already outstanding. Never acknowledge a partial KV transfer.
    std::fprintf(stderr, "HiSparse CCU submission failed: %s (%s)\n", error.what(), ccuGetLastError());
    std::terminate();
  }

  aclrtContext context_{};
  aclrtStream stream_{};
  std::map<uintptr_t, CcuMemHandle> pools_;
  std::vector<Group> groups_;
  std::vector<CcuMemcpyDesc> pairs_;
  std::thread worker_;
  std::atomic<bool> stop_{false};
};
}  // namespace

PYBIND11_MODULE(_hisparse_ccu, module) {
  pybind11::class_<Prefetch>(module, "Prefetch")
      .def(pybind11::init<>())
      .def("add_group", &Prefetch::AddGroup)
      .def("add_layer", &Prefetch::AddLayer)
      .def("start", &Prefetch::Start);
  module.def("pack", &Pack);
  module.def("wait", &Wait);
}
