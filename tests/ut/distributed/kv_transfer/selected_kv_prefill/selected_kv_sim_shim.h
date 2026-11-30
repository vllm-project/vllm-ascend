// SPDX-License-Identifier: Apache-2.0
#pragma once

inline bool IsExpectedDevice(const at::Tensor& t) { return t.device().is_cpu(); }

inline void OnSimBasesExported(const std::unordered_map<uint64_t, uint64_t>& mapped, uint64_t span) {
  for (const auto& kv : mapped) {
    if (kv.second != 0ULL) {
      AscendC::RegisterPersistentRegion(reinterpret_cast<void*>(static_cast<uintptr_t>(kv.second)),
                                        static_cast<size_t>(span));
    }
  }
}

template <typename Fn>
void Dispatch(const char*, const at::Tensor&, std::vector<at::Tensor> keep, Fn launch) {
  AscendC::ScopedCallRegions regions;
  for (const auto& t : keep) {
    regions.Add(t.data_ptr(), StorageAvailBytes(t, "Sim buffer storage out of bounds"));
  }
  launch(reinterpret_cast<void*>(1), keep);
}

#define SELECTED_KV_SIM_EXTRA_EXPORTS                           \
  SIM_EXPORT void selected_kv_sim_set_mapper(HybmMapperFn fn) { \
    void* toClose = nullptr;                                    \
    {                                                           \
      auto& st = HybmState();                                   \
      std::lock_guard<std::mutex> lock(st.mu);                  \
      toClose = st.handle;                                      \
      st.handle = nullptr;                                      \
      st.mapper = fn;                                           \
    }                                                           \
    if (toClose != nullptr) {                                   \
      dlclose(toClose);                                         \
    }                                                           \
  }
