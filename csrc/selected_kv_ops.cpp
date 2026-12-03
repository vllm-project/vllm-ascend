// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <dlfcn.h>
#include <torch/library.h>
#include <cstdint>
#include <initializer_list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef SELECTED_KV_HOST_SIM
  #include "kernel_operator.h"
  #define SELECTED_KV_BACKEND CPU
  #define SELECTED_KV_NS _C_ascend_host_sim
#else
  #include <acl/acl.h>
  #include <torch_npu/csrc/core/npu/NPUGuard.h>
  #include <torch_npu/csrc/core/npu/NPUStream.h>
  #include <torch_npu/csrc/framework/OpCommand.h>
  #define SELECTED_KV_BACKEND PrivateUse1
  #define SELECTED_KV_NS _C_ascend
  #define SELECTED_KV_SIM_EXTRA_EXPORTS
#endif

namespace vllm_ascend {
#if defined(SELECTED_KV_HOST_SIM) || defined(VLLM_ENABLE_ATB_AND_DIRECT_KERNELS)
void launch_selected_kv_union_plan(void*, void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t,
                                   uint32_t, uint32_t, uint32_t);
void launch_selected_kv_inplace_copy(void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, uint64_t,
                                     uint32_t, uint32_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
void launch_ddr_indexer_load(void*, void*, void*, void*, void*, uint64_t, uint64_t, uint32_t, uint32_t, uint64_t,
                             uint64_t, uint32_t, uint32_t, uint32_t, uint32_t);
#else
template <typename... A>
inline void launch_selected_kv_union_plan(A...) {
  TORCH_CHECK(false, "Selected KV AscendC kernels are not compiled for this SOC_VERSION");
}
template <typename... A>
inline void launch_selected_kv_inplace_copy(A...) {
  TORCH_CHECK(false, "Selected KV AscendC kernels are not compiled for this SOC_VERSION");
}
template <typename... A>
inline void launch_ddr_indexer_load(A...) {
  TORCH_CHECK(false, "DDR indexer AscendC kernels are not compiled for this SOC_VERSION");
}
#endif
}  // namespace vllm_ascend

namespace {
using TList = c10::List<at::Tensor>;
using IList = c10::List<int64_t>;
using SList = c10::List<std::string>;
using HybmMapperFn = int32_t (*)(uint64_t, uint32_t, uint64_t*);

struct BoundHybm {
  std::mutex mu;
  void* handle = nullptr;
  HybmMapperFn mapper = nullptr;
};

BoundHybm& HybmState() {
  static BoundHybm state;
  return state;
}

constexpr uint32_t HYBM_DEVICE_MEMORY = 1U;
constexpr uint64_t HUGEPAGE_PROBE_STEP = 2ULL << 20;
constexpr int64_t MAX_HISTORY = 1048576, MAX_TOKENS = 65536, MAX_REQUESTS = 256;
constexpr int64_t MAX_TOPK_WIDTH = 16384, MAX_PAGE_ROWS = 4096, MAX_COPY_BYTES = 32768;
constexpr int64_t MAX_INDEXER_PAGE_BYTES = 262144, MAX_BLOCKS_PER_STEP = 1048576;

inline size_t StorageAvailBytes(const at::Tensor& t, const char* msg) {
  for (int64_t d = 0; d < t.dim(); ++d) {
    TORCH_CHECK(t.stride(d) >= 0, msg);
  }
  TORCH_CHECK(t.has_storage() && t.storage_offset() >= 0, msg);
  const size_t elemB = static_cast<size_t>(t.element_size());
  const size_t offElems = static_cast<size_t>(t.storage_offset());
  TORCH_CHECK(elemB == 0 || offElems <= SIZE_MAX / elemB, msg);
  const size_t offB = offElems * elemB;
  const size_t capB = t.storage().nbytes();
  TORCH_CHECK(offB <= capB, msg);
  return capB - offB;
}

#ifdef SELECTED_KV_HOST_SIM
  #include "selected_kv_sim_shim.h"
#else
inline bool IsExpectedDevice(const at::Tensor& t) { return t.device().is_privateuseone(); }
inline void OnSimBasesExported(const std::unordered_map<uint64_t, uint64_t>&, uint64_t) {}

template <typename Fn>
void Dispatch([[maybe_unused]] const char* name, [[maybe_unused]] const at::Tensor& ref,
              [[maybe_unused]] std::vector<at::Tensor> keep, [[maybe_unused]] Fn launch) {
  #if defined(VLLM_ENABLE_ATB_AND_DIRECT_KERNELS)
  c10_npu::NPUGuard guard(ref.device());
  const auto s = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi(name, [=]() -> int {
    launch(s, keep);
    return 0;
  });
  #else
  TORCH_CHECK(false, "Selected KV kernels are not compiled for this target");
  #endif
}
#endif

inline void CheckDisjointDst(const at::Tensor& c0, size_t span0, size_t slotB0, uint64_t ds0, const at::Tensor& c1,
                             size_t span1, size_t slotB1, uint64_t ds1, const char* msg) {
  const auto p0 = reinterpret_cast<uintptr_t>(c0.data_ptr());
  const auto p1 = reinterpret_cast<uintptr_t>(c1.data_ptr());
  TORCH_CHECK(span0 <= UINTPTR_MAX - p0 && span1 <= UINTPTR_MAX - p1, msg);
  if (p0 + span0 <= p1 || p1 + span1 <= p0) {
    return;
  }
  TORCH_CHECK(c0.storage().data() == c1.storage().data() && ds0 == ds1 && p0 != p1, msg);
  const uint64_t delta = p0 < p1 ? static_cast<uint64_t>(p1 - p0) : static_cast<uint64_t>(p0 - p1);
  const size_t loSlot = p0 < p1 ? slotB0 : slotB1, hiSlot = p0 < p1 ? slotB1 : slotB0;
  TORCH_CHECK(loSlot <= delta && hiSlot <= ds0 && delta <= ds0 - hiSlot, msg);
}

inline void CheckTensor(const at::Tensor& t, const at::Tensor& ref, at::ScalarType dt,
                        std::initializer_list<int64_t> shape, const char* msg) {
  TORCH_CHECK(t.device() == ref.device() && t.is_contiguous() && t.scalar_type() == dt &&
                  (shape.size() == 0 || static_cast<size_t>(t.dim()) == shape.size()),
              msg);
  const size_t availB = StorageAvailBytes(t, msg), n = static_cast<size_t>(t.numel());
  const size_t eb = static_cast<size_t>(t.element_size());
  TORCH_CHECK(n == 0 || eb == 0 || n <= availB / eb, msg);
  size_t ax = 0;
  for (int64_t e : shape) {
    if (e >= 0) {
      TORCH_CHECK(t.size(ax) == e, msg);
    }
    ++ax;
  }
}

std::vector<at::Tensor> CheckIntBuffers(const TList& ts, size_t cnt, const at::Tensor& ref) {
  TORCH_CHECK(ts.size() == cnt, "Wrong selected union buffer count");
  auto bufs = ts.vec();
  for (const auto& t : bufs) {
    CheckTensor(t, ref, at::kInt, {}, "Union buffers must be contiguous int32 on one device");
  }
  return bufs;
}

int64_t ValidatePagedCaches(const at::Tensor& ref, const std::vector<at::Tensor>& cacheVec,
                            const std::vector<int64_t>& sOffs, const std::vector<int64_t>& unitBytes,
                            const std::vector<int64_t>& dStrides, int64_t expectedRows, int64_t maxUnitBytes,
                            int64_t blockScale, const char* tag) {
  const size_t numComps = cacheVec.size();
  TORCH_CHECK((numComps == 1 || numComps == 2) && sOffs.size() == numComps && unitBytes.size() == numComps &&
                  dStrides.size() == numComps,
              tag, " requires 1 or 2 cache components with matching offset/bytes/stride lists");
  const int64_t dstPages = cacheVec[0].dim() >= 2 ? cacheVec[0].size(0) : 0;
  TORCH_CHECK(dstPages > 0 && dstPages <= UINT32_MAX, "Invalid ", tag, " destination page count");
  TORCH_CHECK(blockScale > 0 && blockScale <= UINT32_MAX && dstPages % blockScale == 0, "Invalid ", tag, " block_scale");
  size_t dstSpans[2] = {0U, 0U}, minSlots[2] = {0U, 0U};
  const char* contigMsg = expectedRows > 0 ? " destination component must have contiguous intra-page rows"
                                           : " destination component must have contiguous pages";
  for (size_t c = 0; c < numComps; ++c) {
    const auto& cache = cacheVec[c];
    TORCH_CHECK(cache.device() == ref.device() && cache.dim() >= 2 && cache.size(0) == dstPages &&
                    (expectedRows < 0 || cache.size(1) == expectedRows) && cache[0].is_contiguous(),
                tag, contigMsg, " on the active device");
    const size_t availB = StorageAvailBytes(cache, "Destination component storage out of bounds");
    const int64_t elemBytes = cache.element_size();
    const int64_t actualUnit = (expectedRows > 0 ? cache[0][0].numel() : cache[0].numel()) * elemBytes;
    const int64_t minStride = (expectedRows > 0 ? expectedRows : 1) * unitBytes[c];
    TORCH_CHECK(sOffs[c] >= 0 && unitBytes[c] > 0 && unitBytes[c] <= maxUnitBytes && actualUnit == unitBytes[c] &&
                    cache.stride(0) >= 0 && dStrides[c] >= minStride &&
                    (dstPages == 1 || static_cast<uint64_t>(cache.stride(0)) * static_cast<uint64_t>(elemBytes) ==
                                          static_cast<uint64_t>(dStrides[c])),
                tag, " destination component geometry mismatch");
    minSlots[c] = static_cast<size_t>(minStride);
    TORCH_CHECK(dstPages == 1 ||
                    static_cast<size_t>(dStrides[c]) <= (SIZE_MAX - minSlots[c]) / static_cast<size_t>(dstPages - 1),
                tag, " destination stride overflow");
    dstSpans[c] = static_cast<size_t>(dstPages - 1) * static_cast<size_t>(dStrides[c]) + minSlots[c];
    TORCH_CHECK(dstSpans[c] <= availB, tag, " destination component storage too small");
  }
  if (numComps == 2) {
    CheckDisjointDst(cacheVec[0], dstSpans[0], minSlots[0], static_cast<uint64_t>(dStrides[0]), cacheVec[1],
                     dstSpans[1], minSlots[1], static_cast<uint64_t>(dStrides[1]),
                     "Destination components must not overlap in HBM");
  }
  return dstPages;
}

void SelectedKvUnionPlan(const at::Tensor& topk, const TList& scratch, const TList& outputs, const IList& histories,
                         const IList& starts, const IList& queries, int64_t cap, int64_t pageRows,
                         int64_t tokensPerRow) {
  TORCH_CHECK(IsExpectedDevice(topk) && topk.scalar_type() == at::kInt && (topk.dim() == 2 || topk.dim() == 3) &&
                  (topk.dim() == 2 || topk.size(1) == 1),
              "Invalid selected TopK");
  const int64_t totalTokens = topk.size(0), topkWidth = topk.size(-1), rowStride = topk.stride(0);
  TORCH_CHECK(totalTokens > 0 && totalTokens <= MAX_TOKENS && topkWidth > 0 && topkWidth <= MAX_TOPK_WIDTH &&
                  topk.stride(-1) == 1 && (totalTokens == 1 || rowStride >= topkWidth) && rowStride >= 0 &&
                  rowStride <= UINT32_MAX,
              "Invalid selected TopK shape or stride");
  const int64_t effRowStride = totalTokens == 1 ? topkWidth : rowStride;
  const uint64_t topkSpan =
      static_cast<uint64_t>(totalTokens - 1) * static_cast<uint64_t>(effRowStride) + static_cast<uint64_t>(topkWidth);
  TORCH_CHECK(topkSpan <= StorageAvailBytes(topk, "Selected TopK storage out of bounds") / sizeof(int32_t),
              "Selected TopK storage too small");
  const auto h = histories.vec(), st = starts.vec(), q = queries.vec();
  const auto cnt = static_cast<int64_t>(h.size());
  TORCH_CHECK(cnt > 0 && cnt <= MAX_REQUESTS && st.size() == h.size() && q.size() == h.size() && pageRows > 0 &&
                  pageRows <= MAX_PAGE_ROWS && tokensPerRow > 0 && tokensPerRow <= MAX_PAGE_ROWS && cap > 0 &&
                  cap <= MAX_HISTORY && cap % pageRows == 0,
              "Invalid union geometry");
  for (int64_t i = 0, prev = 0; i < cnt; prev = st[i] + q[i], ++i) {
    TORCH_CHECK(h[i] >= 0 && h[i] <= MAX_HISTORY && q[i] > 0 && q[i] <= totalTokens && st[i] >= prev &&
                    st[i] <= totalTokens - q[i],
                "Invalid selected H/Q span");
  }
  const auto a = CheckIntBuffers(scratch, 3, topk), o = CheckIntBuffers(outputs, 2, topk);
  const int64_t needs[] = {MAX_HISTORY, MAX_HISTORY / 32, 64 * 8};
  for (size_t i = 0; i < 3; ++i) {
    TORCH_CHECK(a[i].numel() >= needs[i], "Selected union scratch too small");
  }
  const char* outErr = "Invalid union output shape";
  CheckTensor(o[0], topk, at::kInt, {-1, cap}, outErr);
  CheckTensor(o[1], topk, at::kInt, {-1, 8}, outErr);
  TORCH_CHECK(o[0].size(0) >= cnt && o[1].size(0) >= cnt, outErr);
  Dispatch("SelectedKvUnionPlan", topk, {topk, a[0], a[1], a[2], o[0], o[1]}, [=](void* s, auto& b) {
    for (int64_t i = 0; i < cnt; ++i) {
      const int64_t qRows = (q[i] + tokensPerRow - 1) / tokensPerRow;
      vllm_ascend::launch_selected_kv_union_plan(
          s, b[0].template data_ptr<int32_t>() + st[i] * effRowStride, b[1].data_ptr(), b[2].data_ptr(),
          b[3].data_ptr(), b[4].template data_ptr<int32_t>() + i * cap, b[5].template data_ptr<int32_t>() + i * 8,
          static_cast<uint32_t>(h[i]), static_cast<uint32_t>(q[i]), static_cast<uint32_t>(h[i] + qRows),
          static_cast<uint32_t>(topkWidth), static_cast<uint32_t>(effRowStride), static_cast<uint32_t>(cap));
    }
  });
}

void SelectedKvInplaceCopy(const at::Tensor& ids, const at::Tensor& status, const at::Tensor& bases,
                           const at::Tensor& meta, const at::Tensor& tbl, const TList& caches, const IList& srcOffsets,
                           const IList& rowBytesList, const IList& dstBlockStrides, int64_t pageRows,
                           int64_t blockScale) {
  TORCH_CHECK(IsExpectedDevice(ids) && pageRows > 0 && pageRows <= MAX_PAGE_ROWS,
              "Selected copy requires a valid device and page_rows");
  CheckTensor(ids, ids, at::kInt, {-1, -1}, "Invalid selected IDs shape");
  const auto reqs = ids.size(0), cap = ids.size(1);
  TORCH_CHECK(reqs > 0 && reqs <= MAX_REQUESTS && cap > 0 && cap <= MAX_HISTORY && cap % pageRows == 0,
              "Invalid selected IDs shape");
  CheckTensor(status, ids, at::kInt, {reqs, 8}, "Invalid selected count or request metadata shape");
  CheckTensor(meta, ids, at::kInt, {reqs, 4}, "Invalid selected count or request metadata shape");

  const auto cacheVec = caches.vec();
  const auto sOffs = srcOffsets.vec(), rBytes = rowBytesList.vec(), dStrides = dstBlockStrides.vec();
  const int64_t dstPages =
      ValidatePagedCaches(ids, cacheVec, sOffs, rBytes, dStrides, pageRows, MAX_COPY_BYTES, blockScale, "selected");
  CheckTensor(bases, ids, at::kUInt64, {-1}, "Invalid selected source page domain");
  TORCH_CHECK(bases.numel() > 0 && bases.numel() <= dstPages / blockScale, "Invalid selected source page domain");

  TORCH_CHECK(tbl.device() == ids.device() && tbl.scalar_type() == at::kInt && tbl.dim() == 2 && tbl.size(0) > 0 &&
                  tbl.size(0) <= UINT32_MAX && tbl.size(1) > 0 && tbl.size(1) <= UINT32_MAX && tbl.stride(1) == 1 &&
                  tbl.stride(0) >= tbl.size(1) && tbl.stride(0) <= UINT32_MAX,
              "Original page table needs unit column stride");
  const uint64_t tblSpan =
      static_cast<uint64_t>(tbl.size(0) - 1) * static_cast<uint64_t>(tbl.stride(0)) + static_cast<uint64_t>(tbl.size(1));
  TORCH_CHECK(tblSpan <= StorageAvailBytes(tbl, "Original page table storage out of bounds") / sizeof(int32_t),
              "Original page table storage too small");

  const size_t numComps = cacheVec.size();
  std::vector<at::Tensor> keep = {ids, status, bases, meta, tbl, cacheVec[0]};
  if (numComps == 2) {
    keep.push_back(cacheVec[1]);
  }
  const uint64_t so0 = static_cast<uint64_t>(sOffs[0]), so1 = numComps == 2 ? static_cast<uint64_t>(sOffs[1]) : 0ULL;
  const uint32_t rb0 = static_cast<uint32_t>(rBytes[0]), rb1 = numComps == 2 ? static_cast<uint32_t>(rBytes[1]) : 0U;
  const uint64_t ds0 = static_cast<uint64_t>(dStrides[0]),
                 ds1 = numComps == 2 ? static_cast<uint64_t>(dStrides[1]) : 0ULL;
  Dispatch("SelectedKvInplaceCopy", ids, std::move(keep), [=](void* s, auto& b) {
    vllm_ascend::launch_selected_kv_inplace_copy(
        s, b[0].data_ptr(), b[1].data_ptr(), b[2].data_ptr(), b[3].data_ptr(), b[4].data_ptr(), b[5].data_ptr(),
        numComps == 2 ? b[6].data_ptr() : nullptr, so0, so1, rb0, rb1, ds0, ds1, static_cast<uint32_t>(numComps),
        static_cast<uint32_t>(pageRows), static_cast<uint32_t>(blockScale), static_cast<uint32_t>(reqs),
        static_cast<uint32_t>(cap), static_cast<uint32_t>(b[2].numel()), static_cast<uint32_t>(b[4].size(0)),
        static_cast<uint32_t>(b[4].size(1)), static_cast<uint32_t>(b[4].stride(0)), static_cast<uint32_t>(dstPages));
  });
}

void DdrIndexerLoad(const at::Tensor& blockIds, const at::Tensor& srcBases, const TList& caches,
                    const IList& srcOffsets, const IList& pageBytesList, const IList& dstBlockStrides,
                    int64_t blockScale) {
  TORCH_CHECK(IsExpectedDevice(blockIds), "DDR indexer load requires tensors on the active device");
  CheckTensor(blockIds, blockIds, at::kInt, {-1}, "DDR indexer block_ids must be a contiguous 1D int32 tensor");
  const int64_t numBlocks = blockIds.size(0);
  TORCH_CHECK(numBlocks > 0 && numBlocks <= MAX_BLOCKS_PER_STEP, "Invalid DDR indexer block count");
  CheckTensor(srcBases, blockIds, at::kUInt64, {numBlocks},
              "DDR indexer src_bases must be a contiguous 1D uint64 tensor matching block_ids");

  const auto cacheVec = caches.vec();
  const auto sOffs = srcOffsets.vec(), pBytes = pageBytesList.vec(), dStrides = dstBlockStrides.vec();
  const int64_t dstPages = ValidatePagedCaches(blockIds, cacheVec, sOffs, pBytes, dStrides, -1, MAX_INDEXER_PAGE_BYTES,
                                               blockScale, "DDR indexer");
  const size_t numComps = cacheVec.size();
  std::vector<at::Tensor> keep = {blockIds, srcBases, cacheVec[0]};
  if (numComps == 2) {
    keep.push_back(cacheVec[1]);
  }
  const uint64_t so0 = static_cast<uint64_t>(sOffs[0]), so1 = numComps == 2 ? static_cast<uint64_t>(sOffs[1]) : 0ULL;
  const uint32_t pb0 = static_cast<uint32_t>(pBytes[0]), pb1 = numComps == 2 ? static_cast<uint32_t>(pBytes[1]) : 0U;
  const uint64_t ds0 = static_cast<uint64_t>(dStrides[0]),
                 ds1 = numComps == 2 ? static_cast<uint64_t>(dStrides[1]) : 0ULL;
  Dispatch("DdrIndexerLoad", blockIds, std::move(keep), [=](void* s, auto& b) {
    vllm_ascend::launch_ddr_indexer_load(
        s, b[0].data_ptr(), b[1].data_ptr(), b[2].data_ptr(), numComps == 2 ? b[3].data_ptr() : nullptr, so0, so1, pb0,
        pb1, ds0, ds1, static_cast<uint32_t>(numComps), static_cast<uint32_t>(blockScale),
        static_cast<uint32_t>(numBlocks), static_cast<uint32_t>(dstPages));
  });
}

void SelectedKvBindHybm(const SList& paths) {
  TORCH_CHECK(!paths.empty(), "Selected KV requires candidate HyBM library paths from the active store");
  void* foundHandle = nullptr;
  HybmMapperFn foundMapper = nullptr;
  for (const std::string& p : paths) {
    if (p.empty()) {
      continue;
    }
    void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (h == nullptr) {
      continue;
    }
    if (auto* sym = dlsym(h, "hybm_gva_to_va")) {
      foundHandle = h;
      foundMapper = reinterpret_cast<HybmMapperFn>(sym);
      break;
    }
    dlclose(h);
  }
  TORCH_CHECK(foundMapper != nullptr,
              "Selected KV requires the already initialized native HyBM SDK (libmf_hybm_core.so)");
  void* toClose = nullptr;
  bool conflict = false;
  {
    auto& st = HybmState();
    std::lock_guard<std::mutex> lock(st.mu);
    if (st.mapper != nullptr && st.mapper != foundMapper) {
      toClose = foundHandle;
      conflict = true;
    } else if (st.handle == nullptr) {
      st.handle = foundHandle;
      st.mapper = foundMapper;
    } else {
      toClose = foundHandle;
      st.mapper = foundMapper;
    }
  }
  if (toClose != nullptr) {
    dlclose(toClose);
  }
  TORCH_CHECK(!conflict, "Selected KV HyBM mapper conflicts with an already bound SDK instance");
}

at::Tensor SelectedKvExportBases(const at::Tensor& blobGvas, const at::Tensor& blobSizes, int64_t spanB,
                                 bool allowUnmapped) {
  const char* vecErr = "Source address buffers must be equal-length contiguous CPU uint64 vectors";
  TORCH_CHECK(blobGvas.device().is_cpu(), vecErr);
  CheckTensor(blobGvas, blobGvas, at::kUInt64, {-1}, vecErr);
  CheckTensor(blobSizes, blobGvas, at::kUInt64, {blobGvas.size(0)}, vecErr);
  TORCH_CHECK(spanB > 0, "span_bytes must be a positive integer");
  auto out = at::empty_like(blobGvas);
  if (blobGvas.size(0) == 0) {
    return out;
  }
  HybmMapperFn mapper = nullptr;
  {
    auto& st = HybmState();
    std::lock_guard<std::mutex> lock(st.mu);
    mapper = st.mapper;
  }
  TORCH_CHECK(mapper != nullptr, "Selected KV source requires an initialized HyBM mapper (hybm_gva_to_va)");
  const auto* gvas = blobGvas.data_ptr<uint64_t>();
  const auto* sizes = blobSizes.data_ptr<uint64_t>();
  auto* dst = out.data_ptr<uint64_t>();
  const uint64_t span = static_cast<uint64_t>(spanB);
  std::unordered_map<uint64_t, uint64_t> mapped;
  mapped.reserve(static_cast<size_t>(blobGvas.size(0)));
  for (int64_t i = 0; i < blobGvas.size(0); ++i) {
    const uint64_t gva = gvas[i];
    TORCH_CHECK(span <= sizes[i], "Component at index ", i, " exceeds its leased allocation");
    TORCH_CHECK(gva != 0U && gva <= UINT64_MAX - (span - 1U), "Component at index ", i,
                " has no contiguous device byte span");
    if (const auto it = mapped.find(gva); it != mapped.end()) {
      dst[i] = it->second;
      continue;
    }
    uint64_t va0 = 0;
    const int32_t rc0 = mapper(gva, HYBM_DEVICE_MEMORY, &va0);
    if ((rc0 != 0 || va0 == 0U) && allowUnmapped) {
      mapped.emplace(gva, 0ULL);
      dst[i] = 0ULL;
      continue;
    }
    TORCH_CHECK(rc0 == 0 && va0 != 0U, "No live device mapping for object ", i, " in HyBM domain (status ", rc0, ")");
    auto probeOk = [&](uint64_t d, const char* err) -> bool {
      uint64_t va = 0;
      const int32_t rc = mapper(gva + d, HYBM_DEVICE_MEMORY, &va);
      const bool ok = (rc == 0 && va != 0U && va >= va0 && va - va0 == d);
      if (!allowUnmapped) {
        TORCH_CHECK(ok, "Component at index ", i, err);
      }
      return ok;
    };
    bool contigOk = probeOk(span - 1U, " has no contiguous device byte span");
    for (uint64_t step = HUGEPAGE_PROBE_STEP; contigOk && step < span; step += HUGEPAGE_PROBE_STEP) {
      contigOk = probeOk(step, " crosses a non-contiguous HyBM slab boundary");
    }
    const uint64_t resolvedVa = contigOk ? va0 : 0ULL;
    mapped.emplace(gva, resolvedVa);
    dst[i] = resolvedVa;
  }
  OnSimBasesExported(mapped, span);
  return out;
}
}  // namespace

SELECTED_KV_SIM_EXTRA_EXPORTS

TORCH_LIBRARY_FRAGMENT(SELECTED_KV_NS, m) {
  m.def("selected_kv_union_plan(Tensor topk, Tensor(a!)[] scratch, Tensor(b!)[] outputs, int[] histories, int[] starts,"
        " int[] queries, int capacity, int page_rows, int tokens_per_row=1) -> ()");
  m.def("selected_kv_inplace_copy(Tensor ids, Tensor status, Tensor object_bases, Tensor metadata, Tensor table, "
        "Tensor(a!)[] caches, int[] src_offsets, int[] row_bytes, int[] dst_block_strides, int page_rows, "
        "int block_scale=1) -> ()");
  m.def("ddr_indexer_load(Tensor block_ids, Tensor src_bases, Tensor(a!)[] caches, int[] src_offsets, "
        "int[] page_bytes, int[] dst_block_strides, int block_scale=1) -> ()");
  m.def("selected_kv_bind_hybm(str[] candidate_paths) -> ()");
  m.impl("selected_kv_bind_hybm", c10::DispatchKey::CompositeExplicitAutograd, SelectedKvBindHybm);
  m.def("selected_kv_export_bases(Tensor blob_gvas, Tensor blob_sizes, int span_bytes, bool allow_unmapped=False)"
        " -> Tensor");
  m.impl("selected_kv_export_bases", c10::DispatchKey::CPU, SelectedKvExportBases);
}
TORCH_LIBRARY_IMPL(SELECTED_KV_NS, SELECTED_KV_BACKEND, m) {
  m.impl("selected_kv_union_plan", SelectedKvUnionPlan);
  m.impl("selected_kv_inplace_copy", SelectedKvInplaceCopy);
  m.impl("ddr_indexer_load", DdrIndexerLoad);
}
TORCH_LIBRARY_IMPL(SELECTED_KV_NS, Meta, m) {
  using T = const at::Tensor&;
  m.impl("selected_kv_union_plan",
         +[](T, const TList&, const TList&, const IList&, const IList&, const IList&, int64_t, int64_t, int64_t) {});
  m.impl("selected_kv_inplace_copy",
         +[](T, T, T, T, T, const TList&, const IList&, const IList&, const IList&, int64_t, int64_t) {});
  m.impl("ddr_indexer_load", +[](T, T, const TList&, const IList&, const IList&, const IList&, int64_t) {});
  m.impl("selected_kv_export_bases", +[](T g, T, int64_t, bool) { return at::empty_like(g); });
}
