// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <dlfcn.h>
#include <torch/library.h>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "selected_kv_layout.h"

#ifdef SELECTED_KV_HOST_SIM
  #define SELECTED_KV_BACKEND CPU
  #define SELECTED_KV_NS _C_ascend_host_sim
#else
  #include <acl/acl_rt.h>
  #include <torch_npu/csrc/core/npu/NPUGuard.h>
  #include <torch_npu/csrc/core/npu/NPUStream.h>
  #include <torch_npu/csrc/framework/OpCommand.h>
  #define SELECTED_KV_BACKEND PrivateUse1
  #define SELECTED_KV_NS _C_ascend_selected_kv_v1
extern "C" bool direct_kernel_soc_query_failed() noexcept;
#endif

namespace vllm_ascend {
void launch_selected_kv_union_plan(void*, void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t,
                                   uint32_t, uint32_t, uint32_t);
void launch_selected_kv_inplace_copy(void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, uint64_t,
                                     uint32_t, uint32_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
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

namespace skv = vllm_ascend::selected_kv;
constexpr uint32_t HYBM_DEVICE_MEMORY = 1U;
constexpr uint64_t HUGEPAGE_PROBE_STEP = 2ULL << 20;

inline bool ValidUnionCapacity(int64_t cap) {
  return cap > 0 && cap <= skv::kMaxHistoryTokens && cap % skv::kUnionCapacityAlignment == 0;
}

inline size_t StorageAvailBytes(const at::Tensor& t, const char* msg) {
  for (int64_t d = 0; d < t.dim(); ++d) {
    TORCH_CHECK(t.stride(d) >= 0, msg);
  }
  TORCH_CHECK(t.has_storage() && t.storage_offset() >= 0, msg);
  const size_t elemB = static_cast<size_t>(t.element_size()), off = static_cast<size_t>(t.storage_offset());
  const size_t capB = t.storage().nbytes();
  TORCH_CHECK(off <= capB / elemB, msg);
  return capB - off * elemB;
}
}  // namespace

#ifdef SELECTED_KV_HOST_SIM
  // The host simulator uses HybmState and StorageAvailBytes above.
  #include "kernel_operator.h"
#endif

namespace {
#ifndef SELECTED_KV_HOST_SIM
inline bool IsExpectedDevice(const at::Tensor& t) { return t.device().is_privateuseone(); }
inline void OnSimBasesExported(const uint64_t*, int64_t, uint64_t) {}

template <typename Fn>
void Dispatch(const char* name, const at::Tensor& ref, std::vector<at::Tensor> keep, Fn launch) {
  c10_npu::NPUGuard guard(ref.device());
  const auto s = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi(name, [=]() -> int {
    launch(s, keep);
    return 0;
  });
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
  TORCH_CHECK(static_cast<size_t>(t.numel()) <= StorageAvailBytes(t, msg) / static_cast<size_t>(t.element_size()), msg);
  size_t ax = 0;
  for (int64_t e : shape) {
    TORCH_CHECK(e < 0 || t.size(ax) == e, msg);
    ++ax;
  }
}

using UnionBuffers = std::array<at::Tensor, 2>;

UnionBuffers CheckIntBuffers(const TList& ts, const at::Tensor& ref) {
  TORCH_CHECK(ts.size() == 2, "Wrong selected union buffer count");
  UnionBuffers bufs{ts.get(0), ts.get(1)};
  for (const auto& t : bufs) {
    CheckTensor(t, ref, at::kInt, {}, "Union buffers must be contiguous int32 on one device");
  }
  return bufs;
}

// All cores must see the same metadata before deciding whether to enter SyncAll.
// Check addresses, including view offsets, since disjoint views can share storage.
void CheckUnionRanges(const at::Tensor& topk, size_t topkBytes, const at::Tensor& metadata,
                      const UnionBuffers& scratch, const UnionBuffers& outputs) {
  struct Range {
    uintptr_t begin, end;
  };
  const auto range = [](const at::Tensor& t, size_t bytes) {
    const auto begin = reinterpret_cast<uintptr_t>(t.data_ptr());
    TORCH_CHECK(bytes <= UINTPTR_MAX - begin, "Selected union address overflow");
    return Range{begin, begin + bytes};
  };
  const Range buffers[] = {range(topk, topkBytes), range(metadata, metadata.nbytes()),
                           range(scratch[0], scratch[0].nbytes()), range(scratch[1], scratch[1].nbytes()),
                           range(outputs[0], outputs[0].nbytes()), range(outputs[1], outputs[1].nbytes())};
  // Only the two read-only inputs may overlap.
  for (size_t i = 2; i < std::size(buffers); ++i) {
    for (size_t j = 0; j < i; ++j) {
      TORCH_CHECK(buffers[i].end <= buffers[j].begin || buffers[j].end <= buffers[i].begin,
                  "Selected union scratch and outputs must not overlap any other buffer");
    }
  }
}

int64_t ValidatePagedCaches(const at::Tensor& ref, const TList& caches, const IList& sOffs, const IList& unitBytes,
                            const IList& dStrides, int64_t pageRows, int64_t blockScale) {
  const size_t numComps = caches.size();
  TORCH_CHECK((numComps == 1 || numComps == 2) && sOffs.size() == numComps && unitBytes.size() == numComps &&
                  dStrides.size() == numComps,
              "selected requires 1 or 2 cache components with matching offset/bytes/stride lists");
  const at::Tensor c0 = caches.get(0);
  const int64_t dstPages = c0.dim() >= 2 ? c0.size(0) : 0;
  TORCH_CHECK(dstPages > 0 && dstPages <= UINT32_MAX, "Invalid selected destination page count");
  TORCH_CHECK(blockScale > 0 && blockScale <= UINT32_MAX && dstPages % blockScale == 0, "Invalid selected block_scale");
  size_t dstSpans[2] = {0U, 0U}, minSlots[2] = {0U, 0U};
  const char* geomErr = "selected destination component geometry mismatch";
  const char* pageErr = "selected destination component must have contiguous intra-page rows on the active device";
  for (size_t c = 0; c < numComps; ++c) {
    const at::Tensor cache = caches.get(c);
    const int64_t ub = unitBytes.get(c), ds = dStrides.get(c);
    TORCH_CHECK(cache.device() == ref.device() && cache.dim() >= 2 && cache.size(0) == dstPages &&
                    cache.size(1) == pageRows,
                pageErr);
    const auto page = cache[0];
    TORCH_CHECK(page.is_contiguous(), pageErr);
    const size_t availB = StorageAvailBytes(cache, "Destination component storage out of bounds");
    TORCH_CHECK(ub > 0 && ub <= skv::kMaxCopyBytes, geomErr, " (invalid row byte count)");
    const int64_t minStride = pageRows * ub;
    TORCH_CHECK(sOffs.get(c) >= 0 && page.nbytes() == static_cast<size_t>(minStride) && ds >= minStride &&
                    (dstPages == 1 ||
                     static_cast<uint64_t>(cache.stride(0)) * static_cast<uint64_t>(cache.element_size()) ==
                         static_cast<uint64_t>(ds)),
                geomErr);
    minSlots[c] = static_cast<size_t>(minStride);
    TORCH_CHECK(dstPages == 1 || static_cast<size_t>(ds) <= (SIZE_MAX - minSlots[c]) / static_cast<size_t>(dstPages - 1),
                "selected destination stride overflow");
    dstSpans[c] = static_cast<size_t>(dstPages - 1) * static_cast<size_t>(ds) + minSlots[c];
    TORCH_CHECK(dstSpans[c] <= availB, "selected destination component storage too small");
  }
  if (numComps == 2) {
    CheckDisjointDst(c0, dstSpans[0], minSlots[0], static_cast<uint64_t>(dStrides.get(0)), caches.get(1), dstSpans[1],
                     minSlots[1], static_cast<uint64_t>(dStrides.get(1)),
                     "Destination components must not overlap in HBM");
  }
  return dstPages;
}

uint32_t UnionCoreCount(const at::Tensor& topk) {
#ifdef SELECTED_KV_HOST_SIM
  (void)topk;
  const uint32_t available = AscendC::SimCoreCount();
#else
  // SyncAll requires all blocks to be resident. Query the actual stream before
  // enqueueing, since its limit can change and RunOpApi may use another thread.
  c10_npu::NPUGuard guard(topk.device());
  const auto stream = c10_npu::getCurrentNPUStream().stream(false);
  uint32_t available = 0;
  const auto status = aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &available);
  TORCH_CHECK(status == ACL_SUCCESS, "Could not query selected KV stream AIV limit: ", status);
#endif
  TORCH_CHECK(available > 0, "Selected KV union requires at least one AIV core");
  if (available >= skv::kUnionCores) {
    return skv::kUnionCores;
  }
  uint32_t cores = skv::kFallbackUnionCores;
  while (cores > available) {
    cores >>= 1U;
  }
  return cores;
}

void SelectedKvUnionPlan(const at::Tensor& topk, const TList& scratch, const TList& outputs, const at::Tensor& metadata,
                         int64_t cap) {
  TORCH_CHECK(IsExpectedDevice(topk) && topk.scalar_type() == at::kInt && (topk.dim() == 2 || topk.dim() == 3) &&
                  (topk.dim() == 2 || topk.size(1) == 1),
              "Invalid selected TopK");
  const int64_t totalTokens = topk.size(0), topkWidth = topk.size(-1), rowStride = topk.stride(0);
  TORCH_CHECK(totalTokens > 0 && totalTokens <= skv::kMaxBatchedTokens && topkWidth > 0 &&
                  topkWidth <= skv::kMaxTopkWidth && topk.stride(-1) == 1 &&
                  (totalTokens == 1 || rowStride >= topkWidth) && rowStride >= 0 && rowStride <= UINT32_MAX,
              "Invalid selected TopK shape or stride");
  const int64_t effRowStride = totalTokens == 1 ? topkWidth : rowStride;
  const uint64_t topkSpan =
      static_cast<uint64_t>(totalTokens - 1) * static_cast<uint64_t>(effRowStride) + static_cast<uint64_t>(topkWidth);
  TORCH_CHECK(topkSpan <= StorageAvailBytes(topk, "Selected TopK storage out of bounds") / sizeof(int32_t),
              "Selected TopK storage too small");
  CheckTensor(metadata, topk, at::kInt, {-1, 4}, "Invalid selected request metadata");
  const int64_t cnt = metadata.size(0);
  TORCH_CHECK(cnt > 0 && cnt <= skv::kMaxRequests && ValidUnionCapacity(cap), "Invalid union geometry");
  const auto a = CheckIntBuffers(scratch, topk), o = CheckIntBuffers(outputs, topk);
  TORCH_CHECK(a[0].numel() >= skv::kMaxPartialBitmapWords && a[1].numel() >= skv::kUnionScratchStatusWords,
              "Selected union scratch too small");
  const auto validOutput = [cnt](const at::Tensor& t, int64_t width) {
    return t.dim() == 2 && t.size(0) >= cnt && t.size(1) == width;
  };
  TORCH_CHECK(validOutput(o[0], cap) && validOutput(o[1], skv::kCounterStride), "Invalid union output shape");
  CheckUnionRanges(topk, topkSpan * sizeof(int32_t), metadata, a, o);
  const uint32_t cores = UnionCoreCount(topk);
  Dispatch("SelectedKvUnionPlan", topk, {topk, a[0], a[1], o[0], o[1], metadata}, [=](void* s, auto& b) {
    vllm_ascend::launch_selected_kv_union_plan(
        s, b[0].data_ptr(), b[1].data_ptr(), b[2].data_ptr(), b[3].data_ptr(), b[4].data_ptr(), b[5].data_ptr(),
        static_cast<uint32_t>(cnt), static_cast<uint32_t>(totalTokens), static_cast<uint32_t>(topkWidth),
        static_cast<uint32_t>(effRowStride), static_cast<uint32_t>(cap), cores);
  });
}

void SelectedKvInplaceCopy(const at::Tensor& ids, const at::Tensor& status, const at::Tensor& bases,
                           const at::Tensor& meta, const at::Tensor& tbl, const TList& caches, const IList& srcOffsets,
                           const IList& rowBytesList, const IList& dstBlockStrides, int64_t pageRows,
                           int64_t blockScale) {
  TORCH_CHECK(IsExpectedDevice(ids) && pageRows > 0 && pageRows <= skv::kMaxPageRows,
              "Selected copy requires a valid device and page_rows");
  CheckTensor(ids, ids, at::kInt, {-1, -1}, "Invalid selected IDs shape");
  const auto reqs = ids.size(0), cap = ids.size(1);
  TORCH_CHECK(reqs > 0 && reqs <= skv::kMaxRequests && ValidUnionCapacity(cap), "Invalid selected IDs shape");
  CheckTensor(status, ids, at::kInt, {reqs, skv::kCounterStride}, "Invalid selected count or request metadata shape");
  CheckTensor(meta, ids, at::kInt, {reqs, 4}, "Invalid selected count or request metadata shape");

  const int64_t dstPages = ValidatePagedCaches(ids, caches, srcOffsets, rowBytesList, dstBlockStrides, pageRows,
                                               blockScale);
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

  const size_t numComps = caches.size();
  std::vector<at::Tensor> keep = {ids, status, bases, meta, tbl, caches.get(0)};
  if (numComps == 2) {
    keep.push_back(caches.get(1));
  }
  const uint64_t so0 = static_cast<uint64_t>(srcOffsets.get(0)),
                 so1 = numComps == 2 ? static_cast<uint64_t>(srcOffsets.get(1)) : 0ULL;
  const uint32_t rb0 = static_cast<uint32_t>(rowBytesList.get(0)),
                 rb1 = numComps == 2 ? static_cast<uint32_t>(rowBytesList.get(1)) : 0U;
  const uint64_t ds0 = static_cast<uint64_t>(dstBlockStrides.get(0)),
                 ds1 = numComps == 2 ? static_cast<uint64_t>(dstBlockStrides.get(1)) : 0ULL;
  Dispatch("SelectedKvInplaceCopy", ids, std::move(keep), [=](void* s, auto& b) {
    vllm_ascend::launch_selected_kv_inplace_copy(
        s, b[0].data_ptr(), b[1].data_ptr(), b[2].data_ptr(), b[3].data_ptr(), b[4].data_ptr(), b[5].data_ptr(),
        numComps == 2 ? b[6].data_ptr() : nullptr, so0, so1, rb0, rb1, ds0, ds1, static_cast<uint32_t>(numComps),
        static_cast<uint32_t>(pageRows), static_cast<uint32_t>(blockScale), static_cast<uint32_t>(reqs),
        static_cast<uint32_t>(cap), static_cast<uint32_t>(b[2].numel()), static_cast<uint32_t>(b[4].size(0)),
        static_cast<uint32_t>(b[4].size(1)), static_cast<uint32_t>(b[4].stride(0)), static_cast<uint32_t>(dstPages));
  });
}

void SelectedKvBindHybm(const SList& paths) {
  TORCH_CHECK(!paths.empty(), "Selected KV requires candidate HyBM library paths from the active store");
  const auto closeHandle = [](void* handle) { dlclose(handle); };
  for (const std::string& p : paths) {
    if (p.empty()) {
      continue;
    }
    std::unique_ptr<void, decltype(closeHandle)> handle(dlopen(p.c_str(), RTLD_NOW | RTLD_NOLOAD), closeHandle);
    if (!handle) {
      continue;
    }
    auto mapper = reinterpret_cast<HybmMapperFn>(dlsym(handle.get(), "hybm_gva_to_va"));
    if (!mapper) {
      continue;
    }
    // Destroy the lock before closing any temporary handle, including on exceptions.
    auto& st = HybmState();
    std::lock_guard<std::mutex> lock(st.mu);
    TORCH_CHECK(!st.mapper || st.mapper == mapper, "Selected KV HyBM mapper conflicts with an already bound SDK instance");
    if (!st.handle) {
      st.handle = handle.release();
      st.mapper = mapper;
    }
    return;
  }
  TORCH_CHECK(false, "Selected KV requires the already initialized native HyBM SDK (libmf_hybm_core.so)");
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
  const int64_t count = blobGvas.size(0);
  for (int64_t i = 0; i < count; ++i) {
    const uint64_t gva = gvas[i];
    TORCH_CHECK(span <= sizes[i], "Component at index ", i, " exceeds its leased allocation");
    TORCH_CHECK(gva != 0U && gva <= UINT64_MAX - (span - 1U), "Component at index ", i,
                " has no contiguous device byte span");
    // The device copy kernel indexes rows via linear offsets from a single base UVA (va0).
    // Probe gva, gva + span - 1, and every 2 MiB HUGEPAGE_PROBE_STEP boundary via hybm_gva_to_va
    // to verify that [gva, gva + span) maps linearly to one contiguous device VA span without
    // crossing non-contiguous HyBM hugepage slabs.
    uint64_t va0 = 0;
    const int32_t rc0 = mapper(gva, HYBM_DEVICE_MEMORY, &va0);
    if ((rc0 != 0 || va0 == 0U) && allowUnmapped) {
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
    dst[i] = contigOk ? va0 : 0ULL;
  }
  OnSimBasesExported(dst, count, span);
  return out;
}

std::vector<int64_t> SelectedKvUnionLayout() {
#ifndef SELECTED_KV_HOST_SIM
  // torch.ops.load_library runs the CANN image constructors without PyInit.
  TORCH_CHECK(!direct_kernel_soc_query_failed(),
              "aclrtGetSocName returned no SoC name while initializing Selected KV kernels. "
              "Check the CANN runtime and NPU device access.");
#endif
  return {skv::kUnionCores, skv::kBitmapWordBits, skv::kHistoryIdsPerCoreTile, skv::kBitmapWordsPerCoreTile,
          skv::kCounterStride, skv::kMaxPartialBitmapWords, skv::kUnionScratchStatusWords, skv::kMaxHistoryTokens,
          skv::kMaxRequests, skv::kMaxBatchedTokens, skv::kMaxTopkWidth, skv::kMaxPageRows, skv::kMaxCopyBytes,
          skv::kMaxTableColumns, skv::kUnionCapacityAlignment};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(SELECTED_KV_NS, m) {
  m.def("selected_kv_union_layout() -> int[]");
  m.impl("selected_kv_union_layout", c10::DispatchKey::CompositeExplicitAutograd, SelectedKvUnionLayout);
  m.def("selected_kv_union_plan(Tensor topk, Tensor(a!)[] scratch, Tensor(b!)[] outputs, Tensor metadata, "
        "int capacity) -> ()");
  m.def("selected_kv_inplace_copy(Tensor ids, Tensor status, Tensor object_bases, Tensor metadata, Tensor table, "
        "Tensor(a!)[] caches, int[] src_offsets, int[] row_bytes, int[] dst_block_strides, int page_rows, "
        "int block_scale=1) -> ()");
  m.def("selected_kv_bind_hybm(str[] candidate_paths) -> ()");
  m.impl("selected_kv_bind_hybm", c10::DispatchKey::CompositeExplicitAutograd, SelectedKvBindHybm);
  m.def("selected_kv_export_bases(Tensor blob_gvas, Tensor blob_sizes, int span_bytes, bool allow_unmapped=False)"
        " -> Tensor");
  m.impl("selected_kv_export_bases", c10::DispatchKey::CPU, SelectedKvExportBases);
}
TORCH_LIBRARY_IMPL(SELECTED_KV_NS, SELECTED_KV_BACKEND, m) {
  m.impl("selected_kv_union_plan", SelectedKvUnionPlan);
  m.impl("selected_kv_inplace_copy", SelectedKvInplaceCopy);
}
TORCH_LIBRARY_IMPL(SELECTED_KV_NS, Meta, m) {
  using T = const at::Tensor&;
  m.impl("selected_kv_union_plan", +[](T, const TList&, const TList&, T, int64_t) {});
  m.impl("selected_kv_inplace_copy",
         +[](T, T, T, T, T, const TList&, const IList&, const IList&, const IList&, int64_t, int64_t) {});
  m.impl("selected_kv_export_bases", +[](T g, T, int64_t, bool) { return at::empty_like(g); });
}
