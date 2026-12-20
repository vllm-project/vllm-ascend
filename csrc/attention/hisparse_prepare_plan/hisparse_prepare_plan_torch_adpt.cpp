// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include "../../aclnn_torch_adapter/hisparse_op_api.h"
#include <torch_npu/csrc/core/npu/NPUGuard.h>

namespace {

// Include padding between rows in the bounded 1-D view, without packing a
// strided table on AI Core. The kernel gets logical widths and row pitches.
at::Tensor storage_span(const at::Tensor& table, int64_t rows) {
  TORCH_CHECK(table.dim() == 2 && table.size(0) >= rows && table.size(1) > 0 &&
                  table.stride(1) == 1 && table.stride(0) >= table.size(1),
              "HiSparse plan requires non-overlapping row-major tables");
  return table.as_strided({(rows - 1) * table.stride(0) + table.size(1)}, {1});
}

template <bool meta>
void prepare_plan(const at::Tensor& starts, const at::Tensor& requests, const at::Tensor& lengths,
                  const at::Tensor& states, const at::Tensor& source, const at::Tensor& resident,
                  const at::Tensor& hot, at::Tensor last_hot, at::Tensor last_pages, at::Tensor last_seq,
                  at::Tensor tables, at::Tensor valid, at::Tensor entries, at::Tensor ends,
                  at::Tensor seq, at::Tensor first, at::Tensor bulk, int64_t page_stride) {
  const int64_t rows = lengths.numel();
  const int64_t capacity = states.numel();
  TORCH_CHECK(rows > 0 && capacity >= rows && capacity <= INT32_MAX && page_stride > 0 &&
                  page_stride <= INT32_MAX && valid.numel() == 1 && starts.numel() == rows + 1 &&
                  requests.numel() > 0, "Invalid HiSparse plan batch or page stride");
  const auto device = starts.device();
  auto src = storage_span(source, rows);
  auto res = storage_span(resident, capacity);
  auto hot_ids = storage_span(hot, rows);
  const int64_t sw = source.size(1), ss = source.stride(0);
  const int64_t rw = resident.size(1), rs = resident.stride(0);
  const int64_t hw = hot.size(1), hs = hot.stride(0);
  TORCH_CHECK(tables.dim() == 3 && tables.size(0) == 3 && tables.size(1) == capacity &&
                  tables.size(2) == std::max({sw, rw, hw}), "Invalid HiSparse plan table buffer");
  TORCH_CHECK(last_hot.dim() == 2 && last_hot.size(0) == capacity + 1 && last_hot.size(1) == hw,
              "HiSparse hot-page history must include a scratch row");
  for (const auto& t : {last_pages, last_seq}) {
    TORCH_CHECK(t.numel() == capacity + 1, "HiSparse plan history requires an extra scratch row");
  }
  for (const auto& t : {entries, ends, seq, first, bulk}) {
    TORCH_CHECK(t.numel() == rows, "Invalid HiSparse plan output length");
  }
  auto keepalive = std::vector<at::Tensor>{starts, requests, lengths, states, src, res, hot_ids,
      last_hot, last_pages, last_seq, tables, valid, entries, ends, seq, first, bulk};
  for (const auto& t : keepalive) {
    TORCH_CHECK(t.device() == device && t.scalar_type() == at::kInt && t.is_contiguous(),
                "HiSparse plan requires contiguous int32 buffers on one device");
  }
  if constexpr (!meta) {
    c10_npu::NPUGuard guard(device);
    static const vllm_ascend::hisparse::OrderedOp launch("aclnnHisparsePreparePlan");
    launch(keepalive, starts, requests, lengths, states, src, res,
                         hot_ids, last_hot, last_pages, last_seq, tables, valid, entries, ends, seq, first,
                         bulk, page_stride, sw, ss, rw, rs, hw, hs);
  }
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("hisparse_prepare_plan(Tensor starts, Tensor requests, Tensor lengths, Tensor states,"
          " Tensor source, Tensor resident, Tensor hot, Tensor(a!) last_hot, Tensor(b!) last_pages,"
          " Tensor(c!) last_seq, Tensor(d!) tables, Tensor(e!) valid, Tensor(f!) entries,"
          " Tensor(g!) ends, Tensor(h!) seq, Tensor(i!) first, Tensor(j!) bulk, int page_stride) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, ops) {
  ops.impl("hisparse_prepare_plan", &prepare_plan<false>);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
  ops.impl("hisparse_prepare_plan", &prepare_plan<true>);
}
