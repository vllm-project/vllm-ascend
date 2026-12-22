// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include "ling_csa.h"

namespace ling_csa {
namespace {
at::Tensor DecodeMeta(const at::Tensor& q, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                      const at::Tensor&, int64_t) {
    return at::empty({q.size(0), TOKENS}, q.options().dtype(at::kInt));
}

at::Tensor DecodeNpu(const at::Tensor& q, const at::Tensor& weights, const at::Tensor& cache,
                     const at::Tensor& table, const at::Tensor& visible, int64_t capacity) {
    TORCH_CHECK(q.device().is_privateuseone() && weights.device() == q.device() && cache.device() == q.device() &&
                table.device() == q.device() && visible.device() == q.device(), "Ling CSA inputs must share an NPU");
    TORCH_CHECK(q.dim() == 3 && q.size(1) == HEADS && q.size(2) == DIM && q.scalar_type() == at::kBFloat16 &&
                q.is_contiguous(), "expected contiguous BF16 query [tokens,32,128]");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == q.size(0) && weights.size(1) == HEADS &&
                weights.scalar_type() == at::kFloat && weights.is_contiguous(), "expected FP32 gates [tokens,32]");
    TORCH_CHECK(cache.dim() == 4 && cache.size(0) > 0 && cache.size(0) <= INT32_MAX &&
                (cache.size(1) == 32 || cache.size(1) == 160) && cache.size(2) == 1 && cache.size(3) == DIM &&
                cache.stride(0) >= cache.size(1) * DIM && cache.stride(0) % 16 == 0 &&
                cache.stride(1) == DIM && cache.stride(3) == 1 && cache.scalar_type() == at::kBFloat16,
                "expected BF16 index cache [pages,32|160,1,128] with aligned page stride");
    TORCH_CHECK(capacity > 0 && capacity <= MAX_GROUPS, "invalid group capacity");
    TORCH_CHECK(table.dim() == 2 && table.size(0) > 0 && table.size(0) <= 32 &&
                table.stride(1) == 1 && table.stride(0) <= INT32_MAX && table.scalar_type() == at::kInt &&
                table.size(1) >= (capacity + cache.size(1) - 1) / cache.size(1), "invalid int32 block table");
    TORCH_CHECK(visible.dim() == 2 && visible.size(0) == table.size(0) && visible.numel() == q.size(0) &&
                (visible.size(1) == 1 || visible.size(1) == 6) && visible.is_contiguous() &&
                visible.scalar_type() == at::kInt, "expected contiguous visible lengths [requests,1|6]");
    const c10_npu::OptionalNPUGuard guard(q.device());
    auto out = DecodeMeta(q, weights, cache, table, visible, capacity);
    const auto tiles = (capacity + KEEP - 1) / KEEP;
    // Reuse a bounded wave of scratch across the batch, including graph capture at 1M.
    const int64_t lanes = std::min<int64_t>(visible.size(0), WAVE);
    const int64_t rows = std::min<int64_t>(visible.size(1), QUERY_TILE);
    auto scratch = at::empty({lanes, rows, tiles, DOTS_PER_TILE + PAIRS_PER_TILE}, weights.options());
    // OpCommand preserves stream order. Do not drain the host queue when taking its handle.
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand cmd;
    cmd.Name("LingCsaDecode");
    // All launches and allocations use this stream. Keep just their addresses
    // in the command queue so later layers can immediately reuse the scratch.
    cmd.SetCustomHandler([stream, query = q.data_ptr(), gates = weights.data_ptr(), keys = cache.data_ptr(),
                          blocks = table.data_ptr(), lengths = visible.data_ptr(), workspace = scratch.data_ptr(),
                          output = out.data_ptr(), batch = table.size(0), width = visible.size(1), pages = cache.size(0),
                          pageSize = cache.size(1), pageStride = cache.stride(0), tableStride = table.stride(0),
                          capacity]() -> int {
        Decode(stream, query, gates, keys, blocks, lengths, workspace, output, batch, width, pages, pageSize,
               pageStride, tableStride, capacity);
        return 0;
    });
    cmd.Run();
    return out;
}

at::Tensor PackMeta(const at::Tensor& groups, const at::Tensor&, bool grouped) {
    return at::empty({groups.size(0), grouped ? KEEP + 1 : TOKENS}, groups.options().dtype(at::kInt));
}

at::Tensor PackNpu(const at::Tensor& groups, const at::Tensor& positions, bool grouped) {
    TORCH_CHECK(groups.device().is_privateuseone() && groups.device() == positions.device() &&
                groups.dim() == 2 && groups.size(0) <= MAX_GROUPS * RATIO && groups.size(1) == KEEP &&
                groups.is_contiguous() && groups.scalar_type() == at::kFloat, "expected FP32 group IDs [tokens,512]");
    TORCH_CHECK(positions.dim() == 1 && positions.size(0) >= groups.size(0) &&
                positions.scalar_type() == at::kLong && positions.is_contiguous(), "invalid int64 positions");
    const c10_npu::OptionalNPUGuard guard(groups.device());
    auto out = PackMeta(groups, positions, grouped);
    if (groups.size(0) == 0) {
        return out;
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand cmd;
    cmd.Name("LingCsaPack");
    // The NPU queue may destroy the callback under its enqueue lock on
    // a background thread. Avoid releasing a Python-owned tensor there.
    cmd.SetCustomHandler([stream, ids = groups.data_ptr(), pos = positions.data_ptr(), output = out.data_ptr(),
                          rows = groups.size(0), grouped]() -> int {
        Pack(stream, ids, pos, output, rows, grouped);
        return 0;
    });
    cmd.Run();
    return out;
}

void CheckRepairInputs(const at::Tensor& q, const at::Tensor& gates, const at::Tensor& cache,
                       const at::Tensor& table, const at::Tensor& positions) {
    const auto rows = q.size(0);
    TORCH_CHECK(q.device().is_privateuseone() && gates.device() == q.device() && cache.device() == q.device() &&
                table.device() == q.device() && positions.device() == q.device(), "Ling CSA repair inputs must share an NPU");
    TORCH_CHECK(rows > 0 && rows <= MAX_GROUPS * RATIO && q.dim() == 3 && q.size(1) == HEADS &&
                q.size(2) == DIM && q.scalar_type() == at::kBFloat16 && q.is_contiguous() &&
                gates.sizes() == at::IntArrayRef({rows, HEADS}) && gates.scalar_type() == at::kFloat &&
                gates.is_contiguous(), "invalid index queries or gates");
    TORCH_CHECK(cache.dim() == 4 && cache.size(0) > 0 && cache.size(0) <= INT32_MAX &&
                (cache.size(1) == 32 || cache.size(1) == 160) && cache.size(2) == 1 && cache.size(3) == DIM &&
                cache.stride(0) >= cache.size(1) * DIM && cache.stride(0) % 16 == 0 && cache.stride(1) == DIM &&
                cache.stride(3) == 1 && cache.scalar_type() == at::kBFloat16, "invalid index cache");
    TORCH_CHECK(table.dim() == 2 && table.size(0) == 1 && table.size(1) > 0 && table.size(1) <= MAX_GROUPS &&
                table.stride(1) == 1 && table.scalar_type() == at::kInt &&
                positions.numel() == rows && positions.is_contiguous() && positions.scalar_type() == at::kLong,
                "invalid CSA table or positions");
}

void RepairNpu(const at::Tensor& q, const at::Tensor& gates, const at::Tensor& cache, const at::Tensor& table,
               const at::Tensor& positions, const at::Tensor& flags, at::Tensor& keys) {
    CheckRepairInputs(q, gates, cache, table, positions);
    const auto rows = q.size(0);
    TORCH_CHECK(flags.device() == q.device() && keys.device() == q.device() &&
                flags.numel() == rows && flags.is_contiguous() && flags.scalar_type() == at::kInt &&
                keys.sizes() == at::IntArrayRef({rows, KEEP}) && keys.scalar_type() == at::kFloat &&
                keys.is_contiguous(), "invalid CSA repair metadata");
    const c10_npu::OptionalNPUGuard guard(q.device());
    auto scratch = at::empty({REPAIR_CORES, REPAIR_BUFFERS, 2, DOTS_PER_TILE}, gates.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand cmd;
    cmd.Name("LingCsaRepair");
    cmd.SetCustomHandler([stream, rows, query = q.data_ptr(), weights = gates.data_ptr(), bank = cache.data_ptr(),
                          blocks = table.data_ptr(), pos = positions.data_ptr(), mask = flags.data_ptr(),
                          out = keys.data_ptr(), tmp = scratch.data_ptr(), pages = cache.size(0),
                          pageSize = cache.size(1), stride = cache.stride(0), columns = table.size(1)]() -> int {
        Repair(stream, query, weights, bank, blocks, pos, mask, out, tmp, rows, pages, pageSize, stride, columns);
        return 0;
    });
    cmd.Run();
}

void RepairMeta(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                const at::Tensor&, const at::Tensor&, at::Tensor&) {}

using KvPair = std::tuple<at::Tensor, at::Tensor>;

KvPair SelectMeta(const at::Tensor& q, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                  const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&) {
    auto opts = q.options().dtype(at::kInt);
    return {at::empty({q.size(0), KEEP + 1}, opts), at::empty({q.size(0)}, opts)};
}

KvPair SelectNpu(const at::Tensor& q, const at::Tensor& gates, const at::Tensor& cache,
                 const at::Tensor& table, const at::Tensor& positions, const at::Tensor& ids,
                 const at::Tensor& values, const at::Tensor& length) {
    CheckRepairInputs(q, gates, cache, table, positions);
    const auto rows = q.size(0);
    TORCH_CHECK(ids.device() == q.device() && values.device() == q.device() && length.device() == q.device() &&
                ids.is_contiguous() && values.is_contiguous() && ids.scalar_type() == at::kInt &&
                values.scalar_type() == at::kFloat && ids.numel() == rows * (KEEP + 1) &&
                values.sizes() == ids.sizes() && length.scalar_type() == at::kInt && length.numel() == 1,
                "invalid Ling CSA candidates or sequence length");
    const c10_npu::OptionalNPUGuard guard(q.device());
    auto result = SelectMeta(q, gates, cache, table, positions, ids, values, length);
    auto scratch = at::empty({REPAIR_CORES, REPAIR_BUFFERS, 2, DOTS_PER_TILE}, gates.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand cmd;
    cmd.Name("LingCsaSelect");
    cmd.SetCustomHandler([stream, rows, query = q.data_ptr(), weights = gates.data_ptr(), bank = cache.data_ptr(),
                          blocks = table.data_ptr(), pos = positions.data_ptr(), candidates = ids.data_ptr(),
                          scores = values.data_ptr(), len = length.data_ptr(), mask = std::get<1>(result).data_ptr(),
                          out = std::get<0>(result).data_ptr(), tmp = scratch.data_ptr(), pages = cache.size(0),
                          pageSize = cache.size(1), stride = cache.stride(0), columns = table.size(1)]() -> int {
        Select(stream, query, weights, bank, blocks, pos, candidates, scores, len, mask, out, tmp,
               rows, pages, pageSize, stride, columns);
        return 0;
    });
    cmd.Run();
    return result;
}

KvPair GatherMeta(const at::Tensor& key, const at::Tensor& rope, const at::Tensor& slots) {
    const auto pages = slots.size(0) * GATHER_PAGES;
    return {at::empty({pages, MLA_PAGE, 1, MLA_KEY}, key.options()),
            at::empty({pages, MLA_PAGE, 1, MLA_ROPE}, rope.options())};
}

KvPair GatherNpu(const at::Tensor& key, const at::Tensor& rope, const at::Tensor& slots) {
    TORCH_CHECK(key.device().is_privateuseone() && rope.device() == key.device() && slots.device() == key.device(),
                "Ling gather requires three tensors on one NPU");
    const auto pages = key.size(0);
    auto valid = [pages](const at::Tensor& x, int64_t d) {
        return x.sizes() == at::IntArrayRef({pages, MLA_PAGE, 1, d}) && x.scalar_type() == at::kBFloat16 &&
               x.stride(0) >= MLA_PAGE * d && x.stride(0) % d == 0 && x.stride(1) == d && x.stride(3) == 1;
    };
    TORCH_CHECK(pages > 0 && pages <= INT32_MAX / MLA_PAGE && valid(key, MLA_KEY) && valid(rope, MLA_ROPE),
                "expected BF16 [pages,128,1,512|64] MLA cache");
    TORCH_CHECK(slots.dim() == 2 && slots.size(0) > 0 && slots.size(0) <= 32 * 6 &&
                slots.size(1) == GATHER_PAGES * MLA_PAGE && slots.scalar_type() == at::kInt &&
                slots.is_contiguous(), "expected padded int32 slots");
    const c10_npu::OptionalNPUGuard guard(key.device());
    auto out = GatherMeta(key, rope, slots);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand cmd;
    cmd.Name("LingCsaGather");
    cmd.SetCustomHandler([stream, pages, k = key.data_ptr(), r = rope.data_ptr(), src = slots.data_ptr(),
                          dstK = std::get<0>(out).data_ptr(), dstR = std::get<1>(out).data_ptr(),
                          rows = slots.size(0), ks = key.stride(0), rs = rope.stride(0)]() -> int {
        GatherKv(stream, k, r, src, dstK, dstR, rows, pages, ks, rs);
        return 0;
    });
    cmd.Run();
    return out;
}
}  // namespace
}  // namespace ling_csa

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
    ops.def("ling_csa_select(Tensor q, Tensor gates, Tensor cache, Tensor table, Tensor positions, "
            "Tensor ids, Tensor values, Tensor length) -> (Tensor, Tensor)");
    ops.impl("ling_csa_select", c10::DispatchKey::PrivateUse1, &ling_csa::SelectNpu);
    ops.impl("ling_csa_select", c10::DispatchKey::Meta, &ling_csa::SelectMeta);
    ops.def("ling_csa_repair_(Tensor q, Tensor gates, Tensor cache, Tensor table, Tensor positions, "
            "Tensor flags, Tensor(a!) keys) -> ()");
    ops.impl("ling_csa_repair_", c10::DispatchKey::PrivateUse1, &ling_csa::RepairNpu);
    ops.impl("ling_csa_repair_", c10::DispatchKey::Meta, &ling_csa::RepairMeta);
    ops.def("ling_csa_gather(Tensor key, Tensor rope, Tensor slots) -> (Tensor, Tensor)");
    ops.impl("ling_csa_gather", c10::DispatchKey::PrivateUse1, &ling_csa::GatherNpu);
    ops.impl("ling_csa_gather", c10::DispatchKey::Meta, &ling_csa::GatherMeta);
    ops.def("ling_csa_decode(Tensor query, Tensor weights, Tensor cache, Tensor table, Tensor visible, int capacity) "
            "-> Tensor");
    ops.impl("ling_csa_decode", c10::DispatchKey::PrivateUse1, &ling_csa::DecodeNpu);
    ops.impl("ling_csa_decode", c10::DispatchKey::Meta, &ling_csa::DecodeMeta);
    ops.def("ling_csa_pack(Tensor groups, Tensor positions, bool grouped) -> Tensor");
    ops.impl("ling_csa_pack", c10::DispatchKey::PrivateUse1, &ling_csa::PackNpu);
    ops.impl("ling_csa_pack", c10::DispatchKey::Meta, &ling_csa::PackMeta);
}
