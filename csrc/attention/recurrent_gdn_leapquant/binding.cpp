// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include <ATen/ATen.h>
#include <acl/acl_rt.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include "decode.h"

namespace GdnReplay {
using at::Tensor;
using Optional = std::optional<Tensor>;

static uint8_t *Ptr(const Tensor &t)
{
    return static_cast<uint8_t *>(t.data_ptr());
}

// MRV2 workers normally stay on one device. Avoid a runtime query per layer.
static uint32_t VectorCores(int device)
{
    static thread_local int cached = -1;
    static thread_local int64_t cores = 0;
    if (cached != device) {
        int64_t value = 0;
        TORCH_CHECK(aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &value) == ACL_SUCCESS &&
                    value > 0 && value <= UINT16_MAX / 4, "Cannot query vector core count for GDN");
        cores = value;
        cached = device;
    }
    return uint32_t(cores);
}

template<bool META>
static Ring CheckRing(const Tensor &data, const Tensor &ids, int64_t n, const Page &page, at::Device device)
{
    const auto bytes = page.cursor - page.d;
    TORCH_CHECK(data.device() == device && data.scalar_type() == at::kFloat && data.dim() == 2 &&
                data.size(0) > 0 && data.size(0) <= INT32_MAX && data.size(1) == bytes / sizeof(float) &&
                data.is_contiguous(), "Invalid GDN request ring");
    TORCH_CHECK(ids.device() == device && ids.scalar_type() == at::kInt && ids.dim() == 1 &&
                ids.numel() == n && ids.is_contiguous(), "Invalid GDN request slots");
    if constexpr (META) return {};
    return {reinterpret_cast<uintptr_t>(Ptr(data)), reinterpret_cast<uintptr_t>(Ptr(ids)),
            bytes, uint32_t(data.size(0))};
}

template<bool META>
static Tensor AppendImpl(const Tensor &pool, const Tensor &ids, const Tensor &lengths, int64_t blockSize,
                         const Tensor &q, const Tensor *k, const Tensor *v, const Tensor &gate, const Tensor &beta,
                         const Tensor &out, const Optional &logA, const Optional &bias, const Optional &positions,
                     const Tensor &ring, const Tensor &slots)
{
    // Packed QKV shares one storage and one row stride. Resolve byte
    // offsets directly, without dispatching narrow/view/unsqueeze per layer.
    const bool packed = k == nullptr;
    const auto n = ids.numel();
    TORCH_CHECK(packed ? q.dim() == 2 : (q.dim() == 4 && v->dim() == 4), "Invalid GDN projection shape");
    const auto hv = packed ? logA->numel() : v->size(2);
    TORCH_CHECK(hv > 0 && hv <= 48, "Invalid GDN value heads");
    const auto hk = packed ? (q.size(1) / DIM - hv) / 2 : q.size(2);
    TORCH_CHECK(hk > 0 && hv % hk == 0, "Invalid grouped GDN heads");
    TORCH_CHECK(blockSize > 0 && blockSize <= INT32_MAX && n <= UINT16_MAX / hv, "Invalid GDN launch size");
    auto page = Page::Make(hk, hv);
    TORCH_CHECK(hk == 8 && hv == 24 && pool.size(0) > 0, "K64 requires 8 K heads and 24 V heads");
    auto history = CheckRing<META>(ring, slots, n, page, pool.device());
    page.cursor = page.d;
    const auto words = (page.cursor + BLOCK) / sizeof(int32_t);
    TORCH_CHECK(pool.scalar_type() == at::kInt && pool.dim() == 2 && pool.size(0) <= INT32_MAX &&
                pool.size(1) == words && pool.stride(0) >= words && pool.stride(1) == 1, "Invalid GDN page storage");
    auto check = [&](const Tensor &x, at::ScalarType dtype, at::IntArrayRef shape, bool contiguous = true) {
        TORCH_CHECK(x.device() == pool.device() && x.scalar_type() == dtype && x.sizes() == shape &&
                    (contiguous ? x.is_contiguous() : (x.stride(3) == 1 && x.stride(2) == DIM)),
                    "Expected GDN ", dtype, " with shape ", shape, " on ", pool.device(), " and packed heads");
    };
    check(ids, at::kInt, {n});
    check(lengths, at::kInt, {n});
    if (positions) check(*positions, at::kInt, {n});
    check(out, at::kBFloat16, {n, hv, DIM});
    const bool raw = logA.has_value();
    TORCH_CHECK(raw == bias.has_value(), "A_log and dt_bias must both be present or absent");
    if (packed) {
        const auto width = (2 * hk + hv) * DIM;
        TORCH_CHECK(q.device() == pool.device() && q.scalar_type() == at::kBFloat16 && q.size(0) == n &&
                    q.size(1) == width && q.stride(1) == 1 && q.stride(0) >= width, "Invalid packed GDN QKV");
        check(gate, at::kBFloat16, {n, hv});
        check(beta, at::kBFloat16, {n, hv});
    } else {
        check(q, at::kBFloat16, {1, n, hk, DIM}, false);
        check(*k, at::kBFloat16, {1, n, hk, DIM}, false);
        check(*v, at::kBFloat16, {1, n, hv, DIM}, false);
        check(gate, raw ? at::kBFloat16 : at::kFloat, {1, n, hv});
        check(beta, gate.scalar_type(), {1, n, hv});
    }
    if (raw) {
        check(*logA, at::kFloat, {hv});
        check(*bias, at::kFloat, {hv});
    }
    if constexpr (META) return at::empty({n}, ids.options().dtype(at::kBool));
    c10_npu::NPUGuard guard(pool.device());
    auto due = at::empty({n}, ids.options().dtype(at::kBool));
    if (!n) return due;
    const bool snapshot = !positions.has_value();
    auto pos = snapshot ? at::empty_like(ids) : *positions;
    const int64_t rowBytes = q.stride(packed ? 0 : 1) * 2;
    const int64_t keyBytes = hk * DIM * 2;
    auto *query = Ptr(q);
    Tiling t{page, pool.stride(0) * 4, rowBytes, packed ? rowBytes : k->stride(1) * 2,
             packed ? rowBytes : v->stride(1) * 2,
             uint32_t(pool.size(0)), uint32_t(n), uint32_t(hv), uint32_t(hv / hk), uint32_t(blockSize), VectorCores(pool.get_device()), history};
    TORCH_CHECK(t.cores >= 2 && t.cores % 2 == 0, "K64 requires paired vector cores");
    // Consumed on the same stream, including during graph capture.
    auto codes = at::empty({n, 8, hk, DIM}, pool.options().dtype(at::kChar));
    auto scales = at::empty({n, 8, hk}, pool.options().dtype(at::kFloat));
    t.codes = reinterpret_cast<uintptr_t>(Ptr(codes));
    t.scales = reinterpret_cast<uintptr_t>(Ptr(scales));
    Inputs x{Ptr(pool), Ptr(ids), Ptr(lengths), Ptr(pos), query,
             packed ? query + keyBytes : Ptr(*k), packed ? query + 2 * keyBytes : Ptr(*v), Ptr(gate), Ptr(beta),
             raw ? Ptr(*logA) : nullptr, raw ? Ptr(*bias) : nullptr, Ptr(out), Ptr(due)};
    // Submit in torch-npu queue order, including the optional snapshot.
    // The allocator reuses scratch on this same ordered stream.
    auto stream = c10_npu::getCurrentNPUStream();
    at_npu::native::OpCommand::RunOpApiV2("GdnReplayProject", [stream, x, t, snapshot, raw]() -> int {
        Launch(stream.stream(false), x, t, snapshot, raw);
        return 0;
    });
    return due;
}

template<bool META>
static Tensor Append(const Tensor &pool, const Tensor &ids, const Tensor &lengths, int64_t blockSize,
                     const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &gate, const Tensor &beta,
                     const Tensor &out, const Optional &logA, const Optional &bias, const Optional &positions,
                     const Tensor &ring, const Tensor &slots)
{
    return AppendImpl<META>(pool, ids, lengths, blockSize, q, &k, &v, gate, beta, out, logA, bias, positions, ring, slots);
}

template<bool META>
static Tensor Packed(const Tensor &pool, const Tensor &ids, const Tensor &lengths, int64_t blockSize,
                     const Tensor &qkv, const Tensor &gate, const Tensor &beta, const Tensor &out,
                     const Tensor &logA, const Tensor &bias, const Optional &positions,
                     const Tensor &ring, const Tensor &slots)
{
    return AppendImpl<META>(pool, ids, lengths, blockSize, qkv, nullptr, nullptr, gate, beta, out, logA, bias, positions, ring, slots);
}

static uintptr_t Addr(const Tensor &x)
{
    return reinterpret_cast<uintptr_t>(x.data_ptr());
}

template<bool META>
static Tensor Snapshots(at::TensorList pools, at::TensorList ids, at::TensorList lengths,
                        int64_t hk, int64_t hv)
{
    const auto depth = pools.size();
    TORCH_CHECK(depth && depth <= SNAPSHOT_LAYERS && ids.size() == depth && lengths.size() == depth,
                "Invalid GDN snapshot group");
    TORCH_CHECK(hk > 0 && hv > 0 && hv <= 48 && hv % hk == 0, "Invalid GDN snapshot heads");
    const auto n = ids[0].numel();
    TORCH_CHECK(n > 0 && n <= UINT16_MAX / depth, "Invalid GDN snapshot rows");
    const auto page = Page::Make(hk, hv);
    TORCH_CHECK(hk == 8 && hv == 24, "Invalid K64 snapshot layout");
    const uint32_t cursor = page.d;
    const auto words = (cursor + BLOCK) / sizeof(int32_t);
    const auto device = pools[0].device();
    SnapshotGroup t{};
    for (size_t i = 0; i < depth; ++i) {
        const auto &pool = pools[i];
        TORCH_CHECK(pool.device() == device && pool.scalar_type() == at::kInt && pool.dim() == 2 &&
                    pool.size(0) <= INT32_MAX && pool.size(1) == words && pool.stride(1) == 1 &&
                    pool.stride(0) >= words, "Invalid GDN snapshot pages");
        for (const auto &x : {ids[i], lengths[i]}) {
            TORCH_CHECK(x.device() == device && x.scalar_type() == at::kInt && x.dim() == 1 &&
                        x.numel() == n && x.is_contiguous(), "Invalid GDN snapshot metadata");
        }
        if constexpr (!META) {
            t.layers[i] = {Addr(pool), Addr(ids[i]), Addr(lengths[i]), pool.stride(0) * 4,
                           uint32_t(pool.size(0)), cursor};
        }
    }
    auto result = at::empty({int64_t(depth), n}, ids[0].options());
    if constexpr (META) return result;
    c10_npu::NPUGuard guard(device);
    t.rows = n;
    t.depth = depth;
    t.positions = Addr(result);
    auto stream = c10_npu::getCurrentNPUStream();
    at_npu::native::OpCommand::RunOpApiV2("GdnReplayGroupSnapshot", [stream, t]() -> int {
        LaunchSnapshots(stream.stream(false), t);
        return 0;
    });
    return result;
}

template<bool META>
static void Refit(at::TensorList pools, at::TensorList ids, at::TensorList masks, at::TensorList bases,
                  int64_t hk, int64_t hv, const Optional &rows, bool knownDue,
                  at::TensorList rings, const Tensor &slots)
{
    const auto count = pools.size();
    TORCH_CHECK(count && count <= MAX_LAYERS && ids.size() == count && bases.size() == count &&
                masks.size() == count, "Invalid GDN checkpoint group");
    TORCH_CHECK(hk > 0 && hv > 0 && hv <= 48 && hv % hk == 0, "Invalid GDN checkpoint heads");
    const auto n = ids[0].numel();
    const auto tasks = rows ? rows->numel() : n;
    TORCH_CHECK(n <= INT32_MAX && tasks <= n && tasks * hv * count <= INT32_MAX, "Invalid GDN work size");
    const auto device = pools[0].device();
    auto check = [&](const Tensor &x, at::ScalarType dtype, at::IntArrayRef shape) {
        TORCH_CHECK(x.device() == device && x.scalar_type() == dtype && x.sizes() == shape && x.is_contiguous(),
                    "Expected contiguous GDN ", dtype, " ", shape, " on ", device);
    };
    if (rows) check(*rows, at::kInt, {tasks});
    Checkpoint t{};
    t.page = Page::Make(hk, hv);
    TORCH_CHECK(hk == 8 && hv == 24 && rings.size() == count, "Invalid K64 refit layout");
    const auto fullPage = t.page;
    t.page.cursor = t.page.d;
    t.count = n;
    t.tasks = tasks;
    t.heads = hv;
    t.group = hv / hk;
    t.depth = count;
    if constexpr (!META) t.cores = VectorCores(device.index());
    const auto words = (t.page.cursor + BLOCK) / sizeof(int32_t);
    for (size_t i = 0; i < count; ++i) {
        auto &pool = pools[i];
        TORCH_CHECK(pool.device() == device && pool.scalar_type() == at::kInt && pool.dim() == 2 &&
                    pool.size(0) <= INT32_MAX && pool.size(1) == words && pool.stride(1) == 1 &&
                    pool.stride(0) >= words, "Invalid GDN checkpoint pages");
        check(ids[i], at::kInt, {n});
        check(masks[i], at::kBool, {n});
        check(bases[i], at::kFloat, {DIM, RANK});
        auto history = CheckRing<META>(rings[i], slots, n, fullPage, device);
        if constexpr (!META) {
            t.layers[i] = {Addr(pool), Addr(ids[i]), Addr(masks[i]), Addr(bases[i]),
                           pool.stride(0) * 4, uint32_t(pool.size(0)), history};
        }
    }
    if constexpr (META) return;
    if (!tasks) return;
    t.rows = rows ? Addr(*rows) : 0;
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream();
    at_npu::native::OpCommand::RunOpApiV2("GdnReplayRefit", [stream, t, knownDue]() -> int {
        LaunchCheckpoint(stream.stream(false), t, knownDue);
        return 0;
    });
}

#ifdef GDN_DIRECT_PREFILL
template<bool META>
static Tensor DirectPrefill(const Tensor &pool, const Tensor &ids, const Tensor &basis, const Tensor &cu,
                            const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g,
                            const Tensor &beta, const Tensor &initial, double scale)
{
    const auto device = pool.device();
    const int64_t n = ids.numel();
    TORCH_CHECK(v.dim() == 4 && q.dim() == 4, "Expected BNSD FLA inputs");
    const auto hk = q.size(1), hv = v.size(1), tokens = v.size(2);
    TORCH_CHECK(n > 0 && n <= 0x0fffffff && tokens > 0 && tokens <= INT32_MAX &&
                hk > 0 && hv > 0 && hv <= 48 && hv % hk == 0 && n * hv <= INT32_MAX,
                "Invalid FLA chunk32 dimensions");
    auto check = [&](const Tensor &x, at::ScalarType dtype, at::IntArrayRef shape) {
        TORCH_CHECK(x.device() == device && x.scalar_type() == dtype && x.sizes() == shape && x.is_contiguous(),
                    "Expected contiguous FLA ", dtype, " ", shape, " on ", device);
    };
    check(q, at::kBFloat16, {1, hk, tokens, DIM});
    check(k, at::kBFloat16, q.sizes());
    check(v, at::kBFloat16, {1, hv, tokens, DIM});
    check(g, at::kFloat, {1, hv, tokens});
    check(beta, at::kBFloat16, {1, hv, tokens});
    check(initial, at::kFloat, {n, hv, DIM, DIM});
    check(cu, at::kLong, {n + 1});
    check(ids, at::kInt, {n});
    check(basis, at::kFloat, {DIM, RANK});
    TORCH_CHECK(hk == 8 && hv == 24, "K64 direct prefill requires 8 K and 24 V heads");
    auto page = Page::Make(hk, hv);
    page.cursor = page.d;
    const auto words = (page.cursor + BLOCK) / sizeof(int32_t);
    TORCH_CHECK(pool.scalar_type() == at::kInt && pool.dim() == 2 && pool.size(0) <= INT32_MAX &&
                pool.size(1) == words && pool.stride(0) >= words && pool.stride(1) == 1,
                "Direct FLA requires compact GDN checkpoint pages");
    auto out = at::empty({1, tokens, hv, DIM}, v.options());
    if constexpr (!META) {
        c10_npu::NPUGuard guard(device);
        const auto cores = std::min(uint32_t(n * hv), VectorCores(device.index()) / 2);
        const int64_t elements = cores * Prefill::HALF_STATE + n * hv * Prefill::TAIL;
        auto temp = at::empty({elements}, initial.options());
        Prefill t{page, Addr(pool), Addr(ids), Addr(basis), Addr(temp), pool.stride(0) * 4,
                  uint32_t(pool.size(0)), uint32_t(hv), uint32_t(hk), uint32_t(tokens),
                  uint32_t(n), cores, float(scale)};
        FLAInputs x{Addr(q), Addr(k), Addr(v), Addr(g), Addr(beta), Addr(initial), Addr(cu), Addr(out)};
        auto stream = c10_npu::getCurrentNPUStream();
        at_npu::native::OpCommand::RunOpApiV2("GdnDirectPrefill", [stream, x, t]() -> int {
            LaunchPrefill(stream.stream(false), x, t);
            return 0;
        });
    }
    return out;
}
#endif

TORCH_LIBRARY_FRAGMENT(vllm_ascend, m)
{
#ifdef GDN_DIRECT_PREFILL
    m.def("gdn_ascendc_prefill(Tensor(a!) pool, Tensor ids, Tensor basis, Tensor cu, Tensor q, Tensor k, "
          "Tensor v, Tensor g, Tensor beta, Tensor initial, float scale) -> Tensor");
    m.impl("gdn_ascendc_prefill", c10::DispatchKey::PrivateUse1, &DirectPrefill<false>);
    m.impl("gdn_ascendc_prefill", c10::DispatchKey::Meta, &DirectPrefill<true>);
#endif
    m.def("gdn_ascendc_snapshots(Tensor(a!)[] pools, Tensor[] ids, Tensor[] lengths, "
          "int hk, int hv=False) -> Tensor");
    m.impl("gdn_ascendc_snapshots", c10::DispatchKey::PrivateUse1, &Snapshots<false>);
    m.impl("gdn_ascendc_snapshots", c10::DispatchKey::Meta, &Snapshots<true>);
    m.def("gdn_ascendc_packed(Tensor(a!) pool, Tensor ids, Tensor lengths, int block_size, "
          "Tensor qkv, Tensor gate, Tensor beta, Tensor(b!) out, Tensor log_a, Tensor bias, Tensor? positions, "
          "Tensor(c!) ring, Tensor slots) -> Tensor");
    m.impl("gdn_ascendc_packed", c10::DispatchKey::PrivateUse1, &Packed<false>);
    m.impl("gdn_ascendc_packed", c10::DispatchKey::Meta, &Packed<true>);
    m.def("gdn_ascendc_refit(Tensor(a!)[] pools, Tensor[] ids, Tensor[] masks, Tensor[] bases, "
          "int hk, int hv, Tensor? rows, bool known_due, "
          "Tensor[] rings, Tensor slots) -> ()");
    m.impl("gdn_ascendc_refit", c10::DispatchKey::PrivateUse1, &Refit<false>);
    m.impl("gdn_ascendc_refit", c10::DispatchKey::Meta, &Refit<true>);
    m.def("gdn_ascendc_append(Tensor(a!) pool, Tensor ids, Tensor lengths, int block_size, "
          "Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(b!) out, "
          "Tensor? log_a, Tensor? bias, Tensor? positions, "
          "Tensor(c!) ring, Tensor slots) -> Tensor");
    m.impl("gdn_ascendc_append", c10::DispatchKey::PrivateUse1, &Append<false>);
    m.impl("gdn_ascendc_append", c10::DispatchKey::Meta, &Append<true>);
}
} // namespace GdnReplay
