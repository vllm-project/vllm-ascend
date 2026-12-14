# SPDX-License-Identifier: Apache-2.0
"""Generate the two A3 MegaMoE include overlays. The installed headers stay read-only."""

from pathlib import Path

FILES = ("mega_moe_arch22.h", "mega_moe_kernel_a3.hpp")


def locate(text, anchor, start=0, end=None):
    pos = text.find(anchor, start, end)
    if pos < 0:
        raise ValueError(f"Missing MegaMoE anchor {anchor!r}")
    return pos


def change(text, old, new, count=1):
    found = text.count(old)
    if found != count:
        raise ValueError(f"MegaMoE anchor {old!r} matched {found} times, expected {count}")
    return text.replace(old, new)


def generate(src, w8):
    arch, kernel = ((src / name).read_text() for name in FILES)
    # Keep A3 non-batched epilogues and regular rank sync. Do not select the
    # unrelated short-hidden-size folded activation and BF16 data-copy kernels.
    init = locate(arch, "::Init(")
    end = locate(arch, "\n}", init)
    begin = locate(arch, "    if constexpr (kRoutingIsQuant)", init, end)
    if arch[begin:end].count("GET_TILING_DATA_WITH_STRUCT") != 2:
        raise ValueError("Expected two GET_TILING_DATA_WITH_STRUCT calls in MegaMoE Init")
    arch = (
        arch[:begin]
        + """
    const auto control = reinterpret_cast<__gm__ uint32_t*>(tilingGM);
    m31Chunk_ = control[0];
    m31Group_ = control[1];
    MegaMoeA2A3TilingData cfg{};
    cfg.M=4096; cfg.K=6144; cfg.N=6144; cfg.sharedN=6144;
    cfg.expertPerRank=33; cfg.listLen=33; cfg.topK=4; cfg.aivNum=40;
    cfg.worldSize=4; cfg.epWorldSize=4; cfg.moeExpertNum=132;
    cfg.sharedExpertNum=1; cfg.sharedWorkspaceOffset=(2000UL<<20);
    cfg.activationCode=4; cfg.activationClamp=7.0f;
    cfg.activationParams1=1.702f; cfg.activationParams2=1.0f;
    cfg.recvRoundBudget=16UL*m31Chunk_; cfg.recvRoundsMax=1;
    LoadCommonTiling(cfg);
"""
        + arch[end:]
    )
    arch = change(
        arch,
        "GM_ADDR tilingGM_;",
        "GM_ADDR tilingGM_;\n    uint32_t m31Chunk_, m31Group_;",
    )
    arch = change(
        arch,
        "params.recvRoundsMax = recvRoundsMax_;",
        """params.recvRoundsMax = recvRoundsMax_;
        params.m31Chunk = m31Chunk_;
        params.dispatchExpertBatch = m31Group_;""",
    )
    # Only instantiate the original non-batched policy in the standalone wrapper.
    start = locate(arch, "    if constexpr (!DedupOn_ && !MASK_ROUTING_)")
    stop = locate(arch, "    ProcessDispatch<false>();", start, locate(arch, "\n}", start))
    arch = arch[:start] + arch[stop:]
    kernel = change(
        kernel,
        "uint32_t dispatchExpertBatch{1};",
        "uint32_t dispatchExpertBatch{1};\n        uint32_t m31Chunk{1024};",
    )
    kernel = change(
        kernel,
        "return MegaMoeConfig::GetPermuteChunk(BatchedDispatch);",
        "return params.m31Chunk;",
    )
    kernel = change(
        kernel,
        "RunChunkPrologueCapacity<MegaMoeConfig::DEFAULT_PERMUTE_CHUNK_TOKENS, InputPadding>",
        "RunChunkPrologueCapacity<4096, InputPadding>",
    )
    # Use the SDK's own per-row partition and scatter offsets. Give a single
    # expert up to ten workers per peer in EP4. The readiness flag counts and
    # dequantization boundaries for all 33 experts remain unchanged.
    kernel = change(
        kernel,
        "Detail::DispatchWorkerCount(params.decodeFastPath, coreNum, tasks, 4U)",
        "Detail::DispatchWorkerCount(params.decodeFastPath, coreNum, tasks, 10U)",
    )
    p = locate(kernel, "    void DispatchRecvRoundExperts(")
    at = locate(kernel, "        if constexpr (DedupOn_)", p, locate(kernel, "\n    }", p))
    kernel = (
        kernel[:at]
        + """        if (params.dispatchExpertBatch != 0U) {
            DispatchBatchedRecvExperts(params, syncgmm1Idx, dequantSum1, dequantSum2,
                                       prevGroupSum1, dequantSumTemp, pingpongIdx);
            return;
        }
"""
        + kernel[at:]
    )
    if w8:
        arch = change(arch, "bool enableUnitFlag = false;", "bool enableUnitFlag = true;")
        arch = change(
            arch,
            "params.dispatchExpertBatch = m31Group_;",
            """params.dispatchExpertBatch = m31Group_;
        params.epilogueGranularity = reinterpret_cast<__gm__ uint32_t*>(tilingGM_)[2];""",
        )
        kernel = change(kernel, "isCombineV1 = true;", "isCombineV1 = false;")
    else:
        arch, kernel = w4_nz(arch, kernel)
    return arch, kernel


def w4_nz(arch, kernel):
    arch = change(arch, "cfg.M=4096;", "cfg.M=control[2];")
    pos = locate(arch, "Gemm::MmadDispatchPolicyFor_t<BElement, IS_A2_,")
    stop = locate(arch, ">;", pos)
    arch = arch[:pos] + "Gemm::MmadDispatchPolicyFor_t<BElement, IS_A2_, 1, 2, 2, 2, 1, true, true" + arch[stop:]
    pos = locate(arch, "using SharedW8Dispatch =")
    stop = locate(arch, ">;", pos)
    arch = arch[:pos] + change(arch[pos:stop], "enableUnitFlag", "true") + arch[stop:]
    arch = change(
        arch,
        "typename std::conditional<Nz_, layout::zN,",
        "typename std::conditional<Nz_, layout::nZ,",
    )
    anchor = '#include "utils/select_helper.hpp"'
    arch = change(
        arch,
        anchor,
        anchor
        + """
template<class E>
struct LayoutBInitializer<Catlass::layout::nZ, E, void> {
    CATLASS_DEVICE static Catlass::layout::nZ create(uint32_t k, uint32_t n)
    {
        return Catlass::layout::nZ::MakeLayout<E>(k,n);
    }
};
""",
    )
    anchor = "    CATLASS_DEVICE bool SharedGmm2Chunked("
    kernel = change(
        kernel,
        anchor,
        """    CATLASS_DEVICE bool M31Boundary(Params const& p, uint32_t i) const
    {
        return i + 1U == p.expertPerRank || (i + 1U) % 4U == 0;
    }
"""
        + anchor,
    )
    kernel = change(kernel, "IsActivationBoundary<BatchedDispatch>(params,", "M31Boundary(params,", count=3)
    anchor = "                    UnpermuteDedupChunk(params, chunkTokens, n2, topK, tokenBase, hidden);"
    routed = "                    UnpermuteRoutedChunk(params, chunkTokens, n2, topK, tokenBase, hidden, bs, "
    both = routed + "coreNum, true);"
    start = locate(kernel, "    void FinishChunkUnpermute(")
    split = locate(kernel, "WaitRoutedChunkOutput(params);", start)
    first = change(kernel[start:split], anchor, anchor + "\n                } else {\n" + both)
    pos = locate(kernel, routed + "coreNum / AIV_PER_AIC,", split)
    stop = locate(kernel, ";", pos) + 1
    return arch, kernel[:start] + first + kernel[split:pos] + both + kernel[stop:]


def wrapper(w8):
    code = Path(__file__).with_name("fc3.asc").read_text()
    if w8:
        code = change(code, "AscendC::int4b_t", "int8_t")
        code = change(code, "fc3_probe", "fc8_probe", count=2)
        code = change(code, "fc3_context", "fc8_context", count=2)
    return code


def specialize(src, output):
    for name, w8 in (("fc3", False), ("fc8", True)):
        contents = (*generate(src, w8), wrapper(w8))
        directory = output / name
        directory.mkdir(parents=True, exist_ok=True)
        for file, value in zip((*FILES, "fc3.asc"), contents):
            (directory / file).write_text(value)
