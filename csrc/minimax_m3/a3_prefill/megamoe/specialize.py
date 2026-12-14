# SPDX-License-Identifier: Apache-2.0
"""Generate the two A3 MegaMoE include overlays. The installed headers stay read-only."""

import argparse
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path


def change(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"Unexpected P253 layout at {old!r}")
    return s.replace(old, new)


def generate(src, w8):
    arch = (src / "mega_moe_arch22.h").read_text()
    kernel = (src / "mega_moe_kernel_a3.hpp").read_text()
    # Keep A3 non-batched epilogues and regular rank sync. Do not select the
    # unrelated short-hidden-size folded activation and BF16 data-copy kernels.
    begin = arch.index("    if constexpr (kRoutingIsQuant)", arch.index("::Init("))
    end = arch.index("\n}", begin)
    assert arch[begin:end].count("GET_TILING_DATA_WITH_STRUCT") == 2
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
    start = arch.index("    if constexpr (!DedupOn_ && !MASK_ROUTING_)")
    stop = arch.index("    ProcessDispatch<false>();", start)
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
    p = kernel.index("    void DispatchRecvRoundExperts(")
    at = kernel.index("        if constexpr (DedupOn_)", p)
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
    pos = arch.index("Gemm::MmadDispatchPolicyFor_t<BElement, IS_A2_,")
    stop = arch.index(">;", pos)
    arch = arch[:pos] + "Gemm::MmadDispatchPolicyFor_t<BElement, IS_A2_, 1, 2, 2, 2, 1, true, true" + arch[stop:]
    pos = arch.index("using SharedW8Dispatch =")
    stop = arch.index(">;", pos)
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
    kernel = kernel.replace("IsActivationBoundary<BatchedDispatch>(params,", "M31Boundary(params,")
    anchor = "                    UnpermuteDedupChunk(params, chunkTokens, n2, topK, tokenBase, hidden);"
    routed = "                    UnpermuteRoutedChunk(params, chunkTokens, n2, topK, tokenBase, hidden, bs, "
    both = routed + "coreNum, true);"
    kernel = kernel.replace(anchor, anchor + "\n                } else {\n" + both, 1)
    pos = kernel.index(routed + "coreNum / AIV_PER_AIC,")
    stop = kernel.index(";", pos) + 1
    return arch, kernel[:pos] + both + kernel[stop:]


def wrapper(w8):
    code = Path(__file__).with_name("fc3.asc").read_text()
    if w8:
        code = change(code, "AscendC::int4b_t", "int8_t")
        code = code.replace("fc3_probe", "fc8_probe").replace("fc3_context", "fc8_context")
    return code


# Digests for the two validated source sets.
FILES = ("mega_moe_arch22.h", "mega_moe_kernel_a3.hpp")
P253 = (
    "482920c646e0a9e756c1a2bbd44f6af830f071f42bda99c2fbeeca9cc75a2c4a",
    "e1471deeb1f77e8ef4601066ae759dc1595ab1027a7d2c18b2ed53bdc725274a",
)
REFERENCE = {
    "fc3": (
        "60a1c0f06f203484bda995ca00ef141c2b6c63384769aa4be31ac750cf59124c",
        "59be545985b50e81d976adb3b8242db52f80e2073271ae38bc173619c5e3d393",
        "df70a8f1c871ad6a09aa71a38a894127d62ef660d30f8460147da83e05e91730",
    ),
    "fc8": (
        "02ac63f3041c25d098f53c40fa257097502c6d6a09379baa2e98379047f906a0",
        "f8c4eeba36b7826494df71427ddcd1e8ed0ce5e97c3ac89b0ae3e5dc34121c39",
        "94fced983c72450d617ede25e1fa31c7c2a4b497faf59be7ef8320b4149287f1",
    ),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--compiler", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if bool(a.compiler) != bool(a.output):
        p.error("provide both --output and --compiler to build")
    if tuple(sha256((a.src / f).read_bytes()).hexdigest() for f in FILES) != P253:
        p.error("The two SDK headers differ from the tested P253 pair")
    for name, digests in REFERENCE.items():
        w8 = name == "fc8"
        contents = (*generate(a.src, w8), wrapper(w8))
        if tuple(sha256(v.encode()).hexdigest() for v in contents) != digests:
            raise ValueError(f"{name} differs from the tested headers or wrapper")
        print(name, "generated source digests match", flush=True)
        if not a.output:
            continue
        a.output.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=a.output) as tmp:
            d = Path(tmp).resolve()
            entry = "fc3.asc"
            for file, v in zip((*FILES, entry), contents):
                (d / file).write_text(v)
            compiler, *args = a.compiler
            link = next(i for i, flag in enumerate(args) if flag.startswith("-L"))
            subprocess.run(
                [
                    compiler,
                    "-I" + str(d),
                    *args[:link],
                    entry,
                    *args[link:],
                    "-o",
                    name + ".so",
                ],
                cwd=d,
                check=True,
            )
            (d / (name + ".so")).replace(a.output / (name + ".so"))


if __name__ == "__main__":
    main()
