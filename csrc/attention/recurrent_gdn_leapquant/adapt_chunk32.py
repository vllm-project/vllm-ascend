# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Attach a checkpoint epilogue to the installed A5 chunk32 source at build time.

Only the build directory receives the generated header. The SDK is untouched.
The dependency is pinned because flag IDs and UB lifetimes are private to FLA.
"""

import hashlib
import sys
from pathlib import Path


def adapt(header: Path, target: Path):
    raw = header.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "ad818c2d819d88e53c4251f3b1c0149c3c73f68bdd83bc002cd91127bec4083f":
        raise ValueError("Unsupported FLA chunk32 source. Build without GDN_FLA_CHUNK32_DIR.")
    src = raw.decode()

    def replace(before, after):
        nonlocal src
        if src.count(before) != 1:
            raise ValueError(f"Unexpected FLA source for {before}")
        src = src.replace(before, after)

    # We pass typed arguments directly, without the SDK's host tiling header.
    replace(next(line for line in src.splitlines() if "tiling_data.h" in line), "")
    replace("const ChunkGatedDeltaRuleFwd32TilingData &tilingData", "const GdnReplay::Prefill &tilingData")
    replace("sub_ = GetSubBlockIdx();", "checkpoint_ = tilingData;\n        sub_ = GetSubBlockIdx();")
    replace("    OnChipBuffer buf;", "    GdnReplay::Prefill checkpoint_;\n    OnChipBuffer buf;")
    # Schedule each (sequence, value head) as one independent work item.
    # Keep the SDK's cyclic distribution and next-item prefetch, but run
    # its variable-length inner loop exactly once per item. All chunks of
    # a sequence/head stay on one AIC and its pair of AIVs.
    replace("seqNum_ = tilingData.seqNum & 0x0fffffffu;", "seqNum_ = 1;")
    replace("totalHeads_ = batchSize_ * valueHeadNum_;", "totalHeads_ = tilingData.seqNum * valueHeadNum_;")
    replace(
        "batchIdx_ = valueHeadNum_ == 0 ? 0 : head / valueHeadNum_;",
        "stateSlot_ = head / valueHeadNum_;\n        head %= valueHeadNum_;\n        batchIdx_ = 0;",
    )
    replace("stateSlot_ = seq;", "")
    replace(
        "void BindSequence(uint32_t seq)\n    {",
        "void BindSequence(uint32_t)\n    {\n        const uint32_t seq = stateSlot_;",
    )
    # Only H export uses this prefix sum. Direct inference never exports H.
    start = src.index("        uint32_t packed = 0;", src.index("void BindSequence("))
    end = src.index("        hChunkBase_ = packed;", start) + len("        hChunkBase_ = packed;")
    src = src[:start] + src[end:]
    # Empty padded segments must not issue either a state store (the
    # scratch buffer is only half a head) or a cross-core handshake.
    replace(
        "const int64_t end = cuGm_.GetValue(static_cast<int64_t>(seq) + 1);",
        "const int64_t end = cuGm_.GetValue(static_cast<int64_t>(seq) + 1);\n"
        "        if (begin < 0 || end > seqLen_ || begin >= end) { nChunk_ = 0; return; }",
    )
    start = src.index("                if (nChunk_ == 0U)", src.index("void ProcessAivVarlen()"))
    end = src.index("                const bool loadPrologue", start)
    src = src[:start] + "                if (nChunk_ == 0U) continue;\n" + src[end:]
    # AIV0 owns chunk zero. Let it prefetch and start the next task while
    # AIV1 fits the current checkpoint in its retired input buffers.
    # StoreState uses the element offset saved before PrefetchNext rebinds.
    replace("prefetched = PrefetchNext(head, seq);", "prefetched = sub_ == 0 && PrefetchNext(head, seq);")
    start = src.index("            PanelsFp32ToNd(ubNdF_, ubStateF_);", src.index("void StoreState("))
    end = src.index("        } else {", start)
    src = (
        src[:start]
        + """            PipeBarrier<PIPE_ALL>();
            auto half = sub_ ? ubState_.ReinterpretCast<float>() : ubNdF_;
            PanelsFp32ToNd(sub_ ? half[nElem] : half, ubStateF_);
            GdnReplay::Emit(checkpoint_, half, sub_, elem);
"""
        + src[end:]
    )
    # The last output tile has already been consumed by both vector cores.
    start = src.index("void ProcessAicVarlen()")
    end = src.index("\n            }\n        }\n        WaitFlag", start)
    src = src[:end] + "\n                GdnReplay::Relay();" + src[end:]
    target.write_text(src)


if __name__ == "__main__":
    adapt(Path(sys.argv[1]), Path(sys.argv[2]))
