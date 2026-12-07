# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Embed build-time CANN binaries in the existing Torch extension."""

import sys
from pathlib import Path


def embed(output: Path, binaries: list[Path]) -> None:
    lines = [
        "// Generated at build time; do not edit.",
        "#pragma once",
        "#include <cstddef>",
        "namespace vllm_ascend::kda_verify {",
        "struct EmbeddedBinary { const void* data; size_t size; };",
    ]
    for index, path in enumerate(binaries):
        data = path.read_bytes()
        lines.append(f"alignas(64) static const unsigned char binary_{index}[] = {{")
        lines.extend(
            ",".join(f"0x{byte:02x}" for byte in data[start : start + 32]) + "," for start in range(0, len(data), 32)
        )
        lines.append("};")
    lines.append("static const EmbeddedBinary BINARIES[] = {")
    lines.extend(f"{{binary_{index}, sizeof(binary_{index})}}," for index in range(len(binaries)))
    lines.extend(["};", "}  // namespace vllm_ascend::kda_verify"])
    output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    embed(Path(sys.argv[1]), [Path(path) for path in sys.argv[2:]])
