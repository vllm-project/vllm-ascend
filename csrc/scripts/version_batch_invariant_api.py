# SPDX-License-Identifier: Apache-2.0
"""Keep the original ACLNN ABI when adding the batch_invariant attribute."""

import re
import sys
from pathlib import Path


def version_api(directory: Path, name: str, op: str) -> None:
    header = directory / f"aclnn_{name}.h"
    if not header.exists():  # A build can select a subset of operators.
        return
    source = header.with_suffix(".cpp")
    api = f"aclnn{op}"
    new_api = api + "WithBatchInvariant"
    declarations = header.read_text()
    if new_api in declarations:
        return

    # opbuild emits C prototypes with named parameters. Derive the compatibility
    # wrappers from them so changes in unrelated argument types are preserved.
    prototypes = []
    wrappers = []
    for suffix in ("GetWorkspaceSize", ""):
        symbol = api + suffix
        match = re.search(rf"aclnnStatus\s+{symbol}\s*\(([^()]*)\);", declarations)
        if not match:
            raise ValueError(f"Unexpected opbuild declaration for {symbol}")
        params = [p.strip() for p in match[1].split(",")]
        names = [p.split()[-1].lstrip("*") for p in params]
        if suffix:
            index = names.index("batchInvariant")
            params.pop(index)
            names[index] = "false"
        prototype = f'__attribute__((visibility("default"))) aclnnStatus {symbol}({", ".join(params)})'
        prototypes.append(prototype + ";")
        arguments = ", ".join(names)
        wrappers.append(f"{prototype} {{ return {new_api}{suffix}({arguments}); }}")

    for path, extra in ((source, wrappers), (header, prototypes)):
        text = re.sub(rf"\b{api}(?=GetWorkspaceSize\b|\b)", new_api, path.read_text())
        # Keep both declarations inside the generated extern "C" block and include guard.
        end = text.rindex("#ifdef __cplusplus\n}")
        path.write_text(text[:end] + "\n".join(extra) + "\n\n" + text[end:])


if __name__ == "__main__":
    for name, op in (("hc_pre", "HcPre"), ("compressor", "Compressor"), ("sparse_attn_sharedkv", "SparseAttnSharedkv")):
        version_api(Path(sys.argv[1]), name, op)
