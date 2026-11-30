#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the generated ACLNN C ABI before using the dlsym-based Torch adapter."""

import re
import sys
from pathlib import Path

TENSOR = "aclTensor*"
INPUTS = [
    "query",
    "key",
    "value",
    "sparse_indices",
    "key_dequant_scale",
    "value_dequant_scale",
    "block_table",
    "actual_seq_lengths_query",
    "actual_seq_lengths_kv",
    "prefetch_hot",
    "prefetch_source",
    "prefetch_destination",
    "prefetch_counts",
]
ATTRS = [
    "scale_value",
    "key_quant_mode",
    "value_quant_mode",
    "sparse_block_size",
    "layout_query",
    "layout_kv",
    "sparse_mode",
    "pre_tokens",
    "next_tokens",
    "attention_mode",
    "quant_scale_repo_mode",
    "tile_size",
    "rope_head_dim",
    "return_softmax_lse",
    "host_address",
    "host_rows",
    "hot_rows",
    "hot_block",
    "hot_stride_bytes",
    "prefetch_cube_groups",
]
OUTPUTS = ["attention_out", "softmax_max", "softmax_sum"]
SYMBOL = r"aclnn(?:Inplace)?FusedPrefetchSFA"
PROTO = re.compile(
    r"\baclnnStatus\s+(?:ACLNN_API\s+)?(" + SYMBOL + r"(?:GetWorkspaceSize)?)\s*\(([^();{}]*)\)\s*[;{]", re.IGNORECASE
)


def norm(name):
    return name.lower().replace("_", "")


def parameter(decl):
    m = re.fullmatch(r"(.+?)([a-zA-Z_]\w*)", decl.strip(), re.DOTALL)
    if not m:
        raise ValueError(f"cannot parse C parameter {decl!r}")
    typ = re.sub(r"\bconst\b", "", m[1])
    return re.sub(r"\s", "", typ), norm(m[2])


def check_params(actual, expected):
    if len(actual) != len(expected):
        raise ValueError(f"expected {len(expected)} arguments, generated {len(actual)}")
    for i, ((typ, name), (valid_type, names)) in enumerate(zip(actual, expected), 1):
        if typ != valid_type or name not in names:
            raise ValueError(f"argument {i} is {typ} {name}; expected {valid_type} {'/'.join(names)}")


def workspace_signature(decls):
    actual = [parameter(s) for s in decls.split(",")]
    explicit = len(actual) == len(INPUTS) + len(ATTRS) + len(OUTPUTS) + 3
    expected = []
    for name in INPUTS:
        n = norm(name)
        variants = [n, n + "optional"]
        if name == "prefetch_hot":
            variants = [n, n + ("in" if explicit else "ref")]
            if not explicit and re.search(r"\bconst\b", decls.split(",")[len(expected)]):
                raise ValueError("prefetch_hot is read-only and no writable output was generated")
        expected.append((TENSOR, variants))
    for name in ATTRS:
        typ = {
            "scale_value": "double",
            "layout_query": "char*",
            "layout_kv": "char*",
            "return_softmax_lse": "bool",
        }.get(name, "int64_t")
        n = norm(name)
        expected.append((typ, [n, n + "optional"]))
    for name in [*OUTPUTS, *(["prefetch_hot"] if explicit else [])]:
        n = norm(name)
        expected.append((TENSOR, [n, n + "out"]))
    expected.extend([("uint64_t*", ["workspacesize"]), ("aclOpExecutor**", ["executor"])])
    check_params(actual, expected)
    return explicit


def inspect_headers(headers):
    signatures = set()
    launches = set()
    for path in headers:
        content = path.read_text(encoding="utf-8", errors="replace")
        content = re.sub(r"/\*.*?\*/|//[^\n]*", "", content, flags=re.DOTALL)
        for match in PROTO.finditer(content):
            symbol, params = match.groups()
            try:
                if symbol.endswith("GetWorkspaceSize"):
                    signatures.add((symbol.removesuffix("GetWorkspaceSize"), workspace_signature(params)))
                else:
                    check_params(
                        [parameter(p) for p in params.split(",")],
                        [
                            ("void*", ["workspace"]),
                            ("uint64_t", ["workspacesize"]),
                            ("aclOpExecutor*", ["executor"]),
                            ("aclrtStream", ["stream"]),
                        ],
                    )
                    launches.add(symbol)
            except ValueError as exc:
                raise ValueError(f"{path}: {symbol}: {exc}") from exc
    if len(signatures) != 1:
        raise ValueError(
            f"need exactly one distinct generated workspace ABI; found {sorted(signatures)}. "
            "Use the custom OPP generated for this build."
        )
    symbol, explicit = signatures.pop()
    if launches != {symbol}:
        raise ValueError(f"generated launch symbol {symbol} is missing or conflicting: {sorted(launches)}")
    return symbol, explicit


if __name__ == "__main__":
    try:
        for root in map(Path, sys.argv[1:]):
            headers = sorted(
                p for p in root.rglob("*.h") if norm(p.stem).startswith("aclnn") and "fusedprefetchsfa" in norm(p.stem)
            )
            if headers:
                symbol, explicit = inspect_headers(headers)
                print(
                    "FUSED_PREFETCH_SFA_API_NAME=" + symbol + (";FUSED_PREFETCH_SFA_EXPLICIT_REF" if explicit else "")
                )
                break
        else:
            raise ValueError("Missing generated FusedPrefetchSFA ACLNN header in this A5 build")
    except (OSError, ValueError) as err:
        sys.exit(str(err))
