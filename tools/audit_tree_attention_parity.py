# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check packed A5 attention and indexer dispatch before deployment."""

import argparse
import ast
import subprocess
from pathlib import Path

BASE = "32990265abad8ff8369dfdc4b2813da9e36d76a1"
ROOT = Path(__file__).resolve().parents[1]
PROTECTED = (
    "vllm_ascend/models/deepseek_v41/mixed_quant_attention.py",
    "vllm_ascend/ops/packaged_attention.py",
    "vllm_ascend/models/deepseek_v41/input_projections.py",
)
RETIRED = (
    "VLLM_ASCEND_A5_B_LAYOUT",
    "VLLM_ASCEND_A5_C2_OPT",
    "VLLM_ASCEND_A5_DSPARK_OPT",
    "VLLM_ASCEND_A5_FIX_MTP_COPY",
    "VLLM_ASCEND_A5_GATE_OPT",
    "VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE",
    "VLLM_ASCEND_A5_IDLE_DP_ZERO_ATTN",
    "VLLM_ASCEND_A5_MC2_PARTIAL_TARGET",
    "VLLM_ASCEND_A5_MQSMLA_TAIL_ZERO",
    "VLLM_ASCEND_A5_MQSMLA_WRAP",
    "VLLM_ASCEND_A5_OP_RACE",
    "VLLM_ASCEND_A5_TREE_DSA_OVERLAP",
    "VLLM_ASCEND_A5_TREE_LSE_NORM_FUSE",
    "VLLM_ASCEND_A5_TREE_MARKOV_FUSE",
    "VLLM_ASCEND_A5_TREE_POST_REJECT_FUSE",
    "VLLM_ASCEND_A5_TREE_REPLAY_FASTPATH",
    "VLLM_ASCEND_A5_TREE_REUSE_SCRATCH_SLOTS",
    "VLLM_ASCEND_A5_TREE_SKIP_LINEAR_METADATA",
    "VLLM_ASCEND_A5_TREE_VALID_MASK",
    "VLLM_ASCEND_MQSMLA_WRAP_V3",
    "VLLM_ASCEND_TREE_A5_ARCH",
    "VLLM_ASCEND_TREE_A5_OP_A",
    "VLLM_ASCEND_TREE_A5_OP_B",
    "VLLM_ASCEND_TREE_O1_LONG",
    "VLLM_ASCEND_TREE_O1_LONG_64K",
    "VLLM_ASCEND_TREE_O1_PRIVATE",
    "VLLM_ASCEND_TREE_O1_SHORT",
    "VLLM_ASCEND_TREE_O2_SWA",
    "VLLM_ASCEND_TREE_O3_OPT",
    "VLLM_ASCEND_TREE_O4_BARRIER",
    "VLLM_ASCEND_TREE_O6_ASYNC_PREFIX",
    "VLLM_ASCEND_TREE_TELEMETRY",
    "VLLM_ASCEND_TREE_TOPK_LSE_V2",
)
BANNED = (*RETIRED, "mqsmla_wrap", "tree_race", "VLLM_ASCEND_MQSMLA_")
OPERATORS = {
    "mixed_quant_sparse_flash_mla",
    "quant_lightning_indexer",
    "quant_sparse_lightning_indexer_dsl",
    "quant_sparse_lightning_indexer",
}


def literal(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return literal(node.left) + literal(node.right)
    return ""


def violations(source, path):
    for name in BANNED:
        if name in source or name in path:
            yield f"{path}: forbidden {name}"
    if not path.endswith(".py"):
        return
    tree = ast.parse(source, filename=path)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Constant, ast.BinOp)):
            value = literal(node)
            if any(name in value and name not in source for name in BANNED):
                yield f"{path}:{node.lineno}: constructed retired name"
        target = ""
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del)):
            target = ast.unparse(node)
        if isinstance(node, ast.Call):
            func = ast.unparse(node.func).split(".")[-1]
            if func in ("setattr", "delattr", "object", "setitem", "__setattr__", "__setitem__") and len(node.args) > 1:
                target = literal(node.args[1]) or literal(node.args[0])
            if (
                func in ("patch", "define", "impl", "register", "custom_op", "register_fake")
                and node.args
                and path != PROTECTED[1]
            ):
                target = literal(node.args[0])
        if any(op in target for op in OPERATORS):
            yield f"{path}:{node.lineno}: illegal operator mutation {target}"


def audit(root=ROOT, base=BASE):
    for file in (root / "vllm_ascend").rglob("*"):
        if not file.is_file() or "__pycache__" in file.parts:
            continue
        path = file.relative_to(root).as_posix()
        content = file.read_bytes()
        if b"\0" not in content:
            yield from violations(content.decode("utf8", errors="replace"), path)
    for path in PROTECTED:
        result = subprocess.run(["git", "diff", "--exit-code", "--quiet", base, "--", path], cwd=root)
        if result.returncode or not (root / path).is_file():
            yield f"{path}: missing or changed against {base}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    errors = list(audit(base=parser.parse_args().base))
    if errors:
        raise SystemExit("\n".join(errors))
    print("PASS: 3 protected files, 33 retired settings, no attention forks or patches")


if __name__ == "__main__":
    main()
