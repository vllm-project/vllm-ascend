# SPDX-License-Identifier: Apache-2.0
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch_npu
from torch_npu.npu._format import Format

import vllm_ascend
from vllm_ascend.utils import enable_custom_op

parser = argparse.ArgumentParser(description="Replay captured A3 W4A8 grouped matmul inputs")
parser.add_argument("fixture_dir", type=Path)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--repeats", type=int, default=30)
parser.add_argument("--check-capture", action="store_true", help="Require exact agreement with the captured outputs")
args = parser.parse_args()
if args.repeats < 1:
    parser.error("--repeats must be positive")
root = args.fixture_dir
torch.npu.set_device(0)
torch.npu.config.allow_internal_format = True
torch.npu.set_compile_mode(jit_compile=False)
assert enable_custom_op()
torch.serialization.add_safe_globals([Format])


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


saved = read(root / "weight.pt")


def restore(w, info):
    v = w.npu()
    if info["fmt"] != torch_npu.get_npu_format(v):
        v = torch_npu.npu_format_cast(v, info["fmt"])
    v = v.view(torch.int32)
    assert list(v.shape) == info["shape"] and torch_npu.get_npu_format(v) == info["fmt"], (v.shape, info)
    return v


weights = [restore(w, info) for w, info in zip(saved["weights"], saved["info"])]
scale = [t.npu() for t in saved["scale"]]
bias = [t.npu() for t in saved["bias"]]
vendor = (
    Path(vllm_ascend.__file__).resolve().parent
    / "_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/kernel"
    / "ascend910_93/grouped_matmul_swiglu_quant_v2"
)
manifest = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(vendor.glob("*.o"))}
assert len(manifest) == 7, (vendor, manifest)
emit_file = args.output
cases = {}
for p in sorted(root.glob("rows-*.pt"), key=lambda f: int(f.stem[5:])):
    d = read(p)
    n = len(d["x"])
    cases[n] = dict(
        x=d["x"].npu(),
        xs=d["x_scale"].npu(),
        g=d["group_list"].npu(),
        expected=d["expected"],
        group_type=d["group_list_type"],
        limit=d.get("swiglu_limit", 0.0),
        dm=d["dequant_mode"],
    )
if not cases:
    parser.error("fixture directory has no rows-*.pt cases")


def fused(d):
    return torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(
        x=d["x"].clone(),
        weight=weights,
        weight_scale=scale,
        x_scale=d["xs"].clone(),
        group_list=d["g"].clone(),
        weight_assist_matrix=bias,
        dequant_mode=d["dm"],
        group_list_type=d["group_type"],
        swiglu_limit=d["limit"],
    )


def split(d):
    y = torch_npu.npu_grouped_matmul(
        x=[d["x"].clone()],
        weight=weights,
        scale=[t.unsqueeze(-2) for t in scale],
        bias=bias,
        per_token_scale=[d["xs"].clone()],
        split_item=2,
        group_type=0,
        group_list=d["g"].clone(),
        group_list_type=d["group_type"],
        output_dtype=torch.bfloat16,
    )[0]
    if d["limit"] > 0:
        a, b = y.chunk(2, dim=-1)
        a.clamp_(max=d["limit"])
        b.clamp_(min=-d["limit"], max=d["limit"])
    act = torch_npu.npu_swiglu(y)
    ref = torch_npu.npu_dynamic_quant(act, dst_type=torch.int8)
    return list(ref), act


def neq(a, b):
    return [int((u != v).sum().item()) for u, v in zip(a, b)]


def compare(values, golden, act):
    c, s = values
    rc, rs = golden
    x = c.float() * s.float().reshape(-1, 1)
    y = rc.float() * rs.float().reshape(-1, 1)
    a = act.float()

    def error(v, w):
        delta = v - w
        return dict(
            max_abs=float(delta.abs().max()),
            relative_l2=float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(w).clamp_min(1e-12)),
        )

    delta = (c.int() - rc.int()).abs()
    cosine = torch.nn.functional.cosine_similarity(x, y, dim=1)
    valid = (x.norm(dim=1) > 0) & (y.norm(dim=1) > 0)
    min_cos = float(cosine[valid].min()) if valid.any() else None
    return dict(
        finite=bool(torch.isfinite(x).all() and torch.isfinite(y).all() and torch.isfinite(a).all()),
        different_codes=int(delta.count_nonzero()),
        max_code_delta=int(delta.max()),
        codes_over_one=int((delta > 1).sum()),
        different_scales=int((s != rs).sum()),
        scale_max_abs=float((s - rs).abs().max()),
        min_nonzero_row_cosine=min_cos,
        dequant_vs_split=error(x, y),
        fused_vs_activation=error(x, a),
        split_vs_activation=error(y, a),
    )


results = {}
first = {}
for n, d in cases.items():
    ref, activation = split(d)
    ref2, _ = split(d)
    output = fused(d)
    first[n] = [t.clone() for t in output]
    results[n] = dict(
        experts=int((d["g"] > 0).sum()),
        groups=int(d["g"].numel()),
        limit=d["limit"],
        shape=list(output[0].shape),
        split_repeat=neq(ref, ref2),
        capture_diff=neq([t.cpu() for t in output], d["expected"]),
        comparison=compare(output, ref, activation),
        repeat=[],
    )
    print("START_CASE", n, json.dumps(results[n]), flush=True)
# Interleave actual dispatch shapes and reverse order every other repetition.
for rep in range(args.repeats):
    for n in sorted(cases) if rep % 2 == 0 else sorted(cases, reverse=True):
        output = fused(cases[n])
        results[n]["repeat"].append(neq(first[n], output))
    torch.npu.synchronize()
    print("REPEAT", rep + 1, flush=True)
# Change each expert's row layout while keeping the exact same operands.
layouts = {}
for n, d in cases.items():
    assert d["group_type"] == 1
    counts = d["g"].cpu().tolist()
    variants = []
    for multiplicity in (1, 2, 3):
        order = []
        start = 0
        for count in counts:
            order.extend(list(reversed(range(start, start + count))) * multiplicity)
            start += count
        index = torch.tensor(order, device="npu", dtype=torch.int64)
        moved = dict(d, x=d["x"].index_select(0, index), xs=d["xs"].index_select(0, index), g=d["g"] * multiplicity)
        actual = fused(moved)
        expected = [t.index_select(0, index) for t in first[n]]
        variants.append(dict(multiplicity=multiplicity, differences=neq(actual, expected)))
    layouts[n] = variants
emit_file.write_text(
    json.dumps(
        dict(
            source=str(vllm_ascend.__file__),
            vendor=str(vendor.resolve()),
            kernel_sha256=manifest,
            weight=saved["info"],
            cases=results,
            expert_layouts=layouts,
        ),
        indent=2,
    ),
    encoding="utf-8",
)
failed = any(
    not case["comparison"]["finite"]
    or any(any(delta) for delta in case["repeat"])
    or any(any(layout["differences"]) for layout in layouts[n])
    or (args.check_capture and any(case["capture_diff"]))
    for n, case in results.items()
)
raise SystemExit(int(failed))
