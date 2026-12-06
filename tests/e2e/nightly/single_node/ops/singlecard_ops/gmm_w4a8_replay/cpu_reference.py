# SPDX-License-Identifier: Apache-2.0
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch_npu.npu._format import Format

torch.serialization.add_safe_globals([Format])
parser = argparse.ArgumentParser(description="Check captured codes against the A3 MSD CPU reference")
parser.add_argument("fixture_dir", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
root = args.fixture_dir
w = torch.load(root / "weight.pt", weights_only=True)
weights = w["weights"][0].numpy().view(np.uint8)
ws = w["scale"][0].numpy().astype(np.uint32).view(np.float32).reshape(weights.shape[0], -1)
# The A3 MSD channel-scale path drops the low 13 mantissa bits.
ws = (ws.view(np.uint32) & np.uint32(0xFFFFE000)).view(np.float32)
bias = w["bias"][0].float().numpy().reshape(ws.shape)


def half_round(a):
    return a.astype(np.float16).astype(np.float32)


def reconstruct(pre, limit):
    gate, up = np.split(pre, 2, axis=-1)
    if limit > 0:
        gate = gate.clip(max=limit)
        up = up.clip(-limit, limit)
    y = gate / (1 + np.exp(-gate.clip(-80, 80))) * up
    s = np.abs(y).max() / np.float32(127.0)
    codes = np.rint(half_round(y * (np.float32(1.0) / s))).clip(-128, 127).astype(np.int8)
    return codes, s


results = {}
for path in sorted(root.glob("rows-*.pt")):
    d = torch.load(path, weights_only=True)
    x = d["x"].numpy()
    sc = d["x_scale"].float().numpy().reshape(-1)
    code, so = d["expected"][0].numpy(), d["expected"][1].float().numpy().reshape(-1)
    ends = np.cumsum(d["group_list"].numpy()) if d["group_list_type"] == 1 else d["group_list"].numpy()
    ids = np.unique(np.linspace(0, len(x) - 1, num=min(len(x), 24), dtype=int))
    remaining = np.setdiff1d(np.arange(len(x)), ids)
    if len(remaining) == 0:
        continue
    ids = np.sort(np.random.default_rng(231203).choice(remaining, size=min(96, len(remaining)), replace=False))
    cases = []
    for idx in ids:
        e = int(np.searchsorted(ends, idx, side="right"))
        raw = weights[e]
        lo = (raw & 15).astype(np.int16)
        hi = (raw >> 4).astype(np.int16)
        W = (
            np.stack([np.where(lo >= 8, lo - 16, lo), np.where(hi >= 8, hi - 16, hi)], axis=-1)
            .reshape(len(raw), -1)
            .astype(np.float32)
        )
        low = ((x[idx].view(np.uint8) & 15).astype(np.int16) - 8).astype(np.float32)
        high = (x[idx] >> 4).astype(np.float32)
        pa = (high @ W) * ws[e]
        pb = (low @ W) * ws[e]
        pre = (half_round(pa) * 16 + half_round(pb) + bias[e]) * sc[idx]
        fp = (pa * 16 + pb + bias[e]) * sc[idx]
        a, asc = reconstruct(pre, d["swiglu_limit"])
        b, bsc = reconstruct(fp, d["swiglu_limit"])
        diff = np.abs(a.astype(np.int16) - code[idx].astype(np.int16))
        cases.append(
            dict(
                row=int(idx),
                expert=e,
                different=int(np.count_nonzero(diff)),
                max_code=int(diff.max()),
                scale_abs=float(abs(asc - so[idx])),
                scale_rel=float(abs(asc - so[idx]) / max(abs(so[idx]), 1e-30)),
                fp_max_code=int(np.abs(b.astype(np.int16) - code[idx].astype(np.int16)).max()),
            )
        )
    results[len(x)] = cases
    print(
        len(x),
        len(cases),
        sum(c["different"] for c in cases),
        max(c["max_code"] for c in cases),
        max(c["scale_rel"] for c in cases),
        max(c["fp_max_code"] for c in cases),
        flush=True,
    )
if not results:
    parser.error("fixture directory has no cases with holdout rows")
args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
raise SystemExit(int(any(row["different"] or row["scale_rel"] > 1e-6 for rows in results.values() for row in rows)))
