# SPDX-License-Identifier: Apache-2.0
"""Optional import of a verified MLA basis for one prefill peer."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def checked_basis(directory):
    expected = json.loads((directory / "expected.json").read_text())
    with np.load(directory / "glm53-mla-basis.npz", allow_pickle=False) as z:
        sign = z["sign"]
        if sign.shape != (512, 512) or hashlib.sha256(sign.tobytes()).hexdigest() != expected["sign_sha256"]:
            raise ValueError("Unexpected rotation matrix")
        gamma = {}
        for side in ("p", "d"):
            for name, digest in expected[side].items():
                layer = int(name.split(".layers.")[1].split(".")[0])
                arr = z[side + str(layer)].copy()
                bits = arr.view("<u4")
                if (arr.shape != (512,) or arr.dtype != np.float32 or (bits & 65535).any()
                        or not np.isfinite(arr).all() or (arr == 0).any()
                        or hashlib.sha256((bits >> 16).astype("<u2").tobytes()).hexdigest() != digest):
                    raise ValueError("Unexpected gamma: " + name)
                gamma[side, layer] = arr
    return sign.astype("f4") / np.sqrt(np.float32(512)), gamma


class IncomingMLA:
    def __init__(self, directory, host, backend):
        self.host = host
        self.matrix, self.gamma = checked_basis(Path(directory))
        self.planes = {}
        self.backend = backend
        if self.backend not in ("cpu", "npu"):
            raise ValueError("incoming_mla_backend must be cpu or npu")
        self.device_params = {}

    def register(self, idx, plane, name, tensor):
        import torch
        if tensor.ndim != 4 or tuple(tensor.shape[-2:]) != (1, 512) or tensor.dtype != torch.bfloat16:
            return
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
        if not match or ("p", int(match[1])) not in self.gamma:
            raise ValueError("Unexpected MLA cache: " + name)
        self.planes[idx, plane] = (int(match[1]), tensor)
        if self.backend == "npu" and tensor.device not in self.device_params:
            matrix = torch.from_numpy(self.matrix).to(tensor.device)
            gamma = {k: torch.from_numpy(a).to(tensor.device) for k, a in self.gamma.items()}
            torch.npu.current_stream(tensor.device).synchronize()
            self.device_params[tensor.device] = matrix, gamma

    def plan(self, spans, idx, plane, blocks, pulls, offset, block_bytes, stride):
        key = idx, plane
        entry = self.planes.get(key)
        if entry is None:
            return
        _, t = entry
        first = blocks[0]
        count = len(blocks)
        if (pulls != 1 or offset != 0 or block_bytes != t[0].numel() * 2 or stride != t.stride(0) * 2
                or first < 0 or first + count > len(t) or any(b != first+i for i,b in enumerate(blocks))
                or (count > 1 and stride != block_bytes)):
            raise ValueError("Unsupported incoming MLA span")
        spans.setdefault(key, set()).update(blocks)

    def apply(self, spans):
        import torch
        rows = 0
        with torch.inference_mode():
            for key, blocks in spans.items():
                layer, t = self.planes[key]
                ordered = sorted(blocks)
                # Bound temporary CPU storage, including for long prompts.
                i = 0
                while i < len(ordered):
                    j = i + 1
                    while j < len(ordered) and j-i < 8 and ordered[j] == ordered[j-1]+1:
                        j += 1
                    v = t[ordered[i]:ordered[j-1]+1]
                    if self.backend == "npu":
                        matrix, gamma = self.device_params[v.device]
                        x = v.reshape(-1, 512).float()
                        y = ((x / gamma["p", layer]) @ matrix) * gamma["d", layer]
                        v.copy_(y.reshape(v.shape))
                    else:
                        x = v.detach().cpu().float().numpy().reshape(-1,512)
                        with np.errstate(invalid="ignore", over="ignore"):
                            y = ((x/self.gamma["p",layer]) @ self.matrix) * self.gamma["d",layer]
                        v.copy_(torch.from_numpy(y).reshape(v.shape).to(dtype=v.dtype, device=v.device))
                    rows += len(x)
                    i = j
        if rows:
            torch.npu.current_stream().synchronize()
        return rows
