# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path

import torch
import torch_npu

from vllm_ascend.worker.worker import NPUWorker

ACL_FORMAT_ND = 2


class CaptureWorker(NPUWorker):
    def load_model(self):
        super().load_model()
        if self.rank != 0:
            return
        d = Path(os.environ["VLLM_ASCEND_GMM_CAPTURE_DIR"])
        d.mkdir(parents=True, exist_ok=True)
        seen = set()
        state = {}
        root = self.model_runner.get_model()
        (back,) = [
            m
            for m in root.modules()
            if hasattr(m, "layers") and isinstance(m.layers, torch.nn.ModuleList) and len(m.layers) > 10
        ]

        def enter(*_):
            state["active"] = (d / "enabled").exists()

        def leave(*_):
            state["active"] = False

        back.layers[0].register_forward_pre_hook(enter)
        back.layers[0].register_forward_hook(leave)
        fn = torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2

        def op(*a, **kw):
            if not state.get("active") or a or kw["x"].shape[0] in seen:
                return fn(*a, **kw)
            n = kw["x"].shape[0]
            seen.add(n)
            if len(seen) > 12:
                return fn(*a, **kw)
            if not (d / "weight.pt").exists():
                weights = []
                info = []
                for w in kw["weight"]:
                    fmt = torch_npu.get_npu_format(w)
                    # The loader converts packed int8 to NZ and then views it as int32.
                    w8 = w.view(torch.int8)
                    logical = torch_npu.npu_format_cast(w8, ACL_FORMAT_ND).cpu().contiguous()
                    weights.append(logical)
                    info.append(
                        dict(
                            fmt=int(fmt),
                            shape=list(w.shape),
                            stride=list(w.stride()),
                            dtype=str(w.dtype),
                            logical=list(logical.shape),
                            storage_offset=w.storage_offset(),
                            allocated=w.untyped_storage().nbytes(),
                        )
                    )
                torch.save(
                    dict(
                        weights=weights,
                        info=info,
                        scale=[t.cpu() for t in kw["weight_scale"]],
                        bias=[t.cpu() for t in kw["weight_assist_matrix"]],
                    ),
                    d / "weight.pt",
                )
                print("GMM_CAPTURE_WEIGHT", json.dumps(info), flush=True)
            data = {k: kw[k].detach().cpu().contiguous().clone() for k in ("x", "x_scale", "group_list")}
            data.update(
                {
                    k: v
                    for k, v in kw.items()
                    if k not in ("x", "x_scale", "group_list", "weight", "weight_scale", "weight_assist_matrix")
                }
            )
            out = fn(*a, **kw)
            data["expected"] = [t.cpu().contiguous().clone() for t in out]
            path = d / ("rows-" + str(n) + ".pt")
            torch.save(data, path)
            print("GMM_CAPTURE_CASE", n, list(data["x"].shape), flush=True)
            return out

        torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2 = op
