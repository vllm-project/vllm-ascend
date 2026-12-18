# SPDX-License-Identifier: Apache-2.0
"""Test-only worker extension for the isolated TP4/DP service."""

import hashlib
import json
import os
from pathlib import Path

import torch
from acl.rt import memcpy


class Verify:
    @torch.inference_mode()
    def reload_checkpoint_weights(self):
        from reload_w4a8 import packed_reload
        from vllm.config import set_current_vllm_config

        if not self._kv_cache_suspended:
            raise RuntimeError("weight reload requires a suspended KV cache")
        with set_current_vllm_config(self.vllm_config), packed_reload():
            self.reload_weights()
        torch.npu.synchronize()
        return self.rank

    @torch.inference_mode()
    def fingerprint_weights(self, action, sequence=None):
        if action not in ("mark", "check", "baseline", "reloaded"):
            raise ValueError(action)
        dp = self.parallel_config.data_parallel_rank
        torch.npu.synchronize()
        params = sorted(self.get_model().named_parameters())
        # Flip the low bit of one live weight on each rank before sleeping.
        # Undo it on the same worker before allowing any test inference.
        name, marker = next(
            (n, t) for n, t in params if t.ndim == 1 and t.is_floating_point() and t.is_contiguous() and t.numel()
        )
        marker_byte = torch.empty(1, device="cpu", dtype=torch.uint8)

        def toggle():
            assert memcpy(marker_byte.data_ptr(), 1, marker.data_ptr(), 1, 2) == 0
            marker_byte.bitwise_xor_(1 << dp)
            assert memcpy(marker.data_ptr(), 1, marker_byte.data_ptr(), 1, 1) == 0

        if action == "mark":
            toggle()
        seen = set()
        h = hashlib.sha256()
        size = 0
        chunk = 64 << 20
        staging = torch.empty(chunk, dtype=torch.uint8, device="cpu")
        for key, tensor in params:
            storage = tensor.untyped_storage()
            src = storage.data_ptr()
            if src in seen or tensor.device.type != "npu":
                continue
            seen.add(src)
            h.update(key.encode())
            for offset in range(0, storage.nbytes(), chunk):
                n = min(chunk, storage.nbytes() - offset)
                assert memcpy(staging.data_ptr(), chunk, src + offset, n, 2) == 0
                h.update(staging[:n].numpy())
                size += n
        if action == "check":
            toggle()
        record = {
            "dp": dp,
            "rank": self.rank,
            "identity": (os.getpid(), Path("/proc/self/stat").read_text().split()[21]),
            "addresses": hashlib.sha256(str(sorted(seen)).encode()).hexdigest(),
            "marker": name,
            "count": len(seen),
            "size": size,
            "sha256": h.hexdigest(),
        }

        # The API may only return the first engine's collective RPC result.
        if sequence is not None:
            path = Path(__file__).resolve().parent / "current" / f"proof-{int(sequence)}-{action}-{dp}-{self.rank}.json"
            with path.open("x") as fp:
                json.dump(record, fp)
        return record
