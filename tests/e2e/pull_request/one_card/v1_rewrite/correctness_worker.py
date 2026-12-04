# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch


def prompt_key(tokens: list[int]) -> str:
    return sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest()


class CorrectnessWorker:
    model_runner: Any

    def start_kv_trace(self, directory: str, output_tokens: str) -> dict:
        runner = self.model_runner
        root = Path(directory)
        root.mkdir()
        execute = runner.execute_model
        self._original_execute = execute
        states: dict[str, tuple[str, int, list[int], dict]] = {}

        def observe(schedule, *args, **kwargs):
            counts = schedule.num_scheduled_tokens
            for req in schedule.scheduled_new_reqs:
                (blocks,) = req.block_ids
                states[req.req_id] = (prompt_key(req.prompt_token_ids), len(req.prompt_token_ids), list(blocks), {})
            computed = {req.req_id: req.num_computed_tokens for req in schedule.scheduled_new_reqs}
            cached = schedule.scheduled_cached_reqs
            for rid, additions, before in zip(
                cached.req_ids, cached.new_block_ids, cached.num_computed_tokens, strict=True
            ):
                computed[rid] = before
                if additions:
                    states[rid][2].extend(additions[0])

            result = execute(schedule, *args, **kwargs)
            shape = [(states[rid][0][:12], n) for rid, n in counts.items() if n]
            for rid, n in counts.items():
                if not n:
                    continue
                key, prompt_len, blocks, steps = states[rid]
                end = computed[rid] + n
                if end >= prompt_len:
                    steps[end - prompt_len] = shape
                if end == prompt_len + int(output_tokens) - 1:
                    # These pages still belong to this request, before the Scheduler can release or recycle them.
                    target = root / key
                    target.mkdir()
                    snapshot(
                        runner.kv_caches_by_layer,
                        blocks,
                        end,
                        target,
                        prompt_len - 1,
                        runner.kv_cache_config.kv_cache_groups[0].block_size,
                    )
                    (target / "steps.json").write_text(json.dumps(steps))
            return result

        runner.execute_model = observe
        return {}

    def stop_kv_trace(self) -> dict:
        self.model_runner.execute_model = self._original_execute
        del self._original_execute
        return {}

    def clear_local_kv_data(self) -> dict:
        # Called only after reset_prefix_cache has confirmed there are no active requests or retained Stores.
        for cache in self.model_runner.kv_caches:
            cache.zero_()
        torch.npu.synchronize()
        return {}


def snapshot(caches: dict, blocks: list[int], tokens: int, target: Path, prefix: int, block_size: int) -> None:
    for layer, (keys, values) in caches.items():
        for name, cache in (("k", keys), ("v", values)):
            # NHD, one Full Attention group. A scheduler block can contain multiple kernel pages.
            page_size = cache.shape[1]
            ratio, remainder = divmod(block_size, page_size)
            assert cache.ndim == 4 and ratio and not remainder, (layer, cache.shape)
            ids = [block * ratio + page for block in blocks for page in range(ratio)]
            assert len(ids) * page_size >= tokens
            index = torch.tensor(ids, device=cache.device)
            rows = cache.index_select(0, index).flatten(0, 1)[:tokens].contiguous()
            raw = rows.view(torch.uint8).reshape(tokens, -1).cpu().numpy()
            for part, data in (("prefix", raw[:prefix]), ("suffix", raw[prefix:])):
                path = target / f"{layer}.{name}.{part}.npy"
                reference = target.parents[1] / "production-cold" / target.name / path.name
                if reference.is_file() and np.array_equal(np.load(reference, mmap_mode="r"), data):
                    path.hardlink_to(reference)
                else:
                    assert data.any(), f"Empty KV contents: {path.name}"
                    np.save(path, data, allow_pickle=False)
