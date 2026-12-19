# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager
from contextvars import ContextVar

cache_only = ContextVar("qwen4_mtp_cache_only", default=False)


def _is_intermediate(batch) -> bool:
    n = batch.num_reqs
    if n <= 0 or batch.num_draft_tokens or not batch.has_prefill:
        return False
    end = batch.seq_lens_cpu_upper_bound[:n]
    prompt = batch.prefill_len_np[:n]
    return len(end) == len(prompt) == len(batch.is_prefilling_np[:n]) == n and all(
        bool(prefill) and 0 < int(e) < int(total)
        for prefill, e, total in zip(batch.is_prefilling_np[:n], end, prompt, strict=True)
    )


@contextmanager
def prefill_scope(runner, eager: bool, skip_sample: bool):
    """Only a pure producer can discard unsampled draft outputs between chunks."""
    config = runner.vllm_config
    transfer = config.kv_transfer_config
    enabled = (
        eager
        and skip_sample
        and not runner._eplb_dummy_run
        and transfer is not None
        and transfer.kv_role == "kv_producer"
        and config.parallel_config.tensor_parallel_size == 1
        and runner.dp_size == 1
        and runner.pcp_manager is None
        and not runner.use_dcp
        and runner.input_batch is not None
        and _is_intermediate(runner.input_batch)
    )
    token = cache_only.set(enabled)
    try:
        yield
    finally:
        cache_only.reset(token)
