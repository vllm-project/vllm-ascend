"""Cross-rank gather of ``logits_finite`` results under batch-sharded sampling."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from vllm.distributed.communication_op import tensor_model_parallel_all_gather

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_guard.detector.logits_finite import ROW_FINITE, classify_logits_rows

logger = init_logger_ascend(__name__)

# ``GPUModelRunner.sample`` resolves the exchange through its module globals.
_SAMPLE_MODULE = "vllm.v1.worker.gpu.model_runner"
_EXCHANGE_FN = "all_to_all_vocab_shards"
_ROW_SCAN_FAILED = -1


def _pack_local_status(logits: torch.Tensor, vocab_size: int, block_rows: int, device: Any) -> torch.Tensor:
    """This rank's row status, padded to the block size every rank agreed on."""
    block = torch.full((block_rows,), ROW_FINITE, dtype=torch.int64, device=device)
    num_rows = logits.shape[0]
    if num_rows == 0:
        return block
    try:
        # Columns past vocab_size are padding that upstream trims next.
        block[:num_rows] = classify_logits_rows(logits[:, :vocab_size])
    except Exception as exc:
        # Still join the collective; the leader drops this step.
        logger.warning("[runtime_guard: logits_finite] sharded scan failed: %s", exc)
        block.fill_(_ROW_SCAN_FAILED)
    return block


def _restore_batch_order(gathered: torch.Tensor, rows_per_rank: list[int], sorted_indices: torch.Tensor):
    block_rows = max(rows_per_rank)
    owner_ordered = torch.cat(
        [gathered[rank * block_rows : rank * block_rows + rows] for rank, rows in enumerate(rows_per_rank) if rows]
    )
    # ``sorted_indices`` holds the token position of each owner-ordered row.
    # Positions ascend with batch order, so sorting them restores that order.
    row_status = owner_ordered[torch.argsort(sorted_indices)]
    # Drop the whole step on device if any rank failed; the failing rank logged it.
    failed = (row_status == _ROW_SCAN_FAILED).any()
    return torch.where(failed, ROW_FINITE, row_status)


@contextmanager
def gather_sharded_row_status(
    runner: Any,
    on_sharded: Callable[[], None],
    on_gathered: Callable[[torch.Tensor, Any], None] | None,
) -> Iterator[None]:
    """Classify each rank's logits before masking and all-gather the result.

    Must be entered by every TP rank in the same step. ``on_gathered`` runs on
    the leader only, with row status in the order of the unsharded batch.
    """
    sample_globals = vars(importlib.import_module(_SAMPLE_MODULE))
    exchange = sample_globals.get(_EXCHANGE_FN)
    if exchange is None:
        logger.warning_once(
            "[runtime_guard: logits_finite] %s.%s not found; batch-sharded logits are not checked",
            _SAMPLE_MODULE,
            _EXCHANGE_FN,
        )
        on_sharded()
        yield
        return

    sharder = runner.batch_sharder
    shard_inputs = sharder.shard_sampler_inputs
    had_override = "shard_sampler_inputs" in vars(sharder)
    plan: list[Any] = []

    def wrapped_shard_inputs(input_batch, grammar_output):
        result = shard_inputs(input_batch, grammar_output)
        on_sharded()
        plan[:] = [input_batch, result[1], list(result[3].num_logits_per_rank)]
        return result

    def wrapped_exchange(*args, **kwargs):
        logits = exchange(*args, **kwargs)
        if not plan:
            return logits
        batch, sorted_indices, rows_per_rank = plan
        plan.clear()
        block_rows = max(rows_per_rank)
        if block_rows == 0:
            return logits
        block = _pack_local_status(logits, runner.vocab_size, block_rows, runner.device)
        # Collective errors propagate: swallowing them on one rank desyncs the group.
        gathered = tensor_model_parallel_all_gather(block, dim=0)
        if on_gathered is not None:
            try:
                on_gathered(_restore_batch_order(gathered, rows_per_rank, sorted_indices), batch)
            except Exception:
                logger.exception("[runtime_guard soft-fail] hook=batch_sharded_pre_sample raised; skipped this step")
        return logits

    sharder.shard_sampler_inputs = wrapped_shard_inputs
    sample_globals[_EXCHANGE_FN] = wrapped_exchange
    try:
        yield
    finally:
        sample_globals[_EXCHANGE_FN] = exchange
        if had_override:
            sharder.shard_sampler_inputs = shard_inputs
        else:
            del sharder.shard_sampler_inputs
