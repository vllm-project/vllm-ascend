# SPDX-License-Identifier: Apache-2.0
"""Standard CANN operators for 310P Qwen4 QSA."""

from functools import cache

import torch
from vllm.logger import logger


@cache
def transformer_ops() -> bool:
    try:
        import cann_ops_transformer  # noqa: F401 - registers the Torch operators
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning_once("CANN QSA unavailable, using Torch: %s", exc)
        return False

    ops = torch.ops.cann_ops_transformer
    return all(
        hasattr(ops, name)
        for name in (
            "lightning_indexer",
            "lightning_indexer_metadata",
            "generic_block_sparse_attention",
            "generic_block_sparse_attention_metadata",
        )
    )


@cache
def union_op():
    try:
        from cann_ops_nn import union_sparse_gen
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning_once("CANN UnionSparseGen unavailable, using standard GBSA: %s", exc)
        return None
    return union_sparse_gen
