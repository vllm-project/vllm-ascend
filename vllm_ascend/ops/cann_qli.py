# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache


def needs_plain_qli_compat(num_heads_q: int, compress_ratio: int) -> bool:
    # CANN P253 rejects this ordinary INT8 TND/PA_BBND tiling on A3.
    return num_heads_q == 32 and compress_ratio == 2


@cache
def get_cann_qli_ops():
    from cann_ops_transformer.ops import (
        quant_lightning_indexer,
        quant_lightning_indexer_metadata,
    )

    return quant_lightning_indexer, quant_lightning_indexer_metadata


@cache
def get_cann_qsli_ops():
    from cann_ops_transformer.ops import (
        quant_sparse_lightning_indexer,
        quant_sparse_lightning_indexer_metadata,
    )

    return quant_sparse_lightning_indexer, quant_sparse_lightning_indexer_metadata
