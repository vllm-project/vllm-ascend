# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache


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
