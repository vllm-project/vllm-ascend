# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from functools import cache
from importlib import import_module

import torch

from vllm_ascend.device.device_op import BaseDeviceAdaptor


def load_quant_lightning_indexer():
    return BaseDeviceAdaptor._get_dsa_cann_qli_ops()


@cache
def load_quant_sparse_lightning_indexer():
    BaseDeviceAdaptor._get_dsa_cann_qli_ops()
    ops = import_module("cann_ops_transformer.ops.attention.quant_sparse_lightning_indexer")
    return ops.quant_sparse_lightning_indexer_metadata, ops.quant_sparse_lightning_indexer


def pad_cann_qsli_candidates(indices: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Fill unused A2/A3 QSLI candidate slots with the CANN sentinel."""
    columns = torch.arange(indices.shape[-1], dtype=lengths.dtype, device=indices.device)
    return indices.masked_fill_(columns >= lengths.unsqueeze(-1), -1)
