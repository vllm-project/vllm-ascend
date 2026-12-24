# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class PreparedLoadStats:
    """Policy-prepared load values and optional leading-axis weights.

    ``values`` is ``[layers, experts]`` or
    ``[samples, layers, experts]``, covering every layer.
    ``sample_counts`` is optional ``[samples]`` shared across ranks.
    """

    values: torch.Tensor
    sample_counts: np.ndarray | None = None


@dataclass(frozen=True)
class PreparedLoadShard:
    """Policy-prepared loads with an explicit mapping to global layers.

    ``values`` is ``[samples, len(layer_indices), experts]``.
    ``layer_indices`` records which global layer each values entry belongs to,
    so a shard cannot be mistaken for a complete load window.
    ``sample_counts`` is optional ``[samples]`` shared across ranks.
    """

    values: torch.Tensor
    layer_indices: np.ndarray
    num_layers: int
    sample_counts: np.ndarray | None = None
    generation: int | None = None
