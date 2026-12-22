# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Ascend registration and INT8 C8 validation for the shared DSpine2 speculator."""

from __future__ import annotations

import torch
from torch import nn
from vllm.v1.worker.gpu.spec_decode.dspine2.speculator import DSpine2Speculator

from .cache import read_qsa_rows


class AscendDSpine2Speculator(DSpine2Speculator):
    def _read_qsa_rows(
        self, attn: nn.Module, physical: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return read_qsa_rows(attn, physical, valid)
