# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Ascend registration and INT8 C8 validation for the shared DSpine2 speculator."""

from __future__ import annotations

from vllm.v1.worker.gpu.spec_decode.dspine.qwen4 import DSpine2Speculator

from .qwen4_cache import read_qsa_rows


class AscendDSpine2Speculator(DSpine2Speculator):
    _read_qsa_rows = staticmethod(read_qsa_rows)
