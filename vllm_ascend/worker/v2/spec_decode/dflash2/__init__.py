# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import (
    AscendDFlash2Speculator,
    AscendDFlash2TreeSpeculator,
)

__all__ = ["AscendDFlash2Speculator", "AscendDFlash2TreeSpeculator"]
