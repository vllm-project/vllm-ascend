# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from vllm.config import ParallelConfig
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.xpress.config import XPressSpeculatorConfig


class AscendXPressSpeculatorConfig(XPressSpeculatorConfig):
    supports_pcp = True

    def pcp_unsupported_reason(self, parallel_config: ParallelConfig) -> str | None:
        # Ascend replicates the XPress draft under the same restrictions as DFlash.
        return DFlashSpeculatorConfig(self.spec_config).pcp_unsupported_reason(parallel_config)
