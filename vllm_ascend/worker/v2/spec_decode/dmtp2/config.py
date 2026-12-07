# SPDX-License-Identifier: Apache-2.0
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig


class DMTP2SpeculatorConfig(DFlash2SpeculatorConfig):
    # The native MTP cache at position i depends on the token at i+1.
    draft_kv_depends_on_lookahead = True
    speculator_class = "vllm_ascend.worker.v2.spec_decode.dmtp2.speculator.AscendDMTP2Speculator"
