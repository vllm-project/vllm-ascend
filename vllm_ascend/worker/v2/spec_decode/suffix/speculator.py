# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator

from vllm_ascend.ops.triton.spec_decode.suffix_finalize import capture_suffix_match_len


class AscendSuffixSpeculator(SuffixSpeculator):
    def __init__(self, vllm_config, device: torch.device, req_states):
        super().__init__(vllm_config, device, req_states)
        self._upstream_has_match_len = hasattr(self, "match_len")
        if not self._upstream_has_match_len:
            # Compatibility with pre-vllm#76995 builds where SuffixSpeculator
            # does not allocate or pass match_len to _suffix_finalize_kernel.
            self.match_len = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=device)

    @torch.inference_mode()
    def propose(self, *args, **kwargs) -> torch.Tensor:
        if self._upstream_has_match_len:
            return super().propose(*args, **kwargs)
        with capture_suffix_match_len(self.match_len):
            return super().propose(*args, **kwargs)
