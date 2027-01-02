# SPDX-License-Identifier: Apache-2.0
from vllm_ascend.worker.v2.spec_decode.tree_utils.verify_state import AscendTreeVerifyMixin

from .mamba_hybrid import AscendMambaHybridModelState


# TODO(vllm-project/vllm#71962): [PATCH] Use TreeVerifyMixin once it supports Qwen GDN verification.
class AscendQwen3_5ModelState(AscendTreeVerifyMixin, AscendMambaHybridModelState):
    """Qwen3.5 hybrid verification shares one tree across attention groups."""
