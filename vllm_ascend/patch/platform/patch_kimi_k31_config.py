# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Register the Kimi K3.1 config with the Ascend capabilities it needs.

DSA validation and the top-level index fields consumed by the shared sparse
path are applied by the model-config hook in ``vllm_ascend/models/config.py``
after configuration initialization.
"""

from typing import ClassVar

from vllm.transformers_utils.config import _CONFIG_REGISTRY
from vllm.transformers_utils.configs.kimi_k3 import KimiK3Config


class KimiK31Config(KimiK3Config):
    model_type = "kimi_k31"
    # Declare draft eligibility before attention backends are initialized.
    supports_dspark_device_length_flash_attn: ClassVar[bool] = True

    @staticmethod
    def get_kv_transfer_kernel_block_size(cache_dtype: str, block_size: int) -> int | None:
        """FP8 attention KV transfers use SFA kernel blocks even when KDA needs larger manager blocks."""
        if cache_dtype != "fp8":
            return None

        from vllm.v1.worker.utils import select_common_block_size

        from vllm_ascend.attention.sfa_v1 import AscendSFABackend

        return select_common_block_size(block_size, [AscendSFABackend])


_CONFIG_REGISTRY["kimi_k31"] = KimiK31Config
