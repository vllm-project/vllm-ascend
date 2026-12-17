# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports for the former Prefill weight layout."""

from vllm_ascend.distributed.expert_transfer.weight_layout import bytes_per_expert, supported_quant_type

__all__ = ["bytes_per_expert", "supported_quant_type"]
