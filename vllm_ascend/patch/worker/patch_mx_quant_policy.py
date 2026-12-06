# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind model-owned MX quantization scale policies during model initialization."""

from vllm_ascend.quantization.mx_scale_policy import patch_initialize_model_mx_quant_policy

patch_initialize_model_mx_quant_policy()
