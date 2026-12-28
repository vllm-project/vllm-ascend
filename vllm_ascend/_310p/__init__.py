# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""310P-only compatibility package and monkeypatches."""

from vllm_ascend._310p.patch_mamba_manager import install_310p_mamba_manager_patch

install_310p_mamba_manager_patch()
