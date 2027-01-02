# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend pipeline-parallel communication backend."""

from vllm.distributed.pp_transport import create_pp_transport

__all__ = ["create_pp_transport"]
