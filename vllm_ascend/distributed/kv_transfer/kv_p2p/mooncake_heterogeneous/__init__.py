# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Heterogeneous PD connector body: Ascend NPU Prefill -> upstream-vLLM GPU Decode.

The connector class itself lives in ``mooncake/connector.py`` beside the pull and
push facades; this package holds the specialization that speaks upstream vLLM's
wire protocol, mirroring how ``mooncake_sfa`` keeps its body out of the core package.
"""
