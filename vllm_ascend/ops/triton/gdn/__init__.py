# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared GDN parameters. Importing them must not load either Verify implementation."""

RECOVERSSM_HEAD_DIM = 128
RECOVERSSM_VALUE_TILE = 64
RECOVERSSM_SOFTPLUS_THRESHOLD = 20.0
RECOVERSSM_QK_NORM_EPS = 1e-6
