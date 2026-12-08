# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA layout shared by cache planning and Triton kernels."""

# LI-v2 selects complete token groups and stores the incomplete tail separately.
GBSA_COMPRESS_RATIO = 4
GBSA_RESIDUAL_TOKENS = GBSA_COMPRESS_RATIO - 1
GBSA_PAGE_SIZE = 128

# MXFP8 stores one E8M0 key scale per group of channels.
MXFP8_HEAD_DIM = 256
MXFP8_GROUP_SIZE = 32
