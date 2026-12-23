# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Perceptual similarity matching internals for the encoder cache.

The public interfaces stay in the parent package: ``cache_matcher`` and
``cache_store``. This subpackage holds the concrete ``phash_ssim`` matcher
and memcache store, the pHash/SSIM algorithms, the shared metadata index, and
configuration.
"""
