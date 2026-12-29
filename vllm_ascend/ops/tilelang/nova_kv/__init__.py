# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Public interface for NOVA-KV compressed attention on Ascend 950."""

from .decode import NovaKVDecode

__all__ = ["NovaKVDecode"]
