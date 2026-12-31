# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Optional CATLASS Python DSL support."""

from importlib.util import find_spec

HAS_CATLASS = find_spec("catlass") is not None
