# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional fla_npu (flash-linear-attention-npu) import helpers."""

from collections.abc import Callable
from typing import Any

_FLA_INSTALL_HINT = (
    "Install the matching `flash-linear-attention-npu` wheel for your Ascend "
    "hardware (`flash-linear-attention-npu-a2`, `-a3`, or `-a5`) from the "
    "Ascend PyPI index."
)


def make_missing_fla_op(op_name: str, import_err: ImportError) -> Callable[..., Any]:
    """Return a placeholder callable that raises an actionable ImportError."""

    def _missing_op(*args: Any, **kwargs: Any) -> Any:
        raise ImportError(
            f"`{op_name}` requires the optional `fla_npu` (flash-linear-attention-npu) package. {_FLA_INSTALL_HINT}"
        ) from import_err

    _missing_op.__name__ = op_name
    return _missing_op
