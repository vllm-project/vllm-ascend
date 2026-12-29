# SPDX-License-Identifier: Apache-2.0
"""Private MegaMoE bindings installed with the Ascend 950 native extension."""

from pathlib import Path

from . import _C
from .mega import SymmBuffer, fp8_fp4_mega_moe, transform_weights_for_mega_moe

__all__ = ["SymmBuffer", "fp8_fp4_mega_moe", "transform_weights_for_mega_moe"]

# Keep JIT artifacts separate from the unpatched external operator.
__version__ = "0.1.6+gfd5d22d.w8a8.1.top8only1"
_C.init(__version__, str(Path(__file__).resolve().parent))
