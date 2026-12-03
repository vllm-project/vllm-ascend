# SPDX-License-Identifier: Apache-2.0
from functools import lru_cache

from packaging.version import Version

from vllm_ascend.device import HardwareCapability, get_current_hardware_profile

_MIN_DSL_VERSION = Version("0.8.2")


@lru_cache(maxsize=1)
def is_step5_dsl_available() -> bool:
    """Check for the optional Toolkit runtime once per worker."""
    if not get_current_hardware_profile().supports(HardwareCapability.CANNBOT_DSL_SIMT_REGBASE):
        return False

    try:
        import cannbotdsl
    except ImportError:
        return False

    return Version(cannbotdsl.__version__) >= _MIN_DSL_VERSION
