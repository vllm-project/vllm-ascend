"""Version checks for the vLLM APIs used by AscendStore."""

from vllm_ascend.utils import vllm_version_is


def is_vllm_034() -> bool:
    return vllm_version_is("0.34.0")
