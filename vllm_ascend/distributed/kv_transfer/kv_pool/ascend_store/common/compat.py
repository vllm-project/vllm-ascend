"""Version checks for the vLLM APIs used by AscendStore."""

from vllm.config import VllmConfig

from vllm_ascend.utils import vllm_version_is


def is_vllm_034() -> bool:
    return vllm_version_is("0.34.0")


def get_num_hash_lookahead_tokens(vllm_config: VllmConfig) -> int:
    return 0 if is_vllm_034() else vllm_config.num_hash_lookahead_tokens
