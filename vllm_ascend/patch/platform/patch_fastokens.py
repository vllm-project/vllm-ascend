# SPDX-License-Identifier: Apache-2.0
"""Keep ModelScope-loaded Qwen tokenizers compatible with the Fastokens stream."""

from functools import wraps

from vllm import envs


def _patch_fastokens():
    if not (envs.VLLM_USE_MODELSCOPE and envs.VLLM_USE_FASTOKENS):
        return

    from tokenizers import Tokenizer
    from transformers import Qwen2Tokenizer, Qwen3_5Tokenizer
    from vllm.tokenizers import hf

    original = hf.get_cached_tokenizer
    if getattr(original, "_ascend_fastokens", False):
        return

    @wraps(original)
    def get_cached_tokenizer(tokenizer):
        # ModelScope may capture the subclass loader before Fastokens patches
        # TokenizersBackend. Repair only a native backend before vLLM copies it.
        if isinstance(tokenizer, (Qwen2Tokenizer, Qwen3_5Tokenizer)) and isinstance(
            getattr(tokenizer, "_tokenizer", None), Tokenizer
        ):
            import fastokens

            # Match the configured shim used by fastokens.patch_transformers().
            fastokens._swap_backend(tokenizer, fastokens._ConfiguredTokenizerShim)
        return original(tokenizer)

    get_cached_tokenizer._ascend_fastokens = True
    hf.get_cached_tokenizer = get_cached_tokenizer


_patch_fastokens()
