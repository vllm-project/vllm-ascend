# SPDX-License-Identifier: Apache-2.0
"""Exercise both process-global tokenizer patches in a fresh interpreter."""

import importlib.util
import os
import subprocess
import sys

import pytest


def test_modelscope_fastokens_stream(tmp_path):
    for module in ("modelscope", "fastokens"):
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed")
    env = dict(os.environ, VLLM_USE_MODELSCOPE="True", VLLM_USE_FASTOKENS="1", HF_HUB_OFFLINE="1")
    subprocess.run(
        [sys.executable, __file__, str(tmp_path)],
        env=env,
        check=True,
        timeout=180,
    )


if __name__ == "__main__":
    import modelscope
    import tokenizers.decoders
    from transformers import Qwen2Tokenizer
    from vllm.plugins import load_general_plugins

    path = sys.argv[1]
    Qwen2Tokenizer(vocab={"a": 0, "b": 1}, merges=[]).save_pretrained(path)
    modelscope.patch_hub()
    load_general_plugins()
    from vllm.tokenizers.registry import get_tokenizer

    tokenizer = get_tokenizer(path, tokenizer_mode="hf")
    assert tokenizer.encode("ab", add_special_tokens=False) == [0, 1]
    stream = tokenizers.decoders.DecodeStream(ids=[0])
    assert stream.step(tokenizer._tokenizer, 1) == "b"
