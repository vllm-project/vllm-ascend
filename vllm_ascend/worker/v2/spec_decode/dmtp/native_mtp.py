# SPDX-License-Identifier: Apache-2.0
"""Load native predictors that need a different model or checkpoint prefix from vLLM #71185."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from vllm.compilation.backends import set_model_tag
from vllm.config import set_current_vllm_config
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.gpu.spec_decode.dmtp.native_mtp import (
    NATIVE_MTP_PREFIX,
    NativeMTP,
    _attn_layer_names,
    _native_weights,
)

from .config import QWEN4_TEXT_TYPES


def _predictor_weights(config):
    # ModelSlim stores MTP weights and quantization scales in its own index.
    root = Path(config.model_config.model)
    index = root / "quant_model_weights.safetensors.index.json"
    if not config.model_config.quantization or not index.is_file():
        yield from _native_weights(config)
        return
    weight_map = json.loads(index.read_text())["weight_map"]
    shards = {path for name, path in weight_map.items() if name.startswith("mtp.")}
    for shard in sorted(shards):
        with safe_open(str(root / shard), framework="pt", device="cpu") as f:
            for name in f.keys():  # noqa: SIM118
                if name.startswith("mtp."):
                    yield name.removeprefix("mtp."), f.get_tensor(name)


def load_native_mtp(config, target_embed, device, max_num_reqs, max_num_tokens):
    target = config.model_config
    qwen4 = target.hf_text_config.model_type in QWEN4_TEXT_TYPES
    before = _attn_layer_names(config)
    with (
        set_current_vllm_config(config),
        set_model_tag(NATIVE_MTP_PREFIX),
        set_default_torch_dtype(target.dtype),
        torch.device(device),
    ):
        if qwen4:
            from vllm_ascend.models.qwen4_exp.mtp import AscendQwen4ExpMultiTokenPredictor

            from .qwen4 import Qwen4NativeMTP, native_config

            model = AscendQwen4ExpMultiTokenPredictor(
                vllm_config=native_config(config), prefix=f"{NATIVE_MTP_PREFIX}.mtp"
            )
        else:
            from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MultiTokenPredictor

            # Match the ModelSlim rules for mtp.fc and mtp.layers.*.
            model = Qwen3_5MultiTokenPredictor(vllm_config=config, prefix="mtp")

    if config.load_config.load_format == "dummy":
        from vllm.model_executor.model_loader.weight_utils import initialize_single_dummy_weight

        for name, tensor in model.state_dict().items():
            initialize_single_dummy_weight(tensor, name=name)
    else:
        loaded = model.load_weights(_predictor_weights(config))
        expected = {name for name, _ in model.named_parameters() if not name.startswith("embed_tokens.")}
        if missing := expected - loaded:
            raise ValueError(f"Native MTP weights missing: {sorted(missing)}")
    process_weights_after_loading(model, target, device)
    model.embed_tokens = target_embed
    layers = _attn_layer_names(config) - before
    if not layers:
        raise RuntimeError("DMTP native predictor registered no attention layers.")
    if qwen4:
        from vllm_ascend.models.qwen4_exp.hc_fused import prepare_model_textgr_weights

        prepare_model_textgr_weights(model)
        return Qwen4NativeMTP(model.eval(), layers, max_num_reqs, max_num_tokens)
    return NativeMTP(model.eval(), layers, max_num_reqs, max_num_tokens)
