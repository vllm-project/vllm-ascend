# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint layout for the HY4 Flash node-local Engram owner."""

import json


def validate_flash_owner(config):
    from vllm.config.engram import model_has_engram_layers

    model = config.model_config
    if model.architecture not in (
        "HYV4FlashForCausalLM",
        "HYV4FlashVLForConditionalGeneration",
    ) or not model_has_engram_layers(model):
        raise ValueError("Local Engram requires a DeepSeek V4.1 or HY4 Flash model with Engram layers")
    storage = config.engram_config
    if not storage or not storage.cpu_offload or storage.dp_shared_memory:
        raise ValueError("HY4 local Engram requires cpu_offload=true and dp_shared_memory=false")
    parallel = config.parallel_config
    if (
        parallel.data_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
    ):
        raise ValueError("HY4 local Engram requires DP=PP=PCP=1")
    if config.speculative_config is not None:
        raise ValueError("HY4 local Engram does not support a separate draft weight loader")


def embedding_name(layer_id: int) -> str:
    return f"model.layers.{layer_id - 1}.engram_layer.multi_head_embedding.embedding"


def _embedding_parts(index, layer_id, rows, width, read_part):
    # The VL wrapper strips an extra model prefix. Older checkpoints use
    # one-based .engram. layer numbers instead of zero-based .engram_layer.
    prefixes = [
        prefix + name
        for prefix in ("", "language_model.", "language_model.model.")
        for name in (embedding_name(layer_id), f"model.layers.{layer_id}.engram.multi_head_embedding.embedding")
    ]
    matches = [p for p in prefixes if f"{p}.weight" in index]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one HY4 Engram weight for layer {layer_id}")
    prefix = matches[0]
    weight = read_part(index, f"{prefix}.weight")
    if weight["shape"] != [rows, width] or weight["dtype"] not in ("BF16", "F8_E4M3", "F8_E4M3FN", "I8"):
        raise ValueError(f"Invalid HY4 Engram weight: {prefix}")
    parts = {"weight": weight}
    scales = [leaf for leaf in ("weight_scale_inv", "scale") if f"{prefix}.{leaf}" in index]
    if weight["dtype"] == "BF16":
        if scales:
            raise ValueError(f"Unexpected BF16 Engram scale: {prefix}")
        return parts

    int8 = weight["dtype"] == "I8"
    leaf = "scale" if int8 else "weight_scale_inv"
    if scales != [leaf]:
        raise ValueError(f"Expected only {prefix}.{leaf} for {weight['dtype']} Engram")
    scale = read_part(index, f"{prefix}.{leaf}")
    shape = scale["shape"]
    if int8:
        if scale["dtype"] != "F32" or len(shape) != 2 or shape[0] != rows or shape[1] <= 0 or width % shape[1]:
            raise ValueError(f"Invalid INT8 Engram group scale: {prefix}")
    elif scale["dtype"] != "BF16" or shape != [rows]:
        raise ValueError(f"Invalid FP8 Engram row scale: {prefix}")
    parts[leaf] = scale
    return parts


def flash_tables(root, text, tp_size, read_part):
    from vllm.models.hy_v4_flash.common.engram import head_range

    layers = text["engram_layer_ids"]
    heads = text["engram_n_head_per_ngram"]
    dim = text["engram_n_embed_per_ngram"]
    if heads <= 0 or dim <= 0 or dim % heads:
        raise ValueError("Invalid HY4 Engram head dimension")
    width = dim // heads
    if not layers or len(set(layers)) != len(layers) or min(layers) < 1 or tp_size < 1:
        raise ValueError("Invalid HY4 Engram layout")
    # DefaultModelLoader restricts the lazy stream to the standard index
    # when present. Never attach a same-named table from a different export.
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        index_path = root / "quant_model_weights.safetensors.index.json"
    index = json.loads(index_path.read_bytes())["weight_map"]
    tables = {}
    for layer_id in layers:
        groups = text["engram_layer_head_vocab_sizes"][str(layer_id)]
        sizes = [size for order in groups for size in order]
        if not sizes or any(len(group) != heads for group in groups) or min(sizes) <= 0:
            raise ValueError(f"Invalid HY4 Engram head sizes for layer {layer_id}")
        parts = _embedding_parts(index, layer_id, sum(sizes), width, read_part)
        for rank in range(tp_size):
            first, last = head_range(sizes, tp_size, rank)
            start, rows = sum(sizes[:first]), sum(sizes[first:last])
            # A head boundary need not be page-aligned. Copy each slice to
            # a separate memfd so worker mappings always start at offset 0.
            shard = {}
            for leaf, part in parts.items():
                stride = part["size"] // part["shape"][0]
                shard[leaf] = dict(
                    part,
                    row_start=start,
                    shape=[rows, *part["shape"][1:]],
                    offset=part["offset"] + start * stride,
                    size=rows * stride,
                )
            tables[f"{embedding_name(layer_id)}:tp{rank}"] = shard
    return tables
