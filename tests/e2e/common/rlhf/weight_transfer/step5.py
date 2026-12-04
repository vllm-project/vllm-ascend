# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the reduced Step5 vision-language checkpoint for the TP2 IPC test."""

import json
from pathlib import Path

from tests.e2e.common.rlhf.weight_transfer.case import WeightUpdateModelCase
from tests.e2e.common.rlhf.weight_transfer.weight_source import (
    IndexedCheckpointSource,
    _write_sharded_safetensors,
    download_modelscope_assets,
    sample_checkpoint_tensors,
)

SCHEMA_PATH = Path(__file__).with_name("step5_tp2_schema.json")
ASSET_REPOSITORY = "Eco-Tech/Step-5-Preview-w8a8-mxfp8"
ASSET_REVISION = "6088c116b11a580d6a7b229df1f46c4f1f939d3a"
# Public file SHA-256 checksums, not access tokens.
ASSET_HASHES = {
    "config.json": "a2a0b0a5576656bb16ad871b8417bdd89c780bc474bde30b2dd0b88fc6e679be",  # gitleaks:allow
    "tokenizer.json": "b564c620eb77fa11d0926011c2202347d6cfc358d79724ee04ae7007e13636f0",  # gitleaks:allow
    "tokenizer_config.json": "78202af487f4d4360e8d15cb0506d60718f8599770599c6f28f7f1fa045a591f",  # gitleaks:allow
    "special_tokens_map.json": "d47424bda11df4cedc3f9458915c465a28e601d3b7df0e78f6dff4d7727006c4",  # gitleaks:allow
    "chat_template.jinja": "9d459a466e9648721ef6dda4cd168d921c2b6b4e7c0a82e032d261ea9854ef2e",
}


def _reduce_vl_config(config: dict) -> None:
    text = config["text_config"]
    depth = 4  # Three sliding-attention layers followed by one DSA/MoE layer.
    for key in ("layer_types", "rope_theta", "partial_rotary_factors", "swiglu_limits", "swiglu_limits_shared"):
        text[key] = text[key][:depth]
    text.update(
        num_hidden_layers=depth,
        num_nextn_predict_layers=0,
        moe_num_experts=16,
        moe_layer_list=[3],
        moe_layers_enum="3",
        num_attention_heads=32,
        num_sliding_attention_heads=32,
        num_attention_groups=2,
        num_attention_groups_full_attention=2,
        num_attention_groups_sliding_attention=2,
    )
    text["attention_other_setting"].update(num_attention_heads=32, num_attention_groups=2)
    text["sparse_config"].update(sparse_indexer_num_heads=8, num_provider_groups=2)
    config["vision_config"]["layers"] = 2


def step5_vl_case(directory: Path) -> WeightUpdateModelCase:
    download_modelscope_assets(directory, ASSET_REPOSITORY, ASSET_REVISION, ASSET_HASHES)
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text())
    _reduce_vl_config(config)
    config_path.write_text(json.dumps(config))
    schema = json.loads(SCHEMA_PATH.read_text())
    tensors = sample_checkpoint_tensors(
        schema["text_tensors"] | schema["vision_tensors"],
        norm_suffixes=("norm.weight", "ln_pre.weight", "ln_1.weight", "ln_2.weight"),
        constant_suffixes={".gamma": 0.1, ".ssmax_s": 1.0, ".bias": 0.0},
    )
    _write_sharded_safetensors(directory, tensors, shard_limit=256 << 20)
    return WeightUpdateModelCase(
        id=f"step5-vl-tp2:{directory}",
        model=str(directory),
        hf_overrides={},
        weight_source_factory=IndexedCheckpointSource,
        image_prompt=True,
        # 4608 tokens exceed the DSA selection budget of 512 eight-token regions.
        prompts=(tuple(range(1000, 5608)), "Explain why the sky is blue in one sentence:"),
        extra_server_args=(
            "--no-enable-prefix-caching",
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "1",
            "--mm-processor-cache-gb",
            "0",
        ),
    )
