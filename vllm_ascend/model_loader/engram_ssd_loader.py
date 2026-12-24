# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
"""Load model parameters while keeping Engram table tensors on SSD."""

import json
from collections import defaultdict
from copy import copy
from pathlib import Path

import regex as re
from safetensors import safe_open
from tqdm import tqdm
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.weight_utils import _natural_sort_key, enable_tqdm

_TABLE = re.compile(r"(?:^|\.)layers\.(\d+)\.engram\.embed\.(weight|scale)$")


def _indexed_table_shards(folder, index):
    path = Path(folder) / index
    if not path.is_file():
        path = next(Path(folder).glob("*.safetensors.index.json"), path)
    try:
        mapping = json.loads(path.read_text())["weight_map"]
    except (FileNotFoundError, ValueError, KeyError):
        return {}
    by_file = defaultdict(list)
    for key, filename in mapping.items():
        by_file[Path(folder) / filename].append(key)
    return {file: keys for file, keys in by_file.items() if all(_TABLE.search(key) for key in keys)}


@register_model_loader("ascend_engram_ssd")
class EngramSSDModelLoader(DefaultModelLoader):
    _loaded_tables = {}

    def __init__(self, load_config):
        local_config = copy(load_config)
        local_config.load_format = "safetensors"
        super().__init__(local_config)

    def _get_weights_iterator(self, source):
        folder, files, safetensors, index = self._prepare_weights(
            source.model_or_path,
            source.subfolder,
            source.revision,
            source.fall_back_to_pt,
            source.allow_patterns_overrides,
        )
        if not safetensors:
            raise ValueError(f"Engram SSD requires a safetensors checkpoint: {folder}")
        skipped = set()
        EngramSSDModelLoader._loaded_tables.pop(source.model_or_path, None)
        pure = _indexed_table_shards(folder, index)
        files = sorted(files, key=_natural_sort_key)
        for file in tqdm(
            files, desc="Loading non-table weights", disable=not enable_tqdm(self.load_config.use_tqdm_on_load)
        ):
            if Path(file) in pure:
                skipped.update(pure[Path(file)])
                continue
            with safe_open(file, framework="pt") as shard:
                # safe_open exposes keys() but is not itself iterable.
                for name in list(shard.keys()):  # noqa: SIM118
                    if name.endswith((".engram.embed.weight", ".engram.embed.scale")):
                        if not _TABLE.search(name):
                            raise ValueError(f"Cannot locate the Engram layer for checkpoint table {name}")
                        skipped.add(name)
                    else:
                        yield source.prefix + name, shard.get_tensor(name)
        EngramSSDModelLoader._loaded_tables[source.model_or_path] = {_TABLE.search(key).groups() for key in skipped}


def assert_external_tables_complete(model_path, expected_layers):
    expected = {(str(layer), part) for layer in expected_layers for part in ("weight", "scale")}
    got = EngramSSDModelLoader._loaded_tables.pop(model_path, None)
    if got != expected:
        raise RuntimeError(f"Engram SSD table ledger mismatch: checkpoint={got}, expected={expected}")
