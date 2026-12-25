# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from dataclasses import dataclass

import regex as re


@dataclass(frozen=True)
class Glm54Layout:
    start: int
    loop_layers: int
    cycles: int
    physical_layers: int

    @property
    def first_loop_end(self):
        return self.start + self.loop_layers

    @property
    def coda_start(self):
        return self.start + self.cycles * self.loop_layers

    @property
    def coda_shift(self):
        return (self.cycles - 1) * self.loop_layers

    @property
    def effective_layers(self):
        return self.physical_layers + self.coda_shift

    def physical_layer(self, slot):
        if slot < self.start:
            return slot
        if slot < self.coda_start:
            return self.start + (slot - self.start) % self.loop_layers
        return slot - self.coda_shift

    @classmethod
    def from_config(cls, config):
        physical = getattr(config, "loop_physical_num_hidden_layers", config.num_hidden_layers)
        if hasattr(config, "loop_prelude_layers"):
            return cls(config.loop_prelude_layers, config.loop_layers, config.loop_cycles, physical)
        return cls(config.loop_start_layer, config.loop_end_layer - config.loop_start_layer, 2, physical)


def indexer_checkpoint_prefix(prefix, config):
    if getattr(config, "model_type", None) != "glm_loop_text":
        return prefix
    layout = Glm54Layout.from_config(config)

    def remap(match):
        slot = int(match[2])
        if not layout.coda_start <= slot < layout.effective_layers:
            return match[0]
        return f"{match[1]}{layout.physical_layer(slot)}"

    return re.sub(r"(layers\.)([0-9]+)(?=\.)", remap, prefix, count=1)


def map_quantization_layers(quant, layout, *, expand):
    quant = deepcopy(quant)
    for key in ("ignored_layers", "modules_to_not_convert"):
        if key not in quant:
            continue
        names = []
        for name in quant[key]:
            match = re.match(r"^(.*?layers\.)(\d+)(\..*)?$", name)
            if match is None:
                names.append(name)
                continue
            prefix, index, suffix = match.groups()
            index = int(index)
            if expand:
                if index < layout.physical_layers:
                    slots = [slot for slot in range(layout.effective_layers) if layout.physical_layer(slot) == index]
                else:
                    # Keep exclusions for the draft after the expanded target.
                    slots = [index + layout.coda_shift]
            else:
                slots = [layout.physical_layer(index)]
            names.extend(f"{prefix}{slot}{suffix or ''}" for slot in slots)
        quant[key] = list(dict.fromkeys(names))
    return quant


def expand_glm54_config(config):
    layout = Glm54Layout.from_config(config)
    if not hasattr(config, "loop_physical_num_hidden_layers"):
        config.loop_physical_num_hidden_layers = layout.physical_layers
        if isinstance(getattr(config, "quantization_config", None), dict):
            config.quantization_config = map_quantization_layers(config.quantization_config, layout, expand=True)
    config.num_hidden_layers = layout.effective_layers
    pattern = getattr(config, "indexer_types", None)
    if pattern is not None:
        physical = "".join("F" if kind == "full" else "S" for kind in pattern)
        config.index_topk_pattern = (
            physical[: layout.first_loop_end] + "S" * layout.coda_shift + physical[layout.first_loop_end :]
        )
    return layout


def remap_glm54_weight_name(name, layout):
    match = re.match(r"^model\.layers\.(\d+)\.(.+)$", name)
    if match is not None:
        index, suffix = match.groups()
        index = int(index)
        if index >= layout.physical_layers:
            return None
        if index >= layout.first_loop_end:
            index += layout.coda_shift
        return f"model.layers.{index}.{suffix}"
    return name
