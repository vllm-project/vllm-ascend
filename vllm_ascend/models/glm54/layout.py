# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from dataclasses import dataclass
from itertools import accumulate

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
        physical = getattr(config, "loop_physical_num_hidden_layers", getattr(config, "num_hidden_layers", None))
        start = getattr(config, "loop_prelude_layers", None)
        loop_layers = getattr(config, "loop_layers", None)
        cycles = getattr(config, "loop_cycles", None)
        if type(start) is not int or type(loop_layers) is not int or type(physical) is not int:
            raise ValueError("GLM-5.4 loop bounds must be integers")
        if type(cycles) is not int or cycles < 2:
            raise ValueError("GLM-5.4 requires at least two loop cycles")
        layout = cls(start, loop_layers, cycles, physical)
        if not 0 <= layout.start < layout.first_loop_end <= physical:
            raise ValueError("GLM-5.4 requires a nonempty loop within the physical layers")
        return layout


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


def expand_glm54_config(config, layout: Glm54Layout | None = None) -> Glm54Layout:
    if layout is None:
        layout = Glm54Layout.from_config(config)
    if not hasattr(config, "loop_physical_num_hidden_layers"):
        config.loop_physical_num_hidden_layers = layout.physical_layers
        if isinstance(getattr(config, "quantization_config", None), dict):
            config.quantization_config = map_quantization_layers(config.quantization_config, layout, expand=True)
    config.num_hidden_layers = layout.effective_layers
    pattern = getattr(config, "indexer_types", None)
    if pattern is not None:
        config.index_topk_pattern = expanded_index_pattern(pattern, layout)
    return layout


def expanded_index_pattern(indexer_types, layout):
    """Indexer roles of the execution slots: later loop cycles only reuse."""
    physical = "".join("F" if kind == "full" else "S" for kind in indexer_types)
    return physical[: layout.first_loop_end] + "S" * layout.coda_shift + physical[layout.first_loop_end :]


def glm54_pp_cuts(layout, pattern, start, end):
    """Layer boundaries inside ``(start, end)`` where a pipeline stage may end.

    A stage owns every cycle of the shared loop layers, and it starts on a slot
    that computes its own top-k indices instead of reusing the previous stage's.
    """
    return [
        cut
        for cut in range(start + 1, end)
        if (cut <= layout.start or cut >= layout.coda_start) and pattern[cut] == "F"
    ]


def default_glm54_pp_partition(layout, pattern, pp_size):
    """Layers per stage: keep halving the widest stage that can still be split."""
    stages = [(0, layout.effective_layers)]
    while len(stages) < pp_size:
        options = []
        for index, (start, end) in enumerate(stages):
            cuts = glm54_pp_cuts(layout, pattern, start, end)
            if cuts:
                nearest = min(cuts, key=lambda cut: (abs(2 * cut - start - end), cut))
                options.append((end - start, index, nearest))
        if not options:
            raise ValueError(
                f"GLM-5.4 supports at most {len(stages)} pipeline stages because the loop region "
                f"[{layout.start}, {layout.coda_start}) cannot be split"
            )
        _, index, cut = min(options, key=lambda option: (-option[0], option[1]))
        start, end = stages[index]
        stages[index : index + 1] = [(start, cut), (cut, end)]
    return [end - start for start, end in stages]


@dataclass(frozen=True)
class Glm54StagePlan:
    """What one pipeline stage runs per microbatch."""

    prelude: tuple[int, int]
    """Slots before the loop, ``(0, 0)`` when the stage runs none."""

    loop: tuple[int, int] | None
    """Loop layers run once per cycle, ``None`` when the stage runs none."""

    coda: tuple[int, int]
    """Slots after the loop, ``(0, 0)`` when the stage runs none."""

    loop_stages: int
    """Stages that share the loop; above one, every stage enters it once per cycle."""

    loop_index: int
    """Position among the stages sharing the loop, 0 when the stage runs no loop layer."""

    loop_first_rank: int
    """Pipeline rank of the first stage sharing the loop."""

    def slots(self, layout):
        """Execution slots in build order: the first cycle's before the later cycles'."""
        slots = [*range(*self.prelude), *range(*self.coda)]
        if self.loop is not None:
            for cycle in range(layout.cycles):
                base = layout.start + cycle * layout.loop_layers + self.loop[0]
                slots.extend(range(base, base + self.loop[1] - self.loop[0]))
        return tuple(sorted(slots))


def glm54_stage_plans(layout, sizes):
    """Map each stage's slot count onto the regions it runs.

    Slots are counted in execution order, so a stage that shares the loop owns
    as many slots of every cycle and a cut inside the loop falls between two of
    its layers.
    """
    ends = list(accumulate(sizes))
    if min(sizes) < 0 or ends[-1] != layout.effective_layers:
        raise ValueError(
            f"Pipeline partition {list(sizes)} does not cover the {layout.effective_layers} execution slots"
        )
    loop_slots = [
        max(0, min(end, layout.coda_start) - max(start, layout.start)) for start, end in zip([0, *ends], ends)
    ]
    sharing = [rank for rank, count in enumerate(loop_slots) if count]
    plans, first = [], 0
    for rank, (start, end) in enumerate(zip([0, *ends], ends)):
        loop = None
        if loop_slots[rank]:
            share, rest = divmod(loop_slots[rank], layout.cycles)
            if rest:
                executions = layout.cycles * layout.loop_layers
                raise ValueError(
                    f"GLM-5.4 pipeline stage {rank} runs {loop_slots[rank]} of the {executions} loop executions; "
                    "a stage that shares the loop must run the same layers in every cycle"
                )
            loop = (first, first + share)
            first = loop[1]
        plans.append(
            Glm54StagePlan(
                prelude=(start, min(end, layout.start)) if start < layout.start else (0, 0),
                loop=loop,
                coda=(max(start, layout.coda_start), end) if end > layout.coda_start else (0, 0),
                loop_stages=len(sharing),
                loop_index=sharing.index(rank) if loop else 0,
                loop_first_rank=sharing[0] if sharing else rank,
            )
        )
    return plans


def glm54_loop_cuts(layout, pattern):
    """Loop layers a stage may start on: those computing their own top-k indices."""
    return [layout.start + layer for layer in range(1, layout.loop_layers) if pattern[layout.start + layer] == "F"]


def glm54_inbound_anchor(layout, pattern, cut):
    """Slot of the full indexer whose top-k indices the layers from ``cut`` on read without computing.

    A cut between two stages that share the loop may fall inside a group of
    layers that share one indexer. The stage after the cut then reads a table
    the stage before it selected, so the table travels with the hand-off.
    Returns ``None`` when the layers from ``cut`` select their own indices or
    when the cut is outside the loop's first cycle.
    """
    if not layout.start < cut < layout.first_loop_end or pattern[cut] == "F":
        return None
    return pattern.rfind("F", 0, cut + 1)


def glm54_handoff_keys(layout, cut):
    """Tensors a stage starting at ``cut`` receives.

    Region boundaries carry one folded tensor, like the model output; cuts
    inside the prelude or the coda carry the unfused hidden states and residual.
    A stage that continues the loop's first cycle also receives the loop input,
    which the last stage sharing the loop needs for its gates.
    """
    if cut in (layout.start, layout.coda_start):
        return ["hidden_states"]
    if layout.start < cut < layout.first_loop_end:
        return ["hidden_states", "residual", "cycle_input"]
    return ["hidden_states", "residual"]


def normalize_glm54_weight_name(name):
    for prefix in ("model.language_model.", "language_model.model."):
        if name.startswith(prefix):
            name = "model." + name.removeprefix(prefix)
            break
    return name.replace(".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj.")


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
