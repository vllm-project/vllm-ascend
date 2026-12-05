# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import operator

import torch
import torch._inductor.pattern_matcher as pm
from torch._higher_order_ops.auto_functionalize import auto_functionalized_v2
from torch._inductor.pattern_matcher import Match, PatternMatcherPass
from vllm.compilation.passes.inductor_pass import enable_fake_mode
from vllm.compilation.passes.vllm_inductor_pass import VllmInductorPass
from vllm.config import VllmConfig
from vllm.config.utils import Range
from vllm.distributed import get_tp_group

from vllm_ascend.compilation.passes import base_pattern
from vllm_ascend.ops.triton.pad_rows import pad_rows

_PAD = torch.ops.aten.constant_pad_nd.default
_VIEWS = (torch.ops.aten.view.default, torch.ops.aten.reshape.default, torch.ops.aten.detach.default)
# Keep pad_rows variable when registering the example graph.
_EXAMPLE_PAD_ROWS = 13
_EXAMPLE_WIDTH = 8


class OutputRowPaddingPattern(base_pattern.BasePattern):
    def __init__(self, config: VllmConfig):
        super().__init__(config)
        group = get_tp_group()
        self.tp_size = group.world_size
        self.group_name = group.unique_name

    def get_inputs(self) -> list[torch.Tensor]:
        rows = (-_EXAMPLE_PAD_ROWS) % self.tp_size or self.tp_size
        return [torch.empty(rows, _EXAMPLE_WIDTH, dtype=self.dtype, device=self.vllm_config.device_config.device)]

    def get_pattern(self):
        def pattern(x: torch.Tensor, num_pad_rows: int) -> torch.Tensor:
            padded = _PAD(x, [0, 0, 0, num_pad_rows], 0.0)
            return torch.ops.vllm.reduce_scatter.default(padded, 0, self.tp_size, self.group_name)

        return pattern

    def get_replacement(self):
        def replacement(x: torch.Tensor, num_pad_rows: int) -> torch.Tensor:
            padded = pad_rows(x, num_pad_rows)
            return torch.ops.vllm.reduce_scatter.default(padded, 0, self.tp_size, self.group_name)

        return torch.func.functionalize(replacement)

    def pattern_key(self) -> str:
        return f"{type(self).__name__}_{self.tp_size}_{self.group_name}"

    def _is_output_buffer_padding(self, match: Match) -> bool:
        pad = next((node for node in match.nodes if node.target == _PAD), None)
        if pad is None:
            # Zero padding may have been canonicalized to a clone.
            return False
        value = pad.args[2] if len(pad.args) > 2 else pad.kwargs.get("value", 0.0)
        if math.copysign(1.0, value) < 0:
            return False
        source = pad.args[0]
        while source.target in _VIEWS:
            source = source.args[0]
        if source.target is operator.getitem and source.args[0].target is auto_functionalized_v2:
            call = source.args[0]
            base_index = source.args[1] - max(1, len(call.args[0]._schema.returns))
            if base_index < 0:
                return False
            source = call.kwargs["_all_bases"][base_index]
        if source.target != torch.ops.aten.empty.memory_format:
            return False
        device = source.kwargs.get("device")
        return isinstance(device, (str, torch.device)) and str(device).split(":")[0] == "npu"

    @enable_fake_mode
    def register(self, pm_pass: PatternMatcherPass) -> None:
        pattern_id = self.pattern_key()
        registered = base_pattern._registered_by_matcher.setdefault(pm_pass, set())
        pattern_fn = self.get_pattern()
        replacement_fn = self.get_replacement()
        example_inputs = self.get_inputs()
        scalar_workaround = {"num_pad_rows": _EXAMPLE_PAD_ROWS}

        if pattern_id not in registered:
            pm.register_replacement(
                pattern_fn,
                replacement_fn,
                example_inputs,
                pm.fwd_only,
                pm_pass,
                extra_check=self._is_output_buffer_padding,
                scalar_workaround=scalar_workaround,
            )
            registered.add(pattern_id)

        if pattern_id not in base_pattern._registered_patterns:
            stream_check = self.get_extra_stream_scope_check()
            base_pattern.nge.register_replacement(
                search_fn=pattern_fn,
                replace_fn=replacement_fn,
                example_inputs=example_inputs,
                extra_check=lambda match: stream_check(match) and self._is_output_buffer_padding(match),
                scalar_workaround=scalar_workaround,
            )
            base_pattern._registered_patterns.add(pattern_id)


class OutputRowPaddingPass(VllmInductorPass):
    def __init__(self, config: VllmConfig):
        super().__init__(config)
        self.pattern_match_passes = PatternMatcherPass(pass_name="output_row_padding")
        OutputRowPaddingPattern(config).register(self.pattern_match_passes)

    def __call__(self, graph: torch.fx.Graph) -> None:
        self.begin()
        self.matched_count = self.pattern_match_passes.apply(graph)
        self.end_and_log()

    def is_applicable_for_range(self, compile_range: Range) -> bool:
        return True
