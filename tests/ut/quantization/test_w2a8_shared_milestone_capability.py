# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared milestone policy follows each executing MLP, not a cached comm."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.mark.parametrize("capabilities", [(True, False, True), (False, True, False), (None,)])
def test_shared_milestone_is_per_invocation(capabilities):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/fused_moe/moe_comm_method.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MoECommMethod")
    fn = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "fused_experts")
    calls = []
    events = []
    gmm2 = object()
    dispatch_output = NS(hidden_states=object(), combine_metadata=object(), group_list_type=1, group_list=object())

    def record():
        event = object()
        events.append(event)
        calls.append(("record", event))
        return event

    def dispatch(**_kwargs):
        calls.append(("dispatch", None))
        return dispatch_output

    def mlp(inputs, scheme):
        calls.append(("mlp", None))
        return inputs.hidden_states, None if getattr(scheme, "shared_activation_overlap_before_mlp", False) else gmm2

    dtypes = {name: name for name in ("float32", "float16", "bfloat16", "int8", "float8_e4m3fn", "uint8")}
    scope = {
        "torch": NS(**dtypes),
        "_EXTRA_CTX": NS(moe_comm_method=object()),
        "maybe_record_event": record,
        "build_token_dispatch_input": lambda **kwargs: kwargs,
        "build_mlp_compute_input": lambda **_kwargs: dispatch_output,
        "apply_moe_mlp": mlp,
        "FusedExpertsResult": NS,
    }
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), fn], type_ignores=[]
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    comm = NS(
        moe_config=object(),
        token_dispatcher=NS(token_dispatch=dispatch, token_combine=lambda **kwargs: kwargs["hidden_states"]),
        _apply_mlp=lambda inputs: mlp(inputs, None),
    )
    for capability in capabilities:
        calls.clear()
        events.clear()
        scheme = None if capability is None else NS(shared_activation_overlap_before_mlp=capability)
        result = scope["fused_experts"](comm, NS(hidden_states=NS(dtype="bfloat16")), scheme)
        if capability:
            assert result.shared_activation_overlap_start_evt is events[0]
            assert result.before_gmm2_evt is None
            assert [name for name, _ in calls] == ["record", "dispatch", "mlp", "record"]
        else:
            assert result.shared_activation_overlap_start_evt is gmm2
            assert result.before_gmm2_evt is gmm2
            assert [name for name, _ in calls] == ["record", "dispatch", "mlp", "record"]
        assert not hasattr(comm, "shared_activation_overlaps_routed_gmm1")
