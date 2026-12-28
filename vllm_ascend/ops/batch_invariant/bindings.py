# SPDX-License-Identifier: Apache-2.0
"""Install worker interfaces without inspecting model names or architectures."""

import sys
from functools import cache
from types import ModuleType

from vllm.triton_utils import HAS_TRITON

from vllm_ascend.batch_invariant import BatchInvariantBindings
from vllm_ascend.device.device_config import is_950


@cache
def install_worker_bindings():
    from vllm_ascend import ascend_forward_context as context
    from vllm_ascend.ops.batch_invariant.moe import make_moe_selector

    # Local imports in the platform see the updated selector automatically.
    # Earlier from-imports must share the same factory output, including
    # optional execution backends that the worker has already imported.
    selector = context.select_moe_comm_method
    consumers = tuple(
        mod
        for path, mod in sys.modules.copy().items()
        if path.startswith("vllm_ascend.")
        and isinstance(mod, ModuleType)
        and vars(mod).get("select_moe_comm_method") is selector
    )
    consumers = tuple(dict.fromkeys(consumers))
    expected = {(owner, "select_moe_comm_method"): selector for owner in consumers}
    targets = {"moe": consumers}
    implementations = [make_moe_selector]

    if HAS_TRITON and is_950():
        from vllm_ascend.models import qwen4_exp as exports
        from vllm_ascend.models.qwen4_exp.bi_bindings import bind_loaded_interfaces, make_lazy_exports

        _add_gdn_interfaces(expected, targets, implementations)
        expected[exports, "__getattr__"] = exports.__getattr__
        targets["exports"] = exports
        implementations.append(make_lazy_exports)

    group = BatchInvariantBindings(expected)
    group.collect(targets, *implementations)
    if "exports" in targets:
        bind_loaded_interfaces(exports)
    group.install()
    return group


def _add_gdn_interfaces(expected, targets, implementations):
    # The standard worker patch copies these methods onto the concrete
    # layer. Its constructor, forward and custom-op registry stay intact.
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention as layer

    from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention as native

    if layer._forward_core is not native._forward_core:
        return
    from vllm_ascend.attention.batch_invariant.gdn import prefill_chunk_alignment, prefill_core, recurrent_backend

    targets["gdn"] = layer
    expected[layer, "_forward_core"] = native._forward_core
    expected[layer, "get_attn_backend"] = native.get_attn_backend
    implementations.extend((prefill_core, recurrent_backend))
    # Only newer schedulers query this interface.
    if "get_prefill_chunk_alignment" in vars(layer):
        expected[layer, "get_prefill_chunk_alignment"] = layer.get_prefill_chunk_alignment
        implementations.append(prefill_chunk_alignment)
