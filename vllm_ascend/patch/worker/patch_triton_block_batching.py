# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Use the A3 automatic block batching policy in A2 workers.

Adapted from https://github.com/triton-lang/triton-ascend/pull/3804.
"""

from vllm_ascend.device import get_current_hardware_profile


def _install(batching):
    # Older wheels have no block batching. Only patch the matching pair of
    # hooks so the cached and uncached launch paths always agree.
    hooks = ("_bind_small_grid_launch", "_prepare_launch", "_baseline_options")
    if not all(callable(getattr(batching, name, None)) for name in hooks):
        return

    baseline_options = batching._baseline_options
    prepare_launch = batching._prepare_launch

    def bind(jit_tail, fallback, vector_cores):
        # Triton binds this initial dispatcher for *all* grids, after handling
        # dynamic reuse, argument name collisions and ordinary JIT cache reuse.
        def launch(args, kwargs, grid, warmup, device, stream):
            factor = kwargs.get("block_batching_factor", "auto")
            if factor == "auto":
                kwargs = baseline_options(kwargs)
            elif factor != 1:
                return fallback(args, kwargs, grid, warmup, device, stream)
            return jit_tail(args, kwargs, grid, warmup, device, stream)

        return launch

    def prepare(fn, args, kwargs, grid, warmup, device, backend, binding=None):
        # Unbound launches can also use block_batching_factor as kernel data.
        if "block_batching_factor" not in fn.arg_names and kwargs.get("block_batching_factor", "auto") == "auto":
            return baseline_options(kwargs), grid, None
        return prepare_launch(fn, args, kwargs, grid, warmup, device, backend, binding=binding)

    batching._bind_small_grid_launch = bind
    batching._prepare_launch = prepare


if get_current_hardware_profile().disable_triton_auto_block_batching:
    try:
        from triton.backends.ascend import block_batching  # type: ignore[import-untyped]
    except ImportError:
        pass  # Legacy Triton builds have no automatic block batching.
    else:
        _install(block_batching)
