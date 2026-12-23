# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend HiSparse adapters for stage-local pools and Core configuration."""

import ast
import functools
import inspect
import textwrap


def plan_pipeline_host_pool(config, scheduler, workers):
    """Admit logical Host IDs that exist on every participating PP stage.

    Workers retain their own physical capacities and layer strides. In
    particular, an uneven partition must never inherit stage zero's stride.
    Only the scheduler's logical ID range is intersected across stages.
    """
    if config.attention_config.hisparse_config is None or config.parallel_config.pipeline_parallel_size == 1:
        return
    capacities = [worker.hisparse_host_num_blocks for worker in workers]
    if not capacities or any(capacity is None or capacity <= 0 for capacity in capacities):
        raise ValueError("Every HiSparse PP worker must provide a nonempty Host pool")
    if any(worker.hisparse_shared_host_pool != workers[0].hisparse_shared_host_pool for worker in workers):
        raise ValueError("HiSparse PP workers must agree on Host sharing")
    scheduler.hisparse_host_num_blocks = min(capacities)


def adapt_pipeline_validation(original, supported):
    """Replace exactly Core's standalone PP guard, preserving all other checks.

    Core has no backend capability hook for this check. Match its complete
    condition and error before adapting it; changed upstream validation fails
    closed. No configuration value or Core source file is rewritten.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    function = tree.body[0]
    guard = ast.parse("self.parallel_config.pipeline_parallel_size > 1", mode="eval").body
    error = ast.parse('raise ValueError("HiSparse does not support pipeline parallelism.")').body[0]
    matches = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.If)
        and ast.dump(node.test) == ast.dump(guard)
        and len(node.body) == 1
        and ast.dump(node.body[0]) == ast.dump(error)
        and not node.orelse
    ]
    if len(matches) != 1 or original.__closure__:
        raise RuntimeError("Unsupported Core HiSparse PP validation; keep pipeline parallelism disabled")
    matches[0].test = ast.BoolOp(
        op=ast.And(),
        values=[
            matches[0].test,
            ast.UnaryOp(
                op=ast.Not(),
                operand=ast.Call(
                    func=ast.Name(id="_ascend_hisparse_pp_supported", ctx=ast.Load()),
                    args=[ast.Name(id="self", ctx=ast.Load())],
                    keywords=[],
                ),
            ),
        ],
    )
    function.decorator_list = []
    namespace = {**original.__globals__, "_ascend_hisparse_pp_supported": supported}
    exec(compile(ast.fix_missing_locations(tree), inspect.getfile(original), "exec"), namespace)
    return functools.wraps(original)(namespace[function.name])


def wrap_pipeline_validation(original, supported):
    adapted = None

    @functools.wraps(original)
    def validate(config):
        nonlocal adapted
        if config.parallel_config.pipeline_parallel_size <= 1 or not supported(config):
            return original(config)
        if adapted is None:
            adapted = adapt_pipeline_validation(original, supported)
        return adapted(config)

    return validate


def install_pipeline_validation():
    from vllm.config import VllmConfig
    from vllm.platforms import current_platform
    from vllm.v1.engine import core

    if not getattr(core.plan_kv_cache, "_ascend_hisparse_pp", False):
        return

    def supported(config):
        backend = current_platform.get_hisparse_backend_cls()
        transfer = config.kv_transfer_config
        return backend == "vllm_ascend.hisparse.backend.AscendHiSparseBackend" and (
            config.attention_config.hisparse_config is not None
            or (transfer is not None and transfer.has_connector("HiSparseConnector"))
        )

    if not getattr(VllmConfig.__post_init__, "_ascend_hisparse_pp", False):
        adapted = wrap_pipeline_validation(VllmConfig.__post_init__, supported)
        adapted._ascend_hisparse_pp = True
        VllmConfig.__post_init__ = adapted
