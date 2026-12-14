# SPDX-License-Identifier: Apache-2.0
"""Ascend execution for the upstream Inkling 2 Mini model."""

from contextlib import ExitStack, contextmanager
from functools import cache


@cache
def _install():
    from vllm.models.inkling2.nvidia import loop, sconv
    from vllm.models.inkling2.nvidia.ops import conv_mix

    from vllm_ascend.device.device_op import DeviceOperator

    from . import eager, graph, grouped, vision

    eager.install(loop)
    grouped.install()
    graph.install()
    make_short_conv = DeviceOperator.get_inkling2_short_conv()
    if make_short_conv is not None:
        short_conv = make_short_conv(eager.short_conv)
        sconv.short_conv = conv_mix.short_conv = eager.short_conv = short_conv
    vision.install()


@cache
def _install_draft():
    from . import draft

    draft.install()


@contextmanager
def model_load_scope(*, with_dspark=False):
    """Install execution overrides and scope constructor substitutions to loading."""
    from .vision import attention_load_scope

    _install()
    with ExitStack() as stack:
        stack.enter_context(attention_load_scope())
        if with_dspark:
            from .draft import cache_backend_load_scope

            _install_draft()
            stack.enter_context(cache_backend_load_scope())
        yield
