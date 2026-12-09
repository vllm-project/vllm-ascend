# SPDX-License-Identifier: Apache-2.0
"""Ascend execution for the upstream Inkling 2 Mini text model."""
from functools import cache


@cache
def install():
    from vllm.models.inkling2.nvidia import loop

    from . import eager, graph, grouped, sconv

    eager.install(loop)
    grouped.install()
    graph.install()
    sconv.install()
