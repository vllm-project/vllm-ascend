# SPDX-License-Identifier: Apache-2.0
"""Ascend execution for the upstream Inkling 2 Mini model."""

from functools import cache


@cache
def _install():
    from vllm.models.inkling2.nvidia import loop

    from . import eager, graph, grouped, sconv, vision

    eager.install(loop)
    grouped.install()
    graph.install()
    sconv.install()
    vision.install()


@cache
def _install_draft():
    from . import draft

    draft.install()


def install(*, with_dspark=False):
    _install()
    if with_dspark:
        _install_draft()
