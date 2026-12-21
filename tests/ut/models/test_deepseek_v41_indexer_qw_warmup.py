# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
import types
from types import SimpleNamespace

from vllm_ascend.models.deepseek_v41 import indexer


def _install_fake_qw(monkeypatch, *, t_dyn: bool, buckets: list[tuple[int, int, int]]):
    compiled: list[tuple[int, object]] = []

    def geometry_ctor(*args, staged_bf16=False):
        return (args, staged_bf16)

    def plan_for(first_row, geometry):
        return ("plan", first_row, geometry)

    def run_for(plan, geometry):
        compiled.append((plan[1], geometry))

    qw_mod = SimpleNamespace(
        T_DYN=t_dyn,
        Geometry=geometry_ctor,
        resolve_cube_cores=lambda: 28,
        _buckets_cached=lambda geometry: buckets,
        _plan_for=plan_for,
        _run_for=run_for,
    )
    ops_pkg = types.ModuleType("ops")
    ops_pkg.indexer_prologue_qw = qw_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ops", ops_pkg)
    monkeypatch.setitem(sys.modules, "ops.indexer_prologue_qw", qw_mod)
    return compiled


def test_warm_indexer_qw_templates_compiles_reachable_buckets_once(monkeypatch):
    indexer._warm_indexer_qw_templates.cache_clear()
    buckets = [
        (0, 1, 16),
        (1, 17, 64),
        (2, 65, 112),
        (3, 113, 256),
        (4, 257, 4096),
    ]
    compiled = _install_fake_qw(monkeypatch, t_dyn=True, buckets=buckets)

    # First call compiles all buckets with first_row <= 160 (including <113 small buckets).
    count = indexer._warm_indexer_qw_templates(indexer._QW_FLASH_SHAPE, 160, 0)
    assert count == 4
    assert [row for row, _ in compiled] == [1, 17, 65, 113]

    # Second call with same key hits @cache and does not recompile.
    count_again = indexer._warm_indexer_qw_templates(indexer._QW_FLASH_SHAPE, 160, 0)
    assert count_again == 4
    assert len(compiled) == 4

    # Larger prefill budget (e.g. 24576) compiles all buckets including the 257..4096 bucket.
    count_prefill = indexer._warm_indexer_qw_templates(indexer._QW_FLASH_SHAPE, 24576, 0)
    assert count_prefill == 5
    assert [row for row, _ in compiled[4:]] == [1, 17, 65, 113, 257]


def test_warm_indexer_qw_templates_skips_when_static_or_missing(monkeypatch):
    indexer._warm_indexer_qw_templates.cache_clear()
    compiled = _install_fake_qw(monkeypatch, t_dyn=False, buckets=[(0, 1, 16)])
    assert indexer._warm_indexer_qw_templates(indexer._QW_FLASH_SHAPE, 160, 1) == 0
    assert compiled == []

    indexer._warm_indexer_qw_templates.cache_clear()
    monkeypatch.setitem(sys.modules, "ops", None)
    monkeypatch.setitem(sys.modules, "ops.indexer_prologue_qw", None)
    assert indexer._warm_indexer_qw_templates(indexer._QW_FLASH_SHAPE, 160, 2) == 0
