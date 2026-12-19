#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Unit tests for the FX slice_scatter + copy_ reinplace pass."""

from __future__ import annotations

import importlib
import math
import operator
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.fx as fx
from torch._dynamo.backends.common import aot_autograd
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx import Interpreter

from vllm_ascend.compilation.passes.slice_scatter_reinplace import (
    _collect_storage_roots,
    _has_external_storage_root,
    reinplace_slice_scatter_epilogue,
    reinplace_slice_scatter_post_pass,
)


def _fresh_fake(
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.float32,
    *,
    mode: FakeTensorMode | None = None,
) -> torch.Tensor:
    """Allocate a fake tensor backed by a brand-new storage."""
    if mode is not None:
        with mode:
            return torch.empty(shape, dtype=dtype)
    with FakeTensorMode():
        return torch.empty(shape, dtype=dtype)


def _compile_with_pass(fn, *, dynamic: bool = False):
    """Compile ``fn`` via ``aot_autograd`` (matching npugraph_ex input-mutation capture)."""
    stats: dict[str, list] = {"before": [], "after": [], "rewritten": [], "gms": []}

    def fw_compiler(gm: fx.GraphModule, example_inputs):
        stats["before"].append([n.target for n in gm.graph.nodes if n.op == "call_function"])
        count = reinplace_slice_scatter_epilogue(gm)
        gm.graph.eliminate_dead_code()
        gm.recompile()
        stats["rewritten"].append(count)
        stats["after"].append([n.target for n in gm.graph.nodes if n.op == "call_function"])
        stats["gms"].append(gm)
        return gm

    compiled = torch.compile(
        fn,
        backend=aot_autograd(fw_compiler=fw_compiler, keep_inference_input_mutations=True),
        dynamic=dynamic,
    )
    return compiled, stats


def _build_fresh_scatter_graph(
    *,
    dst_val: torch.Tensor | None,
    x_shape: tuple[int, ...] = (4, 2),
    fresh_val: torch.Tensor | None = None,
    set_fresh_meta: bool = True,
    scatter_end: int = 4,
    extra_placeholder: tuple[str, torch.Tensor] | None = None,
    between_ss_copy_fn=None,
    before_ss_fn=None,
    return_ss: bool = False,
) -> fx.GraphModule:
    """Build a minimal ``dst[:end].copy_(x + 1)`` FX graph with distinct storages."""
    mode = FakeTensorMode()
    graph = fx.Graph()
    dst = graph.placeholder("dst")
    if dst_val is not None:
        dst.meta["val"] = dst_val
    other = None
    if extra_placeholder is not None:
        other = graph.placeholder(extra_placeholder[0])
        other.meta["val"] = extra_placeholder[1]
    x = graph.placeholder("x")
    x.meta["val"] = _fresh_fake(x_shape, mode=mode)
    fresh = graph.call_function(torch.ops.aten.add.Tensor, (x, 1.0))
    if set_fresh_meta:
        fresh.meta["val"] = fresh_val if fresh_val is not None else _fresh_fake(x_shape, mode=mode)
    if before_ss_fn is not None:
        before_ss_fn(graph, dst, fresh, other)
    ss = graph.call_function(torch.ops.aten.slice_scatter.default, (dst, fresh, 0, 0, scatter_end, 1))
    if between_ss_copy_fn is not None:
        between_ss_copy_fn(graph, dst, fresh, other)
    graph.call_function(torch.ops.aten.copy_.default, (dst, ss))
    graph.output((ss,) if return_ss else ())
    return fx.GraphModule({}, graph)


def _build_copy_wrapped_view_graph(
    view_builder,
    *,
    dst_slice_range: tuple[int, int] = (0, 4),
    view_meta_mode: str = "distinct",
) -> tuple[fx.GraphModule, fx.Node, fx.Node]:
    """Build ``copied = copy(dst[s:e], view(dst)); ss = slice_scatter(dst, copied); copy_(dst, ss)``.

    ``view_meta_mode="distinct"`` assigns valid fresh FakeTensor ``meta["val"]``
    to every intermediate view/container node so neither missing-metadata
    fail-closed checks nor ``StorageWeakRef`` equality can mask broken
    alias-edge tracing.
    """
    mode = FakeTensorMode()
    graph = fx.Graph()
    dst = graph.placeholder("dst")
    dst_fake = _fresh_fake((10, 2), mode=mode)
    dst.meta["val"] = dst_fake
    before_nodes = set(graph.nodes)
    view_node = view_builder(graph, dst)
    start, end = dst_slice_range
    # Populate metadata on every node created by view_builder (including container
    # nodes such as split/chunk/unsafe_split/unsafe_chunk/broadcast_tensors) so
    # missing container metadata cannot mask broken alias-edge tracing.
    for created in graph.nodes:
        if created in before_nodes:
            continue
        if view_meta_mode == "distinct":
            created.meta["val"] = _fresh_fake((end - start, 2), mode=mode)
        elif view_meta_mode == "aliased":
            with mode:
                created.meta["val"] = dst_fake[start:end]
    dst_slice = graph.call_function(torch.ops.aten.slice.Tensor, (dst, 0, start, end, 1))
    with mode:
        dst_slice.meta["val"] = dst_fake[start:end]
    copied = graph.call_function(torch.ops.aten.copy.default, (dst_slice, view_node))
    copied.meta["val"] = _fresh_fake((end - start, 2), mode=mode)
    ss = graph.call_function(torch.ops.aten.slice_scatter.default, (dst, copied, 0, start, end, 1))
    graph.call_function(torch.ops.aten.copy_.default, (dst, ss))
    graph.output(())
    return fx.GraphModule({}, graph), dst, view_node


def test_reinplace_basic_and_dynamic_symint_slice():
    """MTP hidden buffer pattern ``buf[:n].copy_(y)`` with dynamic ``n``."""

    def fn(buf, x):
        y = x * 2.0 + 1.0
        buf[: x.shape[0]].copy_(y)
        return y + 3.0

    compiled, stats = _compile_with_pass(fn, dynamic=True)
    buf = torch.full((32, 8), -7.0)
    for n in (4, 12, 8, 0):
        x = torch.randn((n, 8))
        ref_buf = buf.clone()
        ref_out = fn(ref_buf, x)
        out = compiled(buf, x)
        torch.testing.assert_close(out, ref_out)
        torch.testing.assert_close(buf, ref_buf)

    assert stats["rewritten"] == [1, 1]
    assert all(torch.ops.aten.slice_scatter.default in ops for ops in stats["before"])
    assert all(torch.ops.aten.slice_scatter.default not in ops for ops in stats["after"])
    assert all(torch.ops.aten.copy.default not in ops for ops in stats["after"])
    assert all(torch.ops.aten._assert_scalar.default in ops for ops in stats["after"])


def test_reinplace_offset_dim_step_and_cast():
    """Non-zero offset, non-zero dim, step > 1, and dtype cast all reinplace."""

    def fn(buf, x):
        y = x + 1.0
        buf[:, 2:10:2].copy_(y)
        return y.sum()

    compiled, stats = _compile_with_pass(fn)
    buf = torch.full((4, 12), -3.0, dtype=torch.bfloat16)
    x = torch.randn((4, 4), dtype=torch.float32)
    ref_buf = buf.clone()
    ref_out = fn(ref_buf, x)
    out = compiled(buf, x)

    torch.testing.assert_close(out, ref_out)
    torch.testing.assert_close(buf, ref_buf)
    assert stats["rewritten"] == [1]
    assert torch.ops.aten.slice_scatter.default not in stats["after"][0]


def test_reinplace_preserves_read_before_write_and_intervening_read():
    """Reading ``buf`` before mutation stays exact."""

    def fn(buf, x):
        old_view = buf[: x.shape[0]]
        old_sum = old_view + 10.0
        y = x * 3.0
        buf[: x.shape[0]].copy_(y)
        return old_sum + y

    compiled, stats = _compile_with_pass(fn)
    buf = torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4)
    x = torch.randn((6, 4))
    ref_buf = buf.clone()
    ref_out = fn(ref_buf, x)
    out = compiled(buf, x)

    torch.testing.assert_close(out, ref_out)
    torch.testing.assert_close(buf, ref_buf)
    assert stats["rewritten"] == [1]
    assert torch.ops.aten.slice_scatter.default not in stats["after"][0]


@pytest.mark.parametrize(
    ("name", "view_builder", "dst_range", "src_range"),
    [
        (
            "slice",
            lambda g, d: g.call_function(torch.ops.aten.slice.Tensor, (d, 0, 1, 5, 1)),
            (0, 4),
            (1, 5),
        ),
        (
            "split",
            lambda g, d: g.call_function(
                operator.getitem, (g.call_function(torch.ops.aten.split.Tensor, (d, 4, 0)), 0)
            ),
            (2, 6),
            (0, 4),
        ),
        (
            "chunk",
            lambda g, d: g.call_function(
                operator.getitem, (g.call_function(torch.ops.aten.chunk.default, (d, 2, 0)), 0)
            ),
            (2, 7),
            (0, 5),
        ),
        (
            "unsafe_view_pos",
            lambda g, d: g.call_function(
                torch.ops.aten._unsafe_view.default,
                (g.call_function(torch.ops.aten.slice.Tensor, (d, 0, 1, 5, 1)), [4, 2]),
            ),
            (0, 4),
            (1, 5),
        ),
        (
            "unsafe_view_kw",
            lambda g, d: g.call_function(
                torch.ops.aten._unsafe_view.default,
                (),
                {"self": g.call_function(torch.ops.aten.slice.Tensor, (d, 0, 1, 5, 1)), "size": [4, 2]},
            ),
            (0, 4),
            (1, 5),
        ),
        (
            "unsafe_split",
            lambda g, d: g.call_function(
                operator.getitem, (g.call_function(torch.ops.aten.unsafe_split.Tensor, (d, 4, 0)), 0)
            ),
            (2, 6),
            (0, 4),
        ),
        (
            "unsafe_chunk",
            lambda g, d: g.call_function(
                operator.getitem, (g.call_function(torch.ops.aten.unsafe_chunk.default, (d, 2, 0)), 0)
            ),
            (2, 7),
            (0, 5),
        ),
        (
            "broadcast_tensors",
            lambda g, d: g.call_function(
                operator.getitem,
                (
                    g.call_function(
                        torch.ops.aten.broadcast_tensors.default,
                        ([g.call_function(torch.ops.aten.slice.Tensor, (d, 0, 1, 5, 1))],),
                    ),
                    0,
                ),
            ),
            (0, 4),
            (1, 5),
        ),
    ],
)
def test_reinplace_self_alias_views_preserve_copy_buffer(name, view_builder, dst_range, src_range):
    """All aliasing views keep ``aten.copy`` strictly via alias-edge tracing (not missing meta)."""
    for view_meta_mode in ("distinct", "aliased"):
        gm, dst, view_node = _build_copy_wrapped_view_graph(
            view_builder,
            dst_slice_range=dst_range,
            view_meta_mode=view_meta_mode,
        )
        # Explicitly assert alias tracing resolves directly to dst (so removing any
        # container or unannotated aliasing rule immediately fails this test).
        assert _collect_storage_roots(view_node) == {dst}, (name, view_meta_mode)
        assert reinplace_slice_scatter_epilogue(gm) == 1, (name, view_meta_mode)
        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        assert torch.ops.aten.slice_scatter.default not in targets, (name, view_meta_mode)
        assert torch.ops.aten.copy.default in targets, (name, view_meta_mode)

        buf = torch.arange(10 * 2, dtype=torch.float32).reshape(10, 2)
        expected = buf.clone()
        expected[dst_range[0] : dst_range[1]] = buf[src_range[0] : src_range[1]].clone()
        gm(buf)
        torch.testing.assert_close(buf, expected)


def test_reinplace_direct_unbind_self_alias_rejected():
    """Direct container-returning ``unbind`` feeding ``slice_scatter`` is rejected via alias tracing."""
    mode = FakeTensorMode()
    graph = fx.Graph()
    dst = graph.placeholder("dst")
    dst.meta["val"] = _fresh_fake((10, 2), mode=mode)
    rows = graph.call_function(torch.ops.aten.unbind.int, (dst, 0))
    rows.meta["val"] = _fresh_fake((10, 2), mode=mode)
    row0 = graph.call_function(operator.getitem, (rows, 0))
    row0.meta["val"] = _fresh_fake((2,), mode=mode)
    row0_2d = graph.call_function(torch.ops.aten.unsqueeze.default, (row0, 0))
    # Distinct fresh storage metadata proves rejection comes from unbind alias tracing,
    # not StorageWeakRef sharing or missing container metadata.
    row0_2d.meta["val"] = _fresh_fake((1, 2), mode=mode)
    assert _collect_storage_roots(row0_2d) == {dst}
    ss = graph.call_function(torch.ops.aten.slice_scatter.default, (dst, row0_2d, 0, 0, 1, 1))
    graph.call_function(torch.ops.aten.copy_.default, (dst, ss))
    graph.output(())
    assert reinplace_slice_scatter_epilogue(fx.GraphModule({}, graph)) == 0


def test_reinplace_runtime_contiguity_and_shape_guards_catch_invalid_replay():
    """Rewritten graph enforces runtime contiguity and direct-source exact shape after DCE."""
    # 1) 2D graph compiled with contiguous dst (4, 8) and direct fresh source (4, 8) -> slice [:4]
    gm2 = _build_fresh_scatter_graph(dst_val=_fresh_fake((4, 8)), x_shape=(4, 8), scatter_end=4)
    assert reinplace_slice_scatter_epilogue(gm2) == 1
    gm2.graph.eliminate_dead_code()
    gm2.recompile()
    assert any(n.target is torch.ops.aten._assert_scalar.default for n in gm2.graph.nodes)
    assert any(n.target is torch.ops.vllm_ascend.check_slice_scatter_reinplace_safe.default for n in gm2.graph.nodes)

    x4 = torch.ones((4, 8))
    contig_buf = torch.zeros((4, 8))
    gm2(contig_buf, x4)
    torch.testing.assert_close(contig_buf, torch.full((4, 8), 2.0))

    # Runtime direct-source shape mismatch (1, 8) into (4, 8) slice must fail fast without broadcasting or mutating dst
    untouched = torch.zeros((4, 8))
    with pytest.raises(RuntimeError, match="matching slice shape"):
        gm2(untouched, torch.ones((1, 8)))
    torch.testing.assert_close(untouched, torch.zeros((4, 8)))

    # Empty destination slice (0, 8) with singleton source (1, 8) must also fail fast
    gm_empty = _build_fresh_scatter_graph(dst_val=_fresh_fake((4, 8)), x_shape=(0, 8), scatter_end=0)
    assert reinplace_slice_scatter_epilogue(gm_empty) == 1
    gm_empty.graph.eliminate_dead_code()
    gm_empty.recompile()
    gm_empty(torch.zeros((4, 8)), torch.ones((0, 8)))
    with pytest.raises(RuntimeError, match="matching slice shape"):
        gm_empty(torch.zeros((4, 8)), torch.ones((1, 8)))

    # By contrast, an eliminated aten.copy(dst[:4], real_src) path preserves aten.copy's broadcast semantics
    mode = FakeTensorMode()
    g_bcast_ok = fx.Graph()
    bdst = g_bcast_ok.placeholder("dst")
    bx = g_bcast_ok.placeholder("x")
    bdst.meta["val"] = _fresh_fake((4, 2), mode=mode)
    bx.meta["val"] = _fresh_fake((4, 2), mode=mode)
    bsrc = g_bcast_ok.call_function(torch.ops.aten.add.Tensor, (bx, 1.0))
    bsrc.meta["val"] = _fresh_fake((4, 2), mode=mode)
    bslice = g_bcast_ok.call_function(torch.ops.aten.slice.Tensor, (bdst, 0, 0, 4, 1))
    with mode:
        bslice.meta["val"] = bdst.meta["val"][0:4]
    bcopied = g_bcast_ok.call_function(torch.ops.aten.copy.default, (bslice, bsrc))
    bcopied.meta["val"] = _fresh_fake((4, 2), mode=mode)
    bss = g_bcast_ok.call_function(torch.ops.aten.slice_scatter.default, (bdst, bcopied, 0, 0, 4, 1))
    g_bcast_ok.call_function(torch.ops.aten.copy_.default, (bdst, bss))
    g_bcast_ok.output(())
    gm_bcast_ok = fx.GraphModule({}, g_bcast_ok)
    assert reinplace_slice_scatter_epilogue(gm_bcast_ok) == 1
    assert not any(n.target is torch.ops.aten.copy.default for n in gm_bcast_ok.graph.nodes)
    bcast_dst = torch.zeros((4, 2))
    gm_bcast_ok(bcast_dst, torch.full((1, 2), 5.0))
    torch.testing.assert_close(bcast_dst, torch.full((4, 2), 6.0))

    # Size-1 leading dim with stride (0, 1) is contiguous and allowed
    gm_s1 = _build_fresh_scatter_graph(dst_val=_fresh_fake((4, 8)), x_shape=(1, 8), scatter_end=1)
    assert reinplace_slice_scatter_epilogue(gm_s1) == 1
    gm_s1.graph.eliminate_dead_code()
    gm_s1.recompile()
    size1_buf = torch.zeros((1, 8)).as_strided((1, 8), (0, 1))
    gm_s1(size1_buf, torch.ones((1, 8)))
    torch.testing.assert_close(size1_buf, torch.full((1, 8), 2.0))

    # Expanded row stride=(0, 1), expanded col stride=(0, 0), and non-contiguous slice must fail fast
    for bad_dst in (
        torch.zeros((1, 8)).expand(4, 8),
        torch.zeros((1, 1)).expand(1, 8),
        torch.zeros((4, 16))[:, :8],
    ):
        with pytest.raises(RuntimeError, match="contiguous dst"):
            gm_s1(bad_dst, torch.ones((1, 8)))

    # 2) 1D graph replayed with 1D expanded stride=(0,) must also fail fast
    gm1 = _build_fresh_scatter_graph(dst_val=_fresh_fake((8,)), x_shape=(1,), scatter_end=1)
    assert reinplace_slice_scatter_epilogue(gm1) == 1
    gm1.graph.eliminate_dead_code()
    gm1.recompile()
    with pytest.raises(RuntimeError, match="contiguous dst"):
        gm1(torch.zeros(1).expand(8), torch.ones(1))


def test_reinplace_runtime_aliased_placeholders_and_individual_guards():
    """Each safety guard rejects its exact target with a matching positive control."""
    # Positive control: distinct fresh storage succeeds
    gm_ok = _build_fresh_scatter_graph(
        dst_val=_fresh_fake((8, 2)),
        x_shape=(4, 2),
        scatter_end=4,
        extra_placeholder=("other", _fresh_fake((4, 2))),
    )
    assert reinplace_slice_scatter_epilogue(gm_ok) == 1

    # 1) Runtime-aliased placeholder read between ss and copy_: write stays at copy_ so read stays pre-mutation
    g_order = fx.Graph()
    mode = FakeTensorMode()
    dst = g_order.placeholder("dst")
    other = g_order.placeholder("other")
    x = g_order.placeholder("x")
    dst.meta["val"] = _fresh_fake((8, 2), mode=mode)
    other.meta["val"] = _fresh_fake((4, 2), mode=mode)
    x.meta["val"] = _fresh_fake((4, 2), mode=mode)
    fresh = g_order.call_function(torch.ops.aten.add.Tensor, (x, 0.0))
    fresh.meta["val"] = _fresh_fake((4, 2), mode=mode)
    ss = g_order.call_function(torch.ops.aten.slice_scatter.default, (dst, fresh, 0, 0, 4, 1))
    old = g_order.call_function(torch.ops.aten.clone.default, (other,))
    g_order.call_function(torch.ops.aten.copy_.default, (dst, ss))
    g_order.output((old,))
    gm_order = fx.GraphModule({}, g_order)
    assert reinplace_slice_scatter_epilogue(gm_order) == 1
    buf = torch.zeros((8, 2))
    x_val = torch.full((4, 2), 9.0)
    (out_old,) = gm_order(buf, buf[:4], x_val)
    torch.testing.assert_close(out_old, torch.zeros((4, 2)))
    torch.testing.assert_close(buf[:4], x_val)

    # 2) Direct placeholder ss_src rejected
    g_ph = fx.Graph()
    d2 = g_ph.placeholder("dst")
    s2 = g_ph.placeholder("src_p")
    d2.meta["val"] = _fresh_fake((8, 2), mode=mode)
    s2.meta["val"] = _fresh_fake((4, 2), mode=mode)
    ss2 = g_ph.call_function(torch.ops.aten.slice_scatter.default, (d2, s2, 0, 0, 4, 1))
    g_ph.call_function(torch.ops.aten.copy_.default, (d2, ss2))
    g_ph.output(())
    assert reinplace_slice_scatter_epilogue(fx.GraphModule({}, g_ph)) == 0

    # 3) Missing dst metadata rejected (while fresh_val is valid and distinct)
    assert reinplace_slice_scatter_epilogue(_build_fresh_scatter_graph(dst_val=None)) == 0

    # 4) Missing source metadata fails closed solely via _has_external_storage_root
    #    (copied.meta["val"] has exact matching shape so shape validation passes;
    #     only missing real_src metadata blocks eliding aten.copy)
    g_missing_meta = fx.Graph()
    mdst = g_missing_meta.placeholder("dst")
    mx = g_missing_meta.placeholder("x")
    mdst.meta["val"] = _fresh_fake((8, 2), mode=mode)
    mx.meta["val"] = _fresh_fake((4, 2), mode=mode)
    m_real_src = g_missing_meta.call_function(torch.ops.aten.add.Tensor, (mx, 1.0))
    # Intentionally omit m_real_src.meta["val"] while setting valid copied.meta["val"]
    assert _has_external_storage_root(g_missing_meta, m_real_src) is True
    mslice = g_missing_meta.call_function(torch.ops.aten.slice.Tensor, (mdst, 0, 0, 4, 1))
    with mode:
        mslice.meta["val"] = mdst.meta["val"][0:4]
    mcopied = g_missing_meta.call_function(torch.ops.aten.copy.default, (mslice, m_real_src))
    mcopied.meta["val"] = _fresh_fake((4, 2), mode=mode)
    mss = g_missing_meta.call_function(torch.ops.aten.slice_scatter.default, (mdst, mcopied, 0, 0, 4, 1))
    g_missing_meta.call_function(torch.ops.aten.copy_.default, (mdst, mss))
    g_missing_meta.output(())
    gm_missing_meta = fx.GraphModule({}, g_missing_meta)
    assert reinplace_slice_scatter_epilogue(gm_missing_meta) == 1
    assert any(n.target is torch.ops.aten.copy.default for n in gm_missing_meta.graph.nodes)

    # 5) Expanded dst rejected at compile time (with distinct fresh_val; positive control with contiguous (2, 3) passes)
    with FakeTensorMode():
        fake_expanded = torch.zeros((1, 3), dtype=torch.float32).expand(2, 3)
    assert (
        reinplace_slice_scatter_epilogue(
            _build_fresh_scatter_graph(dst_val=_fresh_fake((2, 3)), x_shape=(1, 3), scatter_end=1)
        )
        == 1
    )
    assert (
        reinplace_slice_scatter_epilogue(
            _build_fresh_scatter_graph(dst_val=fake_expanded, x_shape=(1, 3), scatter_end=1)
        )
        == 0
    )

    # 6) Intervening mutation of another placeholder between ss and copy_ rejected (fresh_val is distinct!)
    gm_intervene = _build_fresh_scatter_graph(
        dst_val=_fresh_fake((8, 2)),
        x_shape=(4, 2),
        scatter_end=4,
        extra_placeholder=("other", _fresh_fake((4, 2))),
        between_ss_copy_fn=lambda g, d, f, o: g.call_function(torch.ops.aten.fill_.Scalar, (o, 7.0)),
    )
    assert reinplace_slice_scatter_epilogue(gm_intervene) == 0

    # 7) Broadcast shape mismatch rejected (fresh_val has distinct storage of shape (1, 2) vs slice (4, 2))
    gm_bcast = _build_fresh_scatter_graph(dst_val=_fresh_fake((8, 2)), x_shape=(1, 2), scatter_end=4)
    assert reinplace_slice_scatter_epilogue(gm_bcast) == 0

    # 8a) Independent pre-copy storage rebinding via aten.set_ on an unrelated fresh tensor
    #     (does NOT mutate dst or write_src, exercising _is_storage_rebinding_op alone)
    def _set_unrelated_before_ss(g, d, _f, o):
        unrelated = g.call_function(torch.ops.aten.add.Tensor, (o, 2.0))
        unrelated.meta["val"] = _fresh_fake((4, 2))
        v = g.call_function(torch.ops.aten.slice.Tensor, (d, 0, 1, 5, 1))
        g.call_function(torch.ops.aten.set_.source_Tensor, (unrelated, v))

    gm_set = _build_fresh_scatter_graph(
        dst_val=_fresh_fake((8, 2)),
        x_shape=(4, 2),
        scatter_end=4,
        extra_placeholder=("other", _fresh_fake((4, 2))),
        before_ss_fn=_set_unrelated_before_ss,
    )
    assert reinplace_slice_scatter_epilogue(gm_set) == 0

    # 8b) Independent pre-copy storage rebinding via aten.resize_ on an unrelated fresh tensor
    def _resize_unrelated_before_ss(g, _d, _f, o):
        unrelated = g.call_function(torch.ops.aten.add.Tensor, (o, 2.0))
        unrelated.meta["val"] = _fresh_fake((4, 2))
        g.call_function(torch.ops.aten.resize_.default, (unrelated, [8, 2]))

    gm_resize = _build_fresh_scatter_graph(
        dst_val=_fresh_fake((8, 2)),
        x_shape=(4, 2),
        scatter_end=4,
        extra_placeholder=("other", _fresh_fake((4, 2))),
        before_ss_fn=_resize_unrelated_before_ss,
    )
    assert reinplace_slice_scatter_epilogue(gm_resize) == 0

    # 8c) Independent pre-scatter in-place mutation of write_src (non-rebinding add_ before ss)
    gm_prescatter_src_mut = _build_fresh_scatter_graph(
        dst_val=_fresh_fake((8, 2)),
        x_shape=(4, 2),
        scatter_end=4,
        before_ss_fn=lambda g, _d, f, _o: g.call_function(torch.ops.aten.add_.Scalar, (f, 1.0)),
    )
    assert reinplace_slice_scatter_epilogue(gm_prescatter_src_mut) == 0

    # 9) Multi-user ss, dst double-mutation, src mutation between ss and copy_, and chained ss all rejected
    assert (
        reinplace_slice_scatter_epilogue(_build_fresh_scatter_graph(dst_val=_fresh_fake((8, 2)), return_ss=True)) == 0
    )
    assert (
        reinplace_slice_scatter_epilogue(
            _build_fresh_scatter_graph(
                dst_val=_fresh_fake((8, 2)),
                between_ss_copy_fn=lambda g, d, f, _o: g.call_function(torch.ops.aten.zero_.default, (d,)),
            )
        )
        == 0
    )
    assert (
        reinplace_slice_scatter_epilogue(
            _build_fresh_scatter_graph(
                dst_val=_fresh_fake((8, 2)),
                between_ss_copy_fn=lambda g, d, f, _o: g.call_function(torch.ops.aten.zero_.default, (f,)),
            )
        )
        == 0
    )

    g_chain = fx.Graph()
    dc = g_chain.placeholder("dst")
    xc = g_chain.placeholder("x")
    dc.meta["val"] = _fresh_fake((8, 2), mode=mode)
    xc.meta["val"] = _fresh_fake((4, 2), mode=mode)
    f1 = g_chain.call_function(torch.ops.aten.add.Tensor, (xc, 1.0))
    f2 = g_chain.call_function(torch.ops.aten.add.Tensor, (xc, 2.0))
    f1.meta["val"] = _fresh_fake((4, 2), mode=mode)
    f2.meta["val"] = _fresh_fake((4, 2), mode=mode)
    ss_a = g_chain.call_function(torch.ops.aten.slice_scatter.default, (dc, f1, 0, 0, 4, 1))
    ss_b = g_chain.call_function(torch.ops.aten.slice_scatter.default, (ss_a, f2, 0, 4, 8, 1))
    g_chain.call_function(torch.ops.aten.copy_.default, (dc, ss_b))
    g_chain.output(())
    assert reinplace_slice_scatter_epilogue(fx.GraphModule({}, g_chain)) == 0


def test_reinplace_ignores_opaque_script_object_placeholders():
    """``FakeScriptObject`` placeholders (e.g. vLLM custom-op handles) do not pollute alias sets."""
    from torch._library.fake_class_registry import FakeScriptObject

    mode = FakeTensorMode()
    opaque_val = FakeScriptObject.__new__(FakeScriptObject)
    graph = fx.Graph()
    opaque = graph.placeholder("opaque_handle")
    dst = graph.placeholder("dst")
    x = graph.placeholder("x")
    opaque.meta["val"] = opaque_val
    dst.meta["val"] = _fresh_fake((8, 2), mode=mode)
    x.meta["val"] = _fresh_fake((4, 2), mode=mode)
    graph.call_function(lambda h, t: t, (opaque, x))
    fresh = graph.call_function(torch.ops.aten.add.Tensor, (x, 1.0))
    fresh.meta["val"] = _fresh_fake((4, 2), mode=mode)
    ss = graph.call_function(torch.ops.aten.slice_scatter.default, (dst, fresh, 0, 0, 4, 1))
    graph.call_function(torch.ops.aten.copy_.default, (dst, ss))
    graph.output((fresh,))
    gm = fx.GraphModule({}, graph)

    assert reinplace_slice_scatter_epilogue(gm) == 1
    assert not any(n.target is torch.ops.aten.slice_scatter.default for n in gm.graph.nodes)


def test_reinplace_cross_buffer_sibling_view_safety():
    """When ``buf1`` copies ``buf2`` and ``buf2`` is also mutated, both stay exact."""

    def fn(buf1, buf2, x):
        n = x.shape[0]
        buf1[:n].copy_(buf2[:n])
        buf2[:n].copy_(x + 1.0)
        return x + 1.0

    compiled, stats = _compile_with_pass(fn)
    buf1 = torch.zeros((16, 4))
    buf2 = torch.full((16, 4), 9.0)
    x = torch.full((5, 4), 2.0)
    ref1, ref2 = buf1.clone(), buf2.clone()
    fn(ref1, ref2, x)
    compiled(buf1, buf2, x)
    torch.testing.assert_close(buf1, ref1)
    torch.testing.assert_close(buf2, ref2)
    assert stats["rewritten"] == [1]


def test_post_pass_wrapper_npugraph_ex_pipeline_and_compiler_interface_wiring():
    """Verify ``_configure_backend``, ``compile_factors``, mutation bookkeeping, DCE, and code reload."""
    from tests.ut.compilation.test_compiler_interface import _configure_backend
    from vllm_ascend.compilation.compiler_interface import AscendCompiler

    # 1) _configure_backend wires post_grad_custom_post_pass when supported on config
    config_with_hook = SimpleNamespace(post_grad_custom_post_pass=None)
    captured: dict = {}
    ascend_cfg = SimpleNamespace(enable_static_kernel=False, enable_super_kernel=False)
    vllm_cfg = SimpleNamespace()
    _configure_backend(config_with_hook, ascend_cfg, vllm_cfg, lambda _, p: captured.update(p["options"]))
    assert captured["post_grad_custom_post_pass"] is reinplace_slice_scatter_post_pass

    # Config without post_grad_custom_post_pass attribute omits the option cleanly
    captured_legacy: dict = {}
    _configure_backend(SimpleNamespace(), ascend_cfg, vllm_cfg, lambda _, p: captured_legacy.update(p["options"]))
    assert "post_grad_custom_post_pass" not in captured_legacy

    # 2) compile_factors includes reinplace_slice_scatter to invalidate stale AOT caches
    compiler = AscendCompiler()
    fake_ascend_cfg = SimpleNamespace(
        ascend_compilation_config=SimpleNamespace(
            enable_npugraph_ex=True,
            enable_static_kernel=False,
            enable_super_kernel=False,
        )
    )
    with (
        patch("vllm_ascend.compilation.compiler_interface.get_ascend_config", return_value=fake_ascend_cfg),
        patch("vllm_ascend.compilation.compiler_interface.torch_npu", SimpleNamespace(__version__="2.9.0")),
    ):
        factors = compiler.compile_factors(vllm_cfg)
    assert factors["reinplace_slice_scatter"] == 2

    # 3) Exercise TorchAir npugraph_ex converter & cache-reload semantics faithfully:
    #    - _NpuGraphConverter ValuePack wrapping with exact _is_binary_operator allowlist
    #      (catches builtin operator.le/eq/or_/and_ failing on ValuePack!)
    #    - AclConcreteGraph.parse_node + eliminate_dead_code
    #    - SerializableGraphModule _pretty_print_target -> _get_target_function round-trip
    #    - _codegen_fx_forward spliced body executed with ONLY import torch + closure vars
    from torch._dynamo.guards import _get_closure_vars
    from torch._dynamo.trace_rules import is_builtin_callable

    _BINARY_OPS = (
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.floordiv,
        operator.pow,
        math.floor,
        operator.mod,
        math.ceil,
        operator.neg,
    )

    class _ValuePack:
        def __init__(self, meta, npu):
            self.meta = meta
            self.npu = npu

    class _StrictNpuGraphConverter(Interpreter):
        def _unpack(self, obj, attr):
            if isinstance(obj, _ValuePack):
                return getattr(obj, attr)
            if isinstance(obj, tuple):
                return tuple(self._unpack(v, attr) for v in obj)
            if isinstance(obj, list):
                return [self._unpack(v, attr) for v in obj]
            if isinstance(obj, dict):
                return {k: self._unpack(v, attr) for k, v in obj.items()}
            return obj

        def placeholder(self, target, args, kwargs):
            val = super().placeholder(target, args, kwargs)
            return _ValuePack(val, val)

        def call_function(self, target, args, kwargs):
            if is_builtin_callable(target) and target not in _BINARY_OPS:
                # Mirror npugraph_ex._NpuGraphConverter._wrap: do NOT unpack ValuePack
                return super().call_function(target, args, kwargs)
            meta_out = super().call_function(target, self._unpack(args, "meta"), self._unpack(kwargs, "meta"))
            npu_out = target(*self._unpack(args, "npu"), **self._unpack(kwargs, "npu"))
            return _ValuePack(meta_out, npu_out)

    mode = FakeTensorMode()
    gm = _build_fresh_scatter_graph(dst_val=_fresh_fake((8, 2), mode=mode), x_shape=(2, 2), scatter_end=2)
    mutated_before = [
        n.args[0].name
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.ops.aten.copy_.default and isinstance(n.args[0], fx.Node)
    ]
    assert mutated_before == ["dst"]

    assert reinplace_slice_scatter_post_pass(gm, None, None) is gm
    with mode:
        f_dst = torch.empty((8, 2), dtype=torch.float32)
        f_x = torch.empty((2, 2), dtype=torch.float32)
        _StrictNpuGraphConverter(gm).run(f_dst, f_x)

    # Also verify real dynamic SymInt slice graphs pass _StrictNpuGraphConverter without ValuePack
    # TypeError using the actual AOTAutograd FakeTensor/SymInt example_inputs (exact npugraph_ex flow).
    def _dyn_fn(b, inp):
        y = inp * 2.0 + 1.0
        b[: inp.shape[0]].copy_(y)
        return y

    dyn_converted: list[int] = []

    def _dyn_fw_compiler(dyn_gm: fx.GraphModule, example_inputs):
        assert reinplace_slice_scatter_post_pass(dyn_gm, example_inputs, None) is dyn_gm
        assert not any(n.target is torch.ops.aten.slice_scatter.default for n in dyn_gm.graph.nodes)
        assert any(
            n.target is torch.ops.vllm_ascend.check_slice_scatter_reinplace_safe.default for n in dyn_gm.graph.nodes
        )
        assert any(n.target is torch.ops.aten._assert_scalar.default for n in dyn_gm.graph.nodes)
        assert any(isinstance(d, torch.SymInt) for t in example_inputs if isinstance(t, torch.Tensor) for d in t.shape)
        _StrictNpuGraphConverter(dyn_gm).run(*example_inputs)
        dyn_gm.graph.eliminate_dead_code()
        dyn_gm.recompile()
        dyn_converted.append(1)
        return dyn_gm

    dyn_compiled = torch.compile(
        _dyn_fn,
        backend=aot_autograd(fw_compiler=_dyn_fw_compiler, keep_inference_input_mutations=True),
        dynamic=True,
    )
    dyn_buf = torch.zeros((16, 5))
    dyn_inp = torch.ones((4, 5))
    dyn_out = dyn_compiled(dyn_buf, dyn_inp)
    assert dyn_converted == [1]
    torch.testing.assert_close(dyn_out, torch.full((4, 5), 3.0))
    torch.testing.assert_close(dyn_buf[:4], torch.full((4, 5), 3.0))
    torch.testing.assert_close(dyn_buf[4:], torch.zeros((12, 5)))

    gm.graph.eliminate_dead_code()
    gm.recompile()
    assert not any(n.target is torch.ops.aten.slice_scatter.default for n in gm.graph.nodes)
    assert any(n.target is torch.ops.aten._assert_scalar.default for n in gm.graph.nodes)

    # Mirror SerializableGraphModule._get_target_function for every call_function node
    for node in gm.graph.nodes:
        if node.op == "call_function":
            fqn = node._pretty_print_target(node.target)
            parts = fqn.split(".")
            resolved = importlib.import_module(parts[0])
            for attr in parts[1:]:
                resolved = getattr(resolved, attr)
            assert resolved is node.target, fqn

    # Mirror AclConcreteGraph._codegen_fx_forward + codegen() reload in an environment
    # where slice_scatter_reinplace is already registered (via compiler_interface) and
    # only import torch + Dynamo closure vars are in scope (NO import operator).
    header_marker = "def forward(self"
    header_idx = gm.code.find(header_marker)
    assert header_idx >= 0
    body_start = gm.code.find(":\n", header_idx)
    assert body_start >= 0
    spliced_lines = ["def forward(*args):", "    dst, x = args"]
    spliced_lines.extend(gm.code[body_start + 2 :].splitlines())
    ns: dict = {"torch": torch}
    ns.update(_get_closure_vars())
    exec("\n".join(spliced_lines), ns)  # noqa: S102
    reloaded_forward = ns["forward"]
    buf = torch.zeros((8, 2))
    x = torch.full((2, 2), 3.0)
    reloaded_forward(buf, x)
    torch.testing.assert_close(buf[:2], torch.full((2, 2), 4.0))
    torch.testing.assert_close(buf[2:], torch.zeros((6, 2)))
    with pytest.raises(RuntimeError, match="contiguous dst"):
        reloaded_forward(torch.zeros((1, 2)).expand(8, 2), x)
    with pytest.raises(RuntimeError, match="matching slice shape"):
        reloaded_forward(torch.zeros((8, 2)), torch.full((1, 2), 3.0))
