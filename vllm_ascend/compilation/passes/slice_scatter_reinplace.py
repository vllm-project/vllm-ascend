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
"""Reinplace functionalized ``slice_scatter`` + ``copy_`` buffer-mutation epilogues.

When a ``@support_torch_compile`` forward pass mutates a slice of a preallocated
buffer (for example ``self._mtp_hidden_buffer[:num_tokens].copy_(src)``),
AOTAutograd functionalizes the mutation into::

    slice_pre = aten.slice.Tensor(buf, dim, start, end, step)
    copy_val = aten.copy.default(slice_pre, src)  # optional
    scattered = aten.slice_scatter.default(buf, copy_val, dim, start, end, step)
    epilogue = aten.copy_.default(buf, scattered)

Because ATen has no ``slice_scatter_`` op and ``npugraph_ex`` disables the
generic Inductor reinplace pass (``inplace_pass=False``), this sequence
allocates and copies the entire ``buf`` tensor twice on every graph execution.

This pass safely rewrites eligible epilogues in place at the original ``copy_``
position (preserving execution order, stream scope, and runtime aliasing
semantics)::

    slice_view = aten.slice.Tensor(buf, dim, start, end, step)
    aten.copy_.default(slice_view, write_src)
"""

from __future__ import annotations

import operator
from collections.abc import Iterator
from typing import Any

import torch
import torch.fx as fx
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.multiprocessing.reductions import StorageWeakRef
from vllm.logger import logger

_NON_TENSOR_META_TYPES: tuple[type, ...] = (
    int,
    float,
    bool,
    str,
    torch.SymInt,
    torch.SymFloat,
    torch.SymBool,
    torch.dtype,
    torch.device,
    torch.ScriptObject,
)
try:
    from torch._library.fake_class_registry import FakeScriptObject

    _NON_TENSOR_META_TYPES = (*_NON_TENSOR_META_TYPES, FakeScriptObject)
except ImportError:  # pragma: no cover - older PyTorch builds
    pass

# PyTorch ops whose ATen schema omits return alias annotations even though they
# may return views sharing input storage at runtime.
_UNANNOTATED_ALIASING_OP_PREFIXES: tuple[str, ...] = (
    "aten::_unsafe_view",
    "aten::unsafe_split",
    "aten::unsafe_chunk",
    "aten::broadcast_tensors",
)

# In-place ops that can rebind or resize a tensor's underlying storage after
# initial allocation, invalidating static producer-storage freshness.
_STORAGE_REBINDING_OP_PREFIXES: tuple[str, ...] = (
    "aten::set_",
    "aten::resize_",
    "aten::resize_as_",
)


def _iter_input_nodes(obj: Any) -> Iterator[fx.Node]:
    if isinstance(obj, fx.Node):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_input_nodes(item)
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _iter_input_nodes(value)
    elif isinstance(obj, slice):
        yield from _iter_input_nodes(obj.start)
        yield from _iter_input_nodes(obj.stop)
        yield from _iter_input_nodes(obj.step)


def _is_plain_copy_args(node: fx.Node) -> bool:
    if node.kwargs:
        return False
    if len(node.args) == 2:
        return True
    return len(node.args) == 3 and node.args[2] is False


def _parse_slice_args(
    node: fx.Node,
    *,
    is_scatter: bool,
) -> tuple[fx.Node, fx.Node | None, int, Any, Any, Any] | None:
    """Parse ``aten.slice_scatter.default`` or ``aten.slice.Tensor`` arguments."""
    min_pos = 2 if is_scatter else 1
    if len(node.args) < min_pos or len(node.args) > min_pos + 4:
        return None
    if not set(node.kwargs).issubset({"dim", "start", "end", "step"}):
        return None

    dst = node.args[0]
    if not isinstance(dst, fx.Node):
        return None

    src: fx.Node | None = None
    if is_scatter:
        raw_src = node.args[1]
        if not isinstance(raw_src, fx.Node):
            return None
        src = raw_src

    tail = node.args[min_pos:]
    names = ("dim", "start", "end", "step")
    defaults: list[Any] = [0, None, None, 1]
    for idx, val in enumerate(tail):
        if names[idx] in node.kwargs:
            return None
        defaults[idx] = val
    for idx, name in enumerate(names):
        if name in node.kwargs:
            defaults[idx] = node.kwargs[name]

    dim, start, end, step = defaults
    if isinstance(dim, bool) or not isinstance(dim, int):
        return None
    if isinstance(step, bool):
        return None
    if isinstance(step, int) and step <= 0:
        return None
    return dst, src, dim, start, end, step


def _same_slice_spec(
    spec_a: tuple[int, Any, Any, Any],
    spec_b: tuple[int, Any, Any, Any],
) -> bool:
    dim_a, start_a, end_a, step_a = spec_a
    dim_b, start_b, end_b, step_b = spec_b
    if dim_a != dim_b or step_a != step_b or end_a != end_b:
        return False
    if start_a == start_b:
        return True
    return step_a == 1 and start_a in (None, 0) and start_b in (None, 0)


def _iter_aliasing_input_nodes(node: fx.Node) -> Iterator[fx.Node]:
    """Yield input nodes whose storage may alias ``node``'s output."""
    if node.op in ("placeholder", "get_attr", "output"):
        return
    if node.op == "call_function":
        if node.target is operator.getitem:
            if node.args:
                yield from _iter_input_nodes(node.args[0])
            return
        if isinstance(node.target, torch._ops.OpOverload):
            if node.target.name().startswith(_UNANNOTATED_ALIASING_OP_PREFIXES):
                for inp in _iter_input_nodes((node.args, node.kwargs)):
                    val = inp.meta.get("val")
                    if isinstance(val, _NON_TENSOR_META_TYPES):
                        continue
                    yield inp
                return
            schema = node.target._schema
            if not any(ret.alias_info is not None for ret in schema.returns):
                return
            ret_sets: set[str] = set()
            has_opaque_return_alias = False
            for ret in schema.returns:
                if ret.alias_info is None:
                    continue
                if ret.alias_info.before_set:
                    ret_sets.update(ret.alias_info.before_set)
                else:
                    # Container-returning view ops (e.g. split, unbind, chunk)
                    # expose an empty before_set in Python bindings even though
                    # their returned tensor elements alias input storage.
                    has_opaque_return_alias = True
            for idx, arg_spec in enumerate(schema.arguments):
                if arg_spec.alias_info is None:
                    continue
                if not has_opaque_return_alias and not (arg_spec.alias_info.before_set & ret_sets):
                    continue
                actual = node.args[idx] if idx < len(node.args) else node.kwargs.get(arg_spec.name)
                yield from _iter_input_nodes(actual)
            return
    for inp in _iter_input_nodes((node.args, node.kwargs)):
        val = inp.meta.get("val")
        if isinstance(val, (int, float, bool, torch.SymInt, torch.SymFloat, torch.SymBool)):
            continue
        yield inp


def _get_node_storage(node: fx.Node) -> tuple[bool, Any]:
    """Return ``(known, storage_ref)`` for ``node``'s metadata value.

    ``(True, None)`` indicates a proven non-tensor value (scalars, ``SymInt``,
    ``torch.ScriptObject`` / ``FakeScriptObject`` opaque handles) that cannot
    alias tensor storage. ``(False, None)`` indicates unknown storage identity.
    """
    val = node.meta.get("val")
    if isinstance(val, _NON_TENSOR_META_TYPES):
        return True, None
    if isinstance(val, torch.Tensor):
        if not torch._C._has_storage(val):
            return False, None
        try:
            return True, StorageWeakRef(val.untyped_storage())
        except Exception:
            return False, None
    return False, None


def _collect_storage_roots(target: fx.Node) -> set[fx.Node]:
    """Trace backward through potentially aliasing ops to storage allocation roots."""
    roots: set[fx.Node] = set()
    stack = [target]
    visited: set[fx.Node] = set()
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        aliasing_inputs = list(_iter_aliasing_input_nodes(cur))
        if aliasing_inputs:
            stack.extend(aliasing_inputs)
            continue
        roots.add(cur)
    return roots


def _has_external_storage_root(graph: fx.Graph, target: fx.Node) -> bool:
    """Return True if ``target`` may alias any graph input or module attribute.

    Fails closed when tensor storage metadata is missing on ``target`` or any
    of its traced allocation roots (preventing unannotated view ops with
    missing metadata from appearing fresh).
    """
    roots = _collect_storage_roots(target)
    if any(root.op in ("placeholder", "get_attr") for root in roots):
        return True

    target_storages: set[Any] = set()
    for node in (*roots, target):
        known, sref = _get_node_storage(node)
        if not known or sref is None:
            return True
        target_storages.add(sref)

    for node in graph.nodes:
        if node.op not in ("placeholder", "get_attr"):
            continue
        p_known, p_sref = _get_node_storage(node)
        if p_known and p_sref is None:
            continue
        if not p_known or p_sref in target_storages:
            return True
    return False


def _collect_storage_aliases(graph: fx.Graph, target: fx.Node) -> set[fx.Node]:
    """Collect all nodes in ``graph`` that may share storage with ``target``."""
    roots = _collect_storage_roots(target)

    # Collect known storages of target and its roots; conservatively expand to
    # any node sharing a storage ref (catches unannotated view ops as well as
    # aliased placeholders).
    target_storages: set[Any] = set()
    has_external_root = False
    unknown_external_storage = False
    for node in (*roots, target):
        known, sref = _get_node_storage(node)
        if node.op in ("placeholder", "get_attr"):
            has_external_root = True
            if not known:
                unknown_external_storage = True
        if known and sref is not None:
            target_storages.add(sref)

    if has_external_root:
        for node in graph.nodes:
            if node in roots or node.op not in ("placeholder", "get_attr"):
                continue
            p_known, p_sref = _get_node_storage(node)
            if p_known and p_sref is None:
                continue
            if unknown_external_storage or not p_known or p_sref in target_storages:
                roots.add(node)

    aliases: set[fx.Node] = set(roots)
    for node in graph.nodes:
        if node in aliases:
            continue
        if any(inp in aliases for inp in _iter_aliasing_input_nodes(node)):
            aliases.add(node)
            continue
        if target_storages:
            n_known, n_sref = _get_node_storage(node)
            if n_known and n_sref in target_storages:
                aliases.add(node)
    return aliases


def _node_may_mutate(node: fx.Node, target_aliases: set[fx.Node]) -> bool:
    if node.op in ("placeholder", "get_attr", "output"):
        return False
    if node.op == "call_module":
        return True
    if node.op == "call_function":
        if node.target is operator.getitem:
            return False
        if isinstance(node.target, torch._ops.OpOverload):
            schema = node.target._schema
            if not schema.is_mutable:
                return False
            for idx, arg_spec in enumerate(schema.arguments):
                if arg_spec.alias_info is None or not arg_spec.alias_info.is_write:
                    continue
                actual = node.args[idx] if idx < len(node.args) else node.kwargs.get(arg_spec.name)
                if any(inp in target_aliases for inp in _iter_input_nodes(actual)):
                    return True
            return False
    return any(inp in target_aliases for inp in _iter_input_nodes((node.args, node.kwargs)))


def _node_is_mutable(node: fx.Node) -> bool:
    """Return True if ``node`` may mutate any tensor storage."""
    if node.op in ("placeholder", "get_attr", "output"):
        return False
    if node.op == "call_function":
        if node.target is operator.getitem:
            return False
        if isinstance(node.target, torch._ops.OpOverload):
            return bool(node.target._schema.is_mutable)
    return True


def _shapes_statically_equal(shape_a: Any, shape_b: Any) -> bool:
    if len(shape_a) != len(shape_b):
        return False
    try:
        return all(bool(statically_known_true(a == b)) for a, b in zip(shape_a, shape_b))
    except Exception:
        return False


def _is_storage_rebinding_op(node: fx.Node) -> bool:
    """Return True if ``node`` may rebind or resize tensor storage in place."""
    if node.op in ("placeholder", "get_attr", "output"):
        return False
    if node.op == "call_function":
        if node.target is operator.getitem:
            return False
        if isinstance(node.target, torch._ops.OpOverload):
            return node.target.name().startswith(_STORAGE_REBINDING_OP_PREFIXES)
        return getattr(node.target, "__name__", "") in ("set_", "resize_", "resize_as_")
    return True


@torch.library.custom_op("vllm_ascend::check_slice_scatter_reinplace_safe", mutates_args=())
def _check_slice_scatter_reinplace_safe(
    dst: torch.Tensor,
    slice_view: torch.Tensor,
    write_src: torch.Tensor,
    check_exact_shape: bool,
) -> bool:
    """Validate runtime contiguity and direct-source shape before inplace slice copy.

    Implemented as an ``OpOverload`` (not builtin ``operator.*`` comparisons) so
    ``npugraph_ex._NpuGraphConverter`` unpacks ``ValuePack`` arguments cleanly,
    ``SerializableGraphModule`` serializes it via ``torch.ops``, and cached
    ``AscendCompiler.load()`` artifacts (where ``compiler_interface`` imports
    this module before reload) execute with only ``import torch`` and zero
    device kernels.
    """
    if not dst.is_contiguous():
        return False
    return not check_exact_shape or tuple(write_src.shape) == tuple(slice_view.shape)


@_check_slice_scatter_reinplace_safe.register_fake
def _(
    dst: torch.Tensor,
    slice_view: torch.Tensor,
    write_src: torch.Tensor,
    check_exact_shape: bool,
) -> bool:
    if not _has_no_internal_overlap(dst):
        return False
    return not check_exact_shape or _shapes_statically_equal(write_src.shape, slice_view.shape)


def _emit_runtime_safety_check(
    graph: fx.Graph,
    dst: fx.Node,
    slice_view: fx.Node,
    write_src: fx.Node,
    *,
    check_exact_shape: bool,
) -> None:
    """Emit a DCE-safe, converter-compatible, zero-kernel runtime guard."""
    invariant_ok = graph.call_function(
        torch.ops.vllm_ascend.check_slice_scatter_reinplace_safe.default,
        (dst, slice_view, write_src, check_exact_shape),
    )
    invariant_ok.meta["val"] = True
    graph.call_function(
        torch.ops.aten._assert_scalar.default,
        (
            invariant_ok,
            "reinplace_slice_scatter_epilogue requires contiguous dst tensor and matching slice shape",
        ),
    )


def _has_no_internal_overlap(tensor: torch.Tensor) -> bool:
    """Return True only when ``tensor`` is proven free of internal memory overlap."""
    try:
        return bool(tensor.is_contiguous())
    except Exception:
        return False


def _unwrap_meta_val(value: Any) -> tuple[bool, Any]:
    if isinstance(value, fx.Node):
        val = value.meta.get("val")
        return (val is not None), val
    return True, value


def _compute_slice_meta_val(dst: fx.Node, dim: int, start: Any, end: Any, step: Any) -> Any:
    dst_val = dst.meta.get("val")
    if not isinstance(dst_val, torch.Tensor):
        return None
    ok_start, start_v = _unwrap_meta_val(start)
    ok_end, end_v = _unwrap_meta_val(end)
    ok_step, step_v = _unwrap_meta_val(step)
    if not (ok_start and ok_end and ok_step):
        return None

    fake_mode = getattr(dst_val, "fake_mode", None)
    if fake_mode is not None:
        with fake_mode:
            return torch.ops.aten.slice.Tensor(dst_val, dim, start_v, end_v, step_v)
    return torch.ops.aten.slice.Tensor(dst_val, dim, start_v, end_v, step_v)


def _match_redundant_copy(
    graph: fx.Graph,
    ss_src: fx.Node,
    dst: fx.Node,
    ss_spec: tuple[int, Any, Any, Any],
    dst_aliases: set[fx.Node],
) -> tuple[fx.Node, fx.Node] | None:
    """Detect ``aten.copy.default(aten.slice.Tensor(dst, *ss_spec), real_src)``."""
    if not (
        ss_src.op == "call_function"
        and ss_src.target is torch.ops.aten.copy.default
        and len(ss_src.users) == 1
        and _is_plain_copy_args(ss_src)
    ):
        return None

    slice_pre, real_src = ss_src.args[0], ss_src.args[1]
    if not (isinstance(slice_pre, fx.Node) and isinstance(real_src, fx.Node)):
        return None
    if not (slice_pre.op == "call_function" and slice_pre.target is torch.ops.aten.slice.Tensor):
        return None

    parsed_pre = _parse_slice_args(slice_pre, is_scatter=False)
    if parsed_pre is None:
        return None
    pre_dst, _, pre_dim, pre_start, pre_end, pre_step = parsed_pre
    if pre_dst is not dst or not _same_slice_spec((pre_dim, pre_start, pre_end, pre_step), ss_spec):
        return None
    if real_src in dst_aliases or _has_external_storage_root(graph, real_src):
        return None

    dst_val = dst.meta.get("val")
    src_val = real_src.meta.get("val")
    if isinstance(dst_val, torch.Tensor) and isinstance(src_val, torch.Tensor) and dst_val.device != src_val.device:
        return None
    return real_src, slice_pre


def _try_reinplace_candidate(graph: fx.Graph, copy_node: fx.Node) -> bool:
    if not (
        copy_node.op == "call_function"
        and copy_node.target is torch.ops.aten.copy_.default
        and len(copy_node.users) == 0
        and _is_plain_copy_args(copy_node)
    ):
        return False

    dst, ss = copy_node.args[0], copy_node.args[1]
    if not (isinstance(dst, fx.Node) and isinstance(ss, fx.Node)):
        return False
    if dst.op != "placeholder":
        return False
    dst_val = dst.meta.get("val")
    if not isinstance(dst_val, torch.Tensor) or not _has_no_internal_overlap(dst_val):
        return False
    if not (ss.op == "call_function" and ss.target is torch.ops.aten.slice_scatter.default and len(ss.users) == 1):
        return False

    parsed_ss = _parse_slice_args(ss, is_scatter=True)
    if parsed_ss is None:
        return False
    ss_dst, ss_src, dim, start, end, step = parsed_ss
    if ss_dst is not dst or ss_src is None:
        return False

    dst_aliases = _collect_storage_aliases(graph, dst)
    # Require ss_src to reside in fresh intra-graph storage so it can never
    # overlap dst at runtime even when a cached graph runs without alias guards.
    if ss_src in dst_aliases or _has_external_storage_root(graph, ss_src):
        return False

    nodes_list = list(graph.nodes)
    node_order = {node: idx for idx, node in enumerate(nodes_list)}
    if any(node is not copy_node and _node_may_mutate(node, dst_aliases) for node in nodes_list):
        return False

    pos_ss = node_order[ss]
    pos_copy = node_order[copy_node]
    if pos_ss >= pos_copy:
        return False

    # Reject graphs with pre-copy storage-rebinding ops (e.g. aten.set_/resize_)
    # that could alias a previously fresh tensor onto dst before the scatter.
    before_copy = nodes_list[:pos_copy]
    if any(_is_storage_rebinding_op(node) for node in before_copy):
        return False

    between_ss_copy = nodes_list[pos_ss + 1 : pos_copy]

    # Always emit the replacement slice copy at copy_node's exact position and
    # require no intervening mutable op between ss and copy_node. This guarantees
    # neither ss_src nor any runtime-aliased view of dst can be mutated after ss
    # took its logical snapshot.
    if any(_node_is_mutable(node) for node in between_ss_copy):
        return False

    write_src = ss_src
    dead_copy: fx.Node | None = None
    dead_slice_pre: fx.Node | None = None
    ss_spec = (dim, start, end, step)
    matched_copy = _match_redundant_copy(graph, ss_src, dst, ss_spec, dst_aliases)
    if matched_copy is not None:
        real_src, slice_pre = matched_copy
        pos_copy_val = node_order[ss_src]
        between_copy_anchor = nodes_list[pos_copy_val + 1 : pos_copy]
        if not any(_node_is_mutable(node) for node in between_copy_anchor):
            write_src = real_src
            dead_copy = ss_src
            dead_slice_pre = slice_pre

    # Ensure write_src (and its storage roots/aliases) was never mutated in place
    # between its producer and copy_node (guards against pre-scatter rebinding or
    # aliasing mutations that invalidate compile-time producer metadata).
    write_src_roots = _collect_storage_roots(write_src)
    write_src_aliases = _collect_storage_aliases(graph, write_src)
    if any(node not in write_src_roots and _node_may_mutate(node, write_src_aliases) for node in before_copy):
        return False

    slice_meta_val = dead_slice_pre.meta.get("val") if dead_slice_pre is not None else None
    if slice_meta_val is None:
        slice_meta_val = _compute_slice_meta_val(dst, dim, start, end, step)
    if not isinstance(slice_meta_val, torch.Tensor):
        return False

    # slice_scatter does not broadcast its src argument; verify ss_src matches
    # the target slice shape so replacing it with copy_ never silently broadcasts.
    ss_src_val = ss_src.meta.get("val")
    if not isinstance(ss_src_val, torch.Tensor) or not _shapes_statically_equal(ss_src_val.shape, slice_meta_val.shape):
        return False

    with graph.inserting_before(copy_node):
        slice_view = graph.call_function(torch.ops.aten.slice.Tensor, (dst, dim, start, end, step))
        if slice_meta_val is not None:
            slice_view.meta["val"] = slice_meta_val
        for meta_key in ("stack_trace", "nn_module_stack"):
            if meta_key in ss.meta:
                slice_view.meta[meta_key] = ss.meta[meta_key]

        _emit_runtime_safety_check(
            graph,
            dst,
            slice_view,
            write_src,
            check_exact_shape=dead_copy is None,
        )

        new_copy = graph.call_function(torch.ops.aten.copy_.default, (slice_view, write_src))
        if slice_meta_val is not None:
            new_copy.meta["val"] = slice_meta_val
        for meta_key in ("stack_trace", "nn_module_stack"):
            if meta_key in copy_node.meta:
                new_copy.meta[meta_key] = copy_node.meta[meta_key]

    graph.erase_node(copy_node)
    graph.erase_node(ss)
    if dead_copy is not None and len(dead_copy.users) == 0:
        graph.erase_node(dead_copy)
    if dead_slice_pre is not None and len(dead_slice_pre.users) == 0:
        graph.erase_node(dead_slice_pre)
    return True


def reinplace_slice_scatter_epilogue(gm: fx.GraphModule) -> int:
    """Reinplace eligible ``slice_scatter`` + ``copy_`` buffer-mutation epilogues."""
    graph = gm.graph
    candidates = [
        node for node in list(graph.nodes) if node.op == "call_function" and node.target is torch.ops.aten.copy_.default
    ]
    rewritten = 0
    for copy_node in candidates:
        if copy_node.graph is not graph:
            continue
        if _try_reinplace_candidate(graph, copy_node):
            rewritten += 1

    if rewritten > 0:
        graph.lint()
        gm.recompile()
        logger.debug("reinplace_slice_scatter_epilogue rewrote %d epilogue(s)", rewritten)
    return rewritten


def reinplace_slice_scatter_post_pass(
    gm: fx.GraphModule,
    example_inputs: list[Any] | None = None,
    config: Any = None,
) -> fx.GraphModule:
    """``npugraph_ex`` ``post_grad_custom_post_pass`` entry point."""
    reinplace_slice_scatter_epilogue(gm)
    return gm
