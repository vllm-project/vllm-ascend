#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""NPU-specific encoder ACL graph: params, runtime context, FIA replay updates, and manager."""

from __future__ import annotations

import inspect
from collections.abc import Hashable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
import torch_npu
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.v1.worker.encoder_cudagraph import BudgetGraphMetadata, EncoderCudaGraphManager

from vllm_ascend.utils import weak_ref_tensors

_ENCODER_SUPPORTS_CAPTURE_AXES = (
    "axis_keys" in inspect.signature(EncoderCudaGraphManager._capture_budget_graph).parameters
)
_ENCODER_SUPPORTS_PADDING_LOGIC = hasattr(EncoderCudaGraphManager, "_get_padding_logic")

CaptureAxisKeys = tuple[Hashable, ...]
EncoderGraphKey = tuple[str, int] | tuple[str, int, CaptureAxisKeys]

# ---------------------------------------------------------------------------
# Per–encoder-budget ACL graph bookkeeping (ViT FIA tasks)
# ---------------------------------------------------------------------------


@dataclass
class EncoderGraphParams:
    """FIA graph-task state keyed by encoder path, budget, and optional capture axes."""

    events: dict[EncoderGraphKey, list[torch.npu.ExternalEvent]] = field(default_factory=dict)
    workspaces: dict[EncoderGraphKey, torch.Tensor | None] = field(default_factory=dict)
    handles: dict[EncoderGraphKey, list[Any]] = field(default_factory=dict)
    # Flattened per-forward insertion order (one entry per ViT block invocation).
    attn_params: dict[EncoderGraphKey, list[tuple]] = field(default_factory=dict)
    # Cached (workspace_key, per-block actual_seq_lengths) signature from the last
    # FIA graph-task update so repeated identical grids skip redundant host updates.
    last_fia_signatures: dict[EncoderGraphKey, tuple[Any, ...]] = field(default_factory=dict)


_encoder_graph_params: EncoderGraphParams | None = None


def _graph_key(
    token_budget: int,
    path: str = "default",
    axis_keys: CaptureAxisKeys = (),
) -> EncoderGraphKey:
    return (path, token_budget, axis_keys) if axis_keys else (path, token_budget)


def _ensure_graph_params(key: EncoderGraphKey) -> None:
    params = get_encoder_graph_params()
    if params is None:
        raise RuntimeError("Encoder graph parameters must be initialized before capture.")
    params.events.setdefault(key, [])
    params.workspaces.setdefault(key, None)
    params.handles.setdefault(key, [])
    params.attn_params.setdefault(key, [])


def set_encoder_graph_params(
    path_token_budgets: dict[str, list[int]] | list[int],
) -> None:
    global _encoder_graph_params
    # Accept the old list form for callers outside this module while keeping
    # independent FIA state for every upstream encoder graph path.
    if isinstance(path_token_budgets, list):
        path_token_budgets = {"default": path_token_budgets}
    keys = {
        _graph_key(token_budget, path)
        for path, budgets in path_token_budgets.items()
        for token_budget in budgets
        if token_budget > 0
    }
    _encoder_graph_params = EncoderGraphParams(
        events={key: [] for key in sorted(keys)},
        workspaces={key: None for key in sorted(keys)},
        handles={key: [] for key in sorted(keys)},
        attn_params={key: [] for key in sorted(keys)},
    )


def get_encoder_graph_params() -> EncoderGraphParams | None:
    return _encoder_graph_params


def update_encoder_graph_workspace(
    token_budget: int,
    workspace: torch.Tensor,
    path: str = "default",
    axis_keys: CaptureAxisKeys = (),
) -> None:
    if _encoder_graph_params is None:
        return
    key = _graph_key(token_budget, path, axis_keys)
    _encoder_graph_params.workspaces[key] = workspace
    _encoder_graph_params.last_fia_signatures.pop(key, None)


# ---------------------------------------------------------------------------
# Capture / replay runtime state (thread-local module singleton)
# ---------------------------------------------------------------------------


@dataclass
class EncoderForwardContext:
    """Vision encoder NPUGraph runtime flags and host-side FIA arguments.

    Captured tensors stay on device; FIA ``graph_task_update`` needs Python ``list[int]``
    lengths that are refreshed each replay from encoder metadata buffers on device (see RFC).
    """

    token_budget: int | None = None
    path: str = "default"
    axis_keys: CaptureAxisKeys = ()
    capturing: bool = False
    cu_seqlens_cpu: torch.Tensor | None = None


_context = EncoderForwardContext()


def get_encoder_forward_context() -> EncoderForwardContext:
    return _context


def _reset_encoder_forward_context() -> None:
    """Clear replay-time host length fields."""

    _context.token_budget = None
    _context.path = "default"
    _context.axis_keys = ()
    _context.capturing = False
    _context.cu_seqlens_cpu = None


@contextmanager
def set_encoder_forward_context(
    token_budget: int,
    capturing: bool,
    *,
    path: str = "default",
    axis_keys: CaptureAxisKeys = (),
    cu_seqlens_cpu: torch.Tensor | None = None,
):
    """Enter encoder graph replay (FIA host args): callers must pass lengths each time.

    On exit, replay host fields are **cleared** (not restored). Tensors must not be reused
    across replays without repopulating from the current batch buffers.
    """

    _context.token_budget = token_budget
    _context.path = path
    _context.axis_keys = axis_keys
    _context.capturing = capturing
    _context.cu_seqlens_cpu = cu_seqlens_cpu
    try:
        yield _context
    finally:
        _reset_encoder_forward_context()


# ---------------------------------------------------------------------------
# FIA actual_seq_lengths (cu_seqlens -> list[int])
# ---------------------------------------------------------------------------


def maybe_compute_actual_seq_lengths(
    cu_seqlens: torch.Tensor,
    num_query_tokens: int,
    num_kv_tokens: int,
    *,
    cudagraph_mm_encoder: bool = False,
) -> tuple[list[int], list[int]]:
    """Convert ``cu_seqlens`` to FIA host ``actual_seq_lengths``.

    Drops the leading-zero marker; with ``cudagraph_mm_encoder`` filters endpoints and
    aligns the terminal to ``num_query_tokens``; when Q≠KV, scales Q endpoints by
    ``num_kv_tokens // num_query_tokens`` for the KV list.
    """
    flat = cu_seqlens.detach().cpu().view(-1).tolist()
    actual = flat[1:] if flat else flat

    if not cudagraph_mm_encoder:
        pass
    elif num_query_tokens <= 0:
        actual = [0]
    else:
        filtered: list[int] = []
        for end in actual:
            if end <= 0:
                continue
            if end > num_query_tokens:
                break
            if not filtered or end > filtered[-1]:
                filtered.append(end)

        if not filtered or filtered[-1] != num_query_tokens:
            filtered.append(num_query_tokens)
        actual = filtered

    if num_kv_tokens == num_query_tokens:
        return actual, actual

    assert num_kv_tokens % num_query_tokens == 0
    ratio = num_kv_tokens // num_query_tokens
    return actual, [end * ratio for end in actual]


def update_encoder_graph_params(
    update_stream: torch.npu.Stream,
    token_budget: int,
    path: str = "default",
    axis_keys: CaptureAxisKeys = (),
) -> None:
    """Re-bind fused infer attention host tensors inside the encoder NPUGraph (parallel to LLM path).

    This deliberately bypasses :class:`AttentionBackend` — ViT attention is not registered there — but reuses
    the same ``graph_task_update_{begin,end}`` + ``ExternalEvent`` ordering pattern as
    :meth:`AscendAttentionBackendImpl.update_graph_params`.
    """

    params = get_encoder_graph_params()
    graph_key = _graph_key(token_budget, path, axis_keys)
    if params is None or graph_key not in params.handles:
        return

    handles = params.handles[graph_key]
    events = params.events[graph_key]
    attn_blocks = params.attn_params[graph_key]
    workspace = params.workspaces.get(graph_key)

    if len(handles) != len(events) or len(handles) != len(attn_blocks):
        raise RuntimeError(
            "Encoder graph bookkeeping is inconsistent: "
            f"path={path!r} budget={token_budget} handles={len(handles)} "
            f"events={len(events)} attn_blocks={len(attn_blocks)}"
        )

    cu_seqlens_cpu = get_encoder_forward_context().cu_seqlens_cpu
    if cu_seqlens_cpu is None:
        if handles:
            raise RuntimeError(f"Missing replay cu_seqlens for encoder graph path={path!r} budget={token_budget}")
        return

    actual_seq_lengths_cache: dict[tuple[int, int], tuple[list[int], list[int]]] = {}
    resolved_seq_lengths: list[tuple[list[int], list[int]]] = []
    block_signatures: list[tuple[tuple[int, int], tuple[int, ...], tuple[int, ...]]] = []
    for packed in attn_blocks:
        query, key = packed[0], packed[1]
        shape_key = (query.shape[0], key.shape[0])
        actual_seq_lengths = actual_seq_lengths_cache.get(shape_key)
        if actual_seq_lengths is None:
            actual_seq_lengths = maybe_compute_actual_seq_lengths(
                cu_seqlens_cpu,
                shape_key[0],
                shape_key[1],
                cudagraph_mm_encoder=True,
            )
            actual_seq_lengths_cache[shape_key] = actual_seq_lengths
        resolved_seq_lengths.append(actual_seq_lengths)
        block_signatures.append((shape_key, tuple(actual_seq_lengths[0]), tuple(actual_seq_lengths[1])))

    ws_key = workspace.data_ptr() if isinstance(workspace, torch.Tensor) else id(workspace)
    signature = (ws_key, tuple(block_signatures))
    if handles and params.last_fia_signatures.get(graph_key) == signature:
        with torch.npu.stream(update_stream):
            for event in events:
                event.record(update_stream)
        return

    with torch.npu.stream(update_stream):
        for handle, event, packed, (actual_seq_lengths_q, actual_seq_lengths_kv) in zip(
            handles, events, attn_blocks, resolved_seq_lengths
        ):
            (
                query,
                key,
                value,
                block_table,
                attn_mask,
                block_size,
                num_kv_heads,
                num_heads,
                scale,
                output,
                softmax_lse,
            ) = packed

            torch.npu.graph_task_update_begin(update_stream, handle)
            torch_npu.npu_fused_infer_attention_score.out(
                query=query,
                key=key,
                value=value,
                atten_mask=attn_mask,
                block_table=block_table,
                input_layout="TND",
                block_size=block_size,
                actual_seq_lengths=actual_seq_lengths_q,
                actual_seq_lengths_kv=actual_seq_lengths_kv,
                num_key_value_heads=num_kv_heads,
                num_heads=num_heads,
                scale=scale,
                sparse_mode=0,
                workspace=workspace,
                out=[output, softmax_lse],
            )
            torch.npu.graph_task_update_end(update_stream)
            event.record(update_stream)

    params.last_fia_signatures[graph_key] = signature


# ---------------------------------------------------------------------------
# Encoder NPUGraph manager
# ---------------------------------------------------------------------------
class EncoderAclGraphManager(EncoderCudaGraphManager):
    """Hooks encoder capture/replay into Ascend FIA graph-task infrastructure."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Keep the upstream lifecycle invariant used by EncoderRunner:
        # graph_pool is None until capture has completed/started.
        self.graph_pool = None
        self.update_stream: torch.npu.Stream | None = None

    def capture(self, graph_pool: Any | None = None):
        encoder_graph_pool = graph_pool if graph_pool is not None else current_platform.get_global_graph_pool()
        self.graph_pool = encoder_graph_pool

        set_encoder_graph_params(self.path_token_budgets)
        try:
            super().capture(graph_pool=encoder_graph_pool)
            weak_ref_workspaces()
        except Exception:
            self.clear()
            raise

    def _capture_budget_graph(self, token_budget: int, path: str = "default", axis_keys: CaptureAxisKeys = ()):
        _ensure_graph_params(_graph_key(token_budget, path, axis_keys))

        # Every frame yields at least one token, so a batch that fits the
        # budget has at most token_budget frames.
        max_frames_per_batch = min(self.max_frames_per_batch, token_budget)
        logger.debug(
            "Capturing encoder aclgraph for budget=%d, max_batch_size=%d, max_frames_per_batch=%d",
            token_budget,
            self.max_batch_size,
            max_frames_per_batch,
        )

        capture_args = (
            token_budget,
            self.max_batch_size,
            max_frames_per_batch,
            self.device,
            self.dtype,
            path,
        )
        capture_inputs = self.model.prepare_encoder_cudagraph_capture_inputs(
            *capture_args,
            *((axis_keys,) if _ENCODER_SUPPORTS_CAPTURE_AXES else ()),
        )

        values = capture_inputs.values
        # The base capture loop visits budgets largest-first.
        share_key = (path, axis_keys)
        shared = self._shared_input_buffers.get(share_key)
        if shared is None:
            self._shared_input_buffers[share_key] = values
        else:
            values = self._share_prefix_compatible(values, shared)
            self._shared_input_keys.setdefault(share_key, set()).update(
                key for key, buf in values.items() if buf is not capture_inputs.values[key]
            )

        # Probe eagerly: recording FIA tasks here would pollute the handles
        # belonging to the actual graph capture below.
        with torch.inference_mode():
            output = self.model.encoder_cudagraph_forward(dict(values), path=path)
            shared_out = self._shared_output_buffers.get(share_key)
            if shared_out is None or output.shape[0] > shared_out.shape[0]:
                shared_out = torch.empty_like(output)
                self._shared_output_buffers[share_key] = shared_out
            output_buffer = shared_out[: output.shape[0]]

        graph = torch.npu.NPUGraph()
        with (
            set_encoder_forward_context(token_budget, True, path=path, axis_keys=axis_keys),
            torch.inference_mode(),
            torch.npu.graph(graph, self.graph_pool),
        ):
            output = self.model.encoder_cudagraph_forward(dict(values), path=path)
            output_buffer.copy_(output)

        graph_meta = BudgetGraphMetadata(
            token_budget=token_budget,
            max_batch_size=self.max_batch_size,
            max_frames_per_batch=max_frames_per_batch,
            graph=graph,
            input_buffers=values,
            # Unlike graph-pool intermediates, this allocation lives outside
            # the graph pool and must remain strongly referenced (see #16794).
            output_buffer=output_buffer,
            **({"axis_keys": axis_keys} if _ENCODER_SUPPORTS_CAPTURE_AXES else {}),
        )
        graph_set = self._get_graph_set(path)
        graph_map_key = token_budget if not axis_keys else (token_budget, axis_keys)
        graph_set[graph_map_key] = graph_meta

    def _run_budget_graph(
        self,
        mm_kwargs: dict[str, Any],
        token_budget: int,
        path: str = "default",
        axis_keys: CaptureAxisKeys = (),
    ) -> torch.Tensor | None:
        num_items = len(self._get_item_specs(mm_kwargs))
        graph_set = self._get_graph_set(path)
        graph_map_key = token_budget if not axis_keys else (token_budget, axis_keys)
        if graph_map_key not in graph_set:
            self.graph_misses += num_items
            return None
        graph_meta = graph_set[graph_map_key]

        replay = self.model.prepare_encoder_cudagraph_replay_buffers(
            mm_kwargs,
            self.max_batch_size,
            graph_meta.max_frames_per_batch,
            path,
        )
        # Check replay capacity before copying buffers.
        if any(
            src is not None and src.ndim > 0 and src.shape[0] > buf.shape[0]
            for key, buf in graph_meta.input_buffers.items()
            for src in (replay.values.get(key),)
        ):
            self.graph_misses += num_items
            with torch.inference_mode():
                return self.model.encoder_eager_forward(mm_kwargs, path=path)

        shared_keys = self._shared_input_keys.get((path, axis_keys), ())
        for key, buf in graph_meta.input_buffers.items():
            src = replay.values.get(key)
            if src is None:
                if key in shared_keys:
                    raise RuntimeError(
                        f"Encoder ACL graph buffer {key!r} is shared across token budgets; "
                        "replay must provide its values."
                    )
                continue
            if src.ndim == 0:
                buf.copy_(src)
            else:
                padding_logic = (
                    self._get_padding_logic(self.config, key)
                    if _ENCODER_SUPPORTS_PADDING_LOGIC
                    else self.config.padding_logics.get(key, self._copy_padded_buffer)
                )
                padding_logic(buf, src)

        cu_seqlens = graph_meta.input_buffers.get("cu_seqlens")
        cu_seqlens_cpu = None if cu_seqlens is None else cu_seqlens.cpu()

        update_stream = self.update_stream
        if update_stream is None:
            update_stream = torch.npu.Stream()
            self.update_stream = update_stream

        # Input buffers are populated on the current stream. The side stream
        # that updates FIA graph tasks must not race those copies (or an earlier
        # replay) before the graph is launched.
        update_stream.wait_stream(torch.npu.current_stream())
        graph_meta.graph.replay()

        with set_encoder_forward_context(
            token_budget,
            False,
            path=path,
            axis_keys=axis_keys,
            cu_seqlens_cpu=cu_seqlens_cpu,
        ):
            update_encoder_graph_params(update_stream, token_budget, path=path, axis_keys=axis_keys)

        self.graph_hits += num_items
        return graph_meta.output_buffer

    def clear(self) -> None:
        """Release graph-owned tensors and reset the FIA replay state."""
        global _encoder_graph_params
        super().clear()
        _encoder_graph_params = None
        _reset_encoder_forward_context()
        self.update_stream = None


def weak_ref_workspaces() -> None:
    params = get_encoder_graph_params()
    if params is None:
        return
    for budget, ws in list(params.workspaces.items()):
        if ws is None:
            continue
        params.workspaces[budget] = weak_ref_tensors(ws)
