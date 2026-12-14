# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
"""GDN draft-tree verification, as subclasses of the stock GDN backend.

Relocation of the tree modifications that previously lived inline in
``vllm_ascend/attention/gdn.py`` and ``vllm_ascend/attention/gdn_attn_builder.py``;
both parent files stay byte-identical to ``origin/main``.

* ``AscendGdnTreeAttention`` carries the tree verification forward.  It is a
  code carrier in the patch-graft sense: ``patch_qwen3_5.py`` installs its
  three methods onto the upstream ``QwenGatedDeltaNetAttention`` class after
  the stock grafts, the same mechanism the stock NPU implementation uses.
  Non-tree steps delegate to ``AscendGatedDeltaNetAttention`` via explicit
  base-class calls (zero-argument ``super()`` binds to the instance MRO,
  which does not contain this class in the graft context).
* ``AscendGdnTreeMetadataBuilder`` and ``AscendGdnTreeHostMetadataBuilder``
  build the tree verification metadata (init-state indices, conv windows,
  verify plans, RecoverSSM tables) as real subclasses of the stock builders,
  selected through ``AscendGdnTreeFusedAttentionBackend.get_builder_cls``.
  The host subclass composes ``AscendGdnTreeMetadataBuilder`` before
  ``AscendGDNHostMetadataBuilder`` so ``super().build(...)`` from the host
  build resolves to the tree base build, mirroring the single-class layout
  the tree code had before the relocation.
* Tree fields live on ``GdnTreeSpecDecodeMetadata``; stock
  ``GDNSpecDecodeMetadata`` instances never carry them and the tree forward
  gate reads them through ``getattr`` defaults, so stock metadata keeps the
  linear-chain behaviour.
"""

import os
from copy import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from fla_npu.ops.ascendc import (
    causal_conv1d_fn,
    causal_conv1d_update,
    recurrent_gated_delta_rule,
)
from vllm.config import VllmConfig
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import fused_recurrent_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.l2norm import USE_DEFAULT_FLA_NORM, l2norm_fwd
from vllm.v1.attention.backend import AttentionBackend, CommonAttentionMetadata, AttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

from vllm_ascend.attention.gdn import (
    AscendGatedDeltaNetAttention,
    _flatten_recurrent_state_indices,
    _get_fla_gdn_prefill_op,
    _get_packed_conv_weights,
    _normalize_causal_cache_indices,
    _rearrange_decode_qkv,
    _split_head_first_conv_output,
    _supports_fused_recurrent_gdn,
)
from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionMetadataBuilder,
    AscendGDNFusedAttentionBackend,
    AscendGDNHostMetadataBuilder,
    GDNChunkedPrefillMetadata,
    GDNCausalConv1dMetadata,
    GDNPrefillMetadata,
    GDNSpecCausalConv1dMetadata,
    GDNSpecDecodeMetadata,
    _GDN_CUMSUM_WORKING_SET,
    _build_actual_seq_lengths,
    _build_non_spec_chunked_prefill_metadata,
    _remove_spec_graph_padding_queries,
    _split_gdn_batch,
    _stable_argsort_for_npu,
    _treat_single_token_prefills_with_state_as_decodes,
)
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.gdn_checkpoint import (
    ensure_gdn_checkpoint_workspace,
    run_gdn_checkpoint_prefill,
)
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule
from vllm_ascend.ops.triton.fla.utils import clear_ssm_states
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify
from vllm_ascend.ops.triton.mamba.causal_conv1d import causal_conv1d_update_varlen, extract_last_width
from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states, scatter_ssm_states_
from vllm_ascend.ops.triton.spec_decode.tree.recover_ssm import (
    RECOVERSSM_SNAPSHOT,
    verify_block_v,
    tree_snapshot_branches,
)
from vllm_ascend.ops.triton.spec_decode.tree.visit_order import (
    RECOVERSSM_VISIT_ORDER,
    _tree_visit_order_kernel,
)
from vllm_ascend.utils import get_mamba_cache_mode, vllm_version_is
from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
    TreeRecoverBuffers,
    TreeRecoverTables,
)

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
        SharedGDNTreeMetadata,
        TreeVerifyPlan,
        TreeVerifyPlanBuffers,
    )

# Per-rank GDN state geometries registered at engine init; the builder
# pre-allocates the snapshot pool from it before the first compiled forward.
# (moved from gdn.py)
_TREE_RECOVER_GEOMETRY: set[tuple[int, int, int]] = set()

# Cross-builder dedupe state for the visit-order refresh: (device, slots) ->
# (shared-metadata creation stamp, the order buffer, the branch-index buffer).
# (moved from gdn_attn_builder.py)
_TREE_ORDER_REFRESH_STATE: dict = {}


class _StepOrderStamp:
    """Step-scoped dedupe stamp for builds without a shared tree.

    Mixed prefill+decode steps never get a ``SharedGDNTreeMetadata`` (it
    requires a complete uniform speculative batch), yet every cache group's
    builder still refreshes the same visit order from the same per-step
    parent table.  The per-step model-specific attention metadata carries one
    of these stamps and hands it to every group's ``build()`` via
    ``get_extra_attn_kwargs``, so it is shared across the groups of a step
    and distinct from every integer tree stamp — the first group launches,
    the rest copy its buffers.  It must not be attached to per-group builder
    metadata: ``build_attn_metadata`` replaces the common metadata per
    attention group, so anything stored there is group-local.
    """

    __slots__ = ("seq",)

    def __init__(self) -> None:
        self.seq = self


# Per-step shared spec-split bookkeeping; see _get_shared_spec_setup.
# (moved from gdn_attn_builder.py module level)
_SHARED_SPEC_SETUP: tuple | None = None


def _get_shared_spec_setup(
    query_start_loc_cpu: torch.Tensor,
    num_decode_draft_tokens_cpu: torch.Tensor,
    num_reqs: int,
) -> dict:
    """Host-side speculative-decode split, computed once per step from CPU inputs."""
    global _SHARED_SPEC_SETUP
    qsl_np = query_start_loc_cpu.numpy()
    draft_np = num_decode_draft_tokens_cpu.numpy()
    key = (qsl_np.tobytes(), draft_np.tobytes())
    cached = _SHARED_SPEC_SETUP
    if cached is not None and cached[0] == key:
        return cached[1]
    # Requests that carry at least one draft token take the speculative path.
    # A batch whose active rows all carry zero drafts keeps the plain
    # prefill/decode split (mirrors the previous ge/sum/item semantics).
    mask_np = draft_np >= 0 if np.any(draft_np > 0) else np.zeros(num_reqs, dtype=bool)
    num_spec_decodes = int(mask_np.sum())
    query_lens_np = np.diff(qsl_np)
    non_spec_lens_np = query_lens_np[~mask_np]
    setup = {
        "mask_np": mask_np,
        "num_spec_decodes": num_spec_decodes,
        "num_zero_len": int((non_spec_lens_np == 0).sum()),
        "spec_indices_np": np.nonzero(mask_np)[0].astype(np.int64) if num_spec_decodes else None,
        "non_spec_indices_np": np.nonzero(~mask_np)[0].astype(np.int64) if num_spec_decodes else None,
    }
    _SHARED_SPEC_SETUP = (key, setup)
    return setup


def _tree_conv_width(kv_cache_spec: AttentionSpec, mamba_type, state_columns: int) -> int | None:
    """Short-conv kernel width of a GDN state spec (``None`` when not GDN).

    ``state_columns`` is the number of speculative state columns the conv-state
    shape carries: ``num_speculative_tokens`` while the spec still has the
    linear-chain layout, ``slots`` once ``attn_utils`` widened it to the
    draft-tree width.
    """
    shapes = getattr(kv_cache_spec, "shapes", None)
    if not shapes:
        return None
    # Lazy import: the tree spec-decode package imports this module.
    from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import tree_conv_width

    return tree_conv_width(mamba_type, tuple(shapes[0]), state_columns)


def _pack_tree_rows_to_tokens(
    table: torch.Tensor,
    row_widths: torch.Tensor,
    slots: int,
) -> torch.Tensor:
    """Pack a ``[rows, slots]`` tree table into token-major order.

    The recurrent kernel reads ``ssm_state_indices`` and ``init_state_indices``
    by global token offset (``ssmStateIndicesGm_.GetValue(seq_i)`` in
    ``csrc/attention/recurrent_gated_delta_rule``), while the tree tables are
    indexed as ``[row, node]``. Every row normally verifies the full
    ``1 + budget = slots`` tokens, but the scheduler truncates the draft of a
    request near ``max_model_len`` and the tree search can run out of candidates,
    so the rows have to be laid out back to back: token ``p`` of the step takes
    node ``p - start(row)`` of its row. The result keeps the ``[rows, slots]``
    shape because the op receives ``reshape(-1)``, and only the slots past the
    packed tokens hold ``NULL_BLOCK_ID`` -- the kernel never reaches them.
    """
    rows = table.shape[0]
    widths = row_widths.to(device=table.device, dtype=torch.long).reshape(-1)
    if widths.numel() != rows:
        raise ValueError(f"got {widths.numel()} row widths for {rows} tree rows.")
    starts = torch.cumsum(widths, dim=0) - widths
    ends = starts + widths
    positions = torch.arange(rows * slots, device=table.device)
    token_rows = (positions.unsqueeze(1) >= ends.unsqueeze(0)).sum(dim=1).clamp(max=rows - 1)
    token_cols = (positions - starts[token_rows]).clamp(max=slots - 1)
    packed = table.reshape(-1).index_select(0, token_rows * slots + token_cols)
    packed = packed.masked_fill(positions >= ends[-1], NULL_BLOCK_ID)
    return packed.view(rows, slots)


@dataclass
class GdnTreeSpecDecodeMetadata(GDNSpecDecodeMetadata):
    """Spec-decode metadata carrying the draft-tree layout.

    The stock ``GDNSpecDecodeMetadata`` has no tree fields; the tree builder
    constructs this subclass, and the tree forward reads the fields through
    ``getattr`` defaults so stock instances keep chain behaviour.
    """

    # Draft-tree only: per-token state page the recurrent kernel loads its
    # initial state from, see spec_decode/tree/state_rollback.py. ``None``
    # keeps the linear-chain behaviour of the kernel.
    init_state_indices: torch.Tensor | None = None
    # Draft-tree only: conv tap rows and committed-history source columns.
    conv_window_rows: torch.Tensor | None = None
    conv_prefix_src: torch.Tensor | None = None
    # Draft-tree only: indexed verification over fixed-width token rows.
    verify_plan: "TreeVerifyPlan | None" = None
    # Draft-tree only: opt-in RecoverSSM record-based verification.
    tree_recoverssm: bool = False
    # RecoverSSM: graph-stable per-step tree tables (pages, local parent
    # slots, accepted-cursor root pages, live rows) and the cumulative query
    # offsets consumed by the verify kernel.
    tree_state_pages: torch.Tensor | None = None
    tree_root_state_indices: torch.Tensor | None = None
    tree_parent_slots: torch.Tensor | None = None
    # RecoverSSM: parent-grouped slot visitation order for the verify scan.
    tree_visit_order: torch.Tensor | None = None
    # RecoverSSM: compact branch-point table (slot -> snapshot rank, -1 = none)
    # refreshed by the same visit-order launch; consumed by the verify
    # kernel's branch-snapshot jumps.
    tree_branch_index: torch.Tensor | None = None
    tree_query_start_loc: torch.Tensor | None = None
    tree_row_mask: torch.Tensor | None = None
    # Filled by the GDN forward: per-layer FP32 packed replay records.
    tree_replay_cache: torch.Tensor | None = None
    # Per-layer commit callbacks fired by the model state at commit time.
    tree_recover_committers: list | None = None
    # RecoverSSM: upper bound on request rows (max_num_seqs).  The GDN
    # forward sizes its shared replay cache once to this bound instead of
    # accumulating one FP32 cache per captured row count.
    tree_recover_row_capacity: int = 0


def _verify_gdn_tree_indexed(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float,
    plan: "TreeVerifyPlan",
    num_actual_tokens: int,
) -> torch.Tensor:
    """Verify a draft tree through one whole-tree indexed Triton call.

    The plan supplies node, parent-state and output mappings over fixed-width
    rows. Zero-length graph padding is skipped via ``actual_seq_lengths``.

    The kernel indexes packed q/k/v/g/beta and outputs directly, without
    materializing the padded grid.

    Args:
        query: ``[1, tokens, nk, dk]`` in the packed token order of the step (the
            same for ``key``), ``value`` ``[1, tokens, nv, dv]``, ``g``/``beta``
            ``[1, tokens, nv]``.
        state_indices: ``[rows, slots]`` packed ssm state table of this step,
            used to check that ``plan`` belongs to this step.
        num_actual_tokens: first scratch row in the output after the real tokens.

    Returns:
        ``[tokens, nv, dv]``, in the packed token order of ``query``.
    """
    from vllm_ascend.ops.gdn_tree_triton import npu_recurrent_gated_delta_rule_tree_triton

    if state_indices.shape[0] != plan.rows:
        raise RuntimeError(
            f"the indexed plan was built for {plan.rows} rows but this step has "
            f"{state_indices.shape[0]} speculative rows; the plan has to be "
            "rebuilt on every step."
        )
    tokens = query.shape[1]
    # The padding cells point past the layer's real tokens, so the
    # undefined output of a skipped row can never reach a verified token: the
    # plan is built with ``scratch_base == num_actual_tokens``, so this buffer
    # spans every row its ``out_indices`` names.
    out = torch.empty(
        (num_actual_tokens + plan.rows * plan.slots, *value.shape[2:]),
        dtype=value.dtype,
        device=value.device,
    )
    verify_out = npu_recurrent_gated_delta_rule_tree_triton(
        query=query.squeeze(0),
        key=key.squeeze(0),
        value=value.squeeze(0),
        g=g.squeeze(0),
        beta=beta.squeeze(0),
        state=ssm_state,
        scale=scale,
        actual_seq_lengths=plan.actual_seq_lengths,
        metadata_row_stride=plan.slots,
        ssm_state_indices=plan.state_indices,
        init_state_indices=plan.init_state_indices,
        token_indices=plan.token_indices,
        out_indices=plan.out_indices,
        out=out,
    )
    return verify_out[:tokens]


class AscendGdnTreeAttention(AscendGatedDeltaNetAttention):
    """Tree GDN forward; a code carrier grafted onto the upstream class.

    ``patch_qwen3_5.py`` installs ``get_state_shape``/``get_attn_backend``/
    ``_forward_core`` onto ``QwenGatedDeltaNetAttention`` after the stock
    grafts.  Instances are never of this class, hence the explicit
    base-class calls instead of ``super()``.
    """

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], ...]:
        # Engine-init call: record the per-rank GDN geometry so the metadata
        # builder can pre-size the RecoverSSM snapshot pool.
        _TREE_RECOVER_GEOMETRY.add(
            (self.num_v_heads, self.head_v_dim, self.head_k_dim)
        )
        return AscendGatedDeltaNetAttention.get_state_shape(self)

    def get_attn_backend(self) -> type[AttentionBackend]:
        from vllm_ascend.ascend_config import get_tree_spec_config

        if get_tree_spec_config(getattr(self, "vllm_config", None)) is None:
            # Tree off: stock dispatch (chain RecoverSSM / PCP / fused).
            return AscendGatedDeltaNetAttention.get_attn_backend(self)
        return AscendGdnTreeFusedAttentionBackend

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
    ):
        """
        Core attention computation (called by custom op).
        """
        forward_context = get_forward_context()
        attn_metadata: AttentionMetadata = forward_context.attn_metadata

        if getattr(self, "_ascend_internal_checkpoint_enabled", False):
            ensure_gdn_checkpoint_workspace(self, mixed_qkv)

        if attn_metadata is None:
            # V1 profile run
            return
        head_sharded_pcp = hasattr(getattr(self, "out_proj", None), "pcp_group")
        if head_sharded_pcp and self.prefix not in attn_metadata:
            # MRV2 profiling may omit the recurrent layers from the metadata.
            return

        # Keep the layerwise KV pool hooks inside the custom op body:
        # Dynamo fullgraph tracing must not see their locks and waits.
        wait_for_kv_layer_from_connector(self.prefix)

        assert isinstance(attn_metadata, dict)
        attn_metadata = attn_metadata[self.prefix]
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        has_spec_decode = attn_metadata.num_spec_decodes > 0
        if not has_spec_decode or (
            getattr(attn_metadata.spec_decode_metadata, "verify_plan", None) is None
            and getattr(attn_metadata.spec_decode_metadata, "init_state_indices", None) is None
        ):
            # Tree graft: only tree verification steps run the tree path.
            # Every other step (prefill, plain decode, warmup, no-spec graph
            # replay, chain-spec) executes the stock implementation, so the
            # stock evolution (fuse_recurrent, chunked prefill, chain
            # RecoverSSM) stays authoritative outside tree steps.  The call
            # is explicit (not super()): in the graft context the instance
            # MRO does not contain this class.
            return AscendGatedDeltaNetAttention._forward_core(
                self, mixed_qkv=mixed_qkv, b=b, a=a, core_attn_out=core_attn_out
            )
        spec_token_indx = attn_metadata.spec_token_indx
        non_spec_token_indx = attn_metadata.non_spec_token_indx
        spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # noqa: E501
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        self_kv_cache = self.kv_cache
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        # Select the recurrent backend before splitting QKV so only the native
        # fused API receives strided views; fallback inputs remain contiguous.
        tree_verification = has_spec_decode and (
            attn_metadata.spec_decode_metadata.verify_plan is not None
            or attn_metadata.spec_decode_metadata.init_state_indices is not None
        )
        use_recoverssm = has_spec_decode and not tree_verification and getattr(self, "use_gdn_recoverssm", False)
        use_upstream_recurrent = has_spec_decode and attn_metadata.spec_decode_metadata.use_upstream_recurrent
        recurrent_dt_bias = getattr(self, "_recurrent_dt_bias_fp32", self.dt_bias)
        fuse_recurrent = (
            # The upstream fallback consumes preprocessed gate/beta and Q/K.
            not use_upstream_recurrent
            and not use_recoverssm
            and not tree_verification
            and mixed_qkv.dtype == torch.bfloat16
            and self.head_k_dim == 128
            and self.head_v_dim == 128
            and self.A_log.dtype == torch.float32
            and recurrent_dt_bias is not None
            and recurrent_dt_bias.dtype == torch.float32
            and _supports_fused_recurrent_gdn()
        )

        # 1. Convolution sequence transformation
        conv_weights_T = _get_packed_conv_weights(self)
        if has_spec_decode:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                mixed_qkv_non_spec = None
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
        else:
            mixed_qkv_spec = None
            mixed_qkv_non_spec = mixed_qkv

        checkpoint = attn_metadata.checkpoint
        raw_prefill_qkv = None
        if checkpoint is not None:
            assert mixed_qkv_non_spec is not None
            # Keep the pre-convolution input alive for export; FLA writes a separate output.
            raw_prefill_qkv = mixed_qkv_non_spec[attn_metadata.num_decode_tokens :]

        # FLA's head-first convolution requires one common Q/K/V head width.
        # Other models retain the existing flat-output path.
        conv_head_num = 0
        if self.head_k_dim == self.head_v_dim and self.head_k_dim % 16 == 0:
            conv_head_num = (2 * self.num_k_heads + self.num_v_heads) // self.tp_size

        # 1.1: Process the multi-query part
        if has_spec_decode:
            spec_causal_conv1d_meta = attn_metadata.spec_decode_metadata.spec_causal_conv1d
            spec_query_start_loc_device = spec_causal_conv1d_meta.query_start_loc
            spec_meta = attn_metadata.spec_decode_metadata
            if spec_meta.conv_window_rows is not None:
                # Tree verification needs an independent causal window for every
                # node; the fused update op assumes a single linear sequence.
                assert spec_meta.conv_prefix_src is not None
                from vllm_ascend.ops.triton.spec_decode.tree.tree_conv import tree_causal_conv1d_triton

                mixed_qkv_spec = tree_causal_conv1d_triton(
                    mixed_qkv_spec,
                    conv_weights_T.transpose(0, 1),
                    self_kv_cache[0],
                    spec_causal_conv1d_meta.cache_indices,
                    spec_query_start_loc_device,
                    spec_meta.conv_window_rows[: mixed_qkv_spec.shape[0]],
                    spec_meta.conv_prefix_src,
                    self.conv1d.bias,
                    self.activation,
                )
            else:
                output_spec = torch.empty_like(mixed_qkv_spec)
                conv_update = (
                    causal_conv1d_update_varlen
                    if attn_metadata.spec_decode_metadata.use_upstream_conv
                    else causal_conv1d_update
                )
                output_spec = conv_update(
                    mixed_qkv_spec,
                    self_kv_cache[0],
                    conv_weights_T,
                    bias=self.conv1d.bias,
                    activation="silu" if self.activation else None,
                    conv_state_indices=_normalize_causal_cache_indices(spec_causal_conv1d_meta.cache_indices),
                    num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens,
                    query_start_loc=spec_query_start_loc_device,
                    max_query_len=self.num_spec + 1,
                    null_block_id=0,
                    out=output_spec,
                )
                mixed_qkv_spec = output_spec

        # A head-sharded layer already sees every request in causal order.
        exchange_conv_state = get_pcp_group().world_size > 1 and not head_sharded_pcp
        split_conv = (
            not has_spec_decode
            and attn_metadata.num_prefills > 0
            and attn_metadata.num_decodes > 0
            and not exchange_conv_state
        )
        decode_conv_qkv = None

        # 1.2: Process the remaining part
        if attn_metadata.num_prefills > 0:
            if mixed_qkv_non_spec is not None:
                non_spec_causal_conv1d_meta = attn_metadata.non_spec_prefill_metadata.causal_conv1d
                query_start_loc_opt = non_spec_causal_conv1d_meta.query_start_loc
                cache_indices_opt = non_spec_causal_conv1d_meta.cache_indices
                initial_state_mode_opt = non_spec_causal_conv1d_meta.initial_state_mode
                if exchange_conv_state:
                    non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
                    assert non_spec_query_start_loc is not None
                    non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor
                    width = self.conv_kernel_size
                    state_len = width - 1
                    num_seqs = non_spec_query_start_loc.shape[0] - 1
                    prefill_seq_offset = max(0, num_seqs - attn_metadata.num_prefills)
                    prefill_cache_indices = non_spec_state_indices_tensor[prefill_seq_offset:]
                    mixed_qkv_non_spec_T = mixed_qkv_non_spec.transpose(0, 1)
                    last_width_prefill_x = extract_last_width(
                        mixed_qkv_non_spec_T, non_spec_query_start_loc[prefill_seq_offset:], state_len
                    )
                    pcp_rank = get_pcp_group().rank_in_group
                    all_last_width_prefill_x = get_pcp_group().all_gather(
                        last_width_prefill_x.unsqueeze(0).contiguous(), 0
                    )
                    if pcp_rank > 0 and prefill_cache_indices.shape[0] > 0:
                        self_kv_cache[0][prefill_cache_indices, :state_len, :] = all_last_width_prefill_x[
                            pcp_rank - 1, ...
                        ].transpose(-1, -2)
                    mixed_qkv_non_spec_output = causal_conv1d_fn(
                        mixed_qkv_non_spec,
                        conv_weights_T,
                        self.conv1d.bias,
                        conv_states=self_kv_cache[0],
                        query_start_loc=query_start_loc_opt,
                        cache_indices=_normalize_causal_cache_indices(cache_indices_opt),
                        has_initial_state=initial_state_mode_opt,
                        activation="silu" if self.activation else None,
                        pad_slot_id=PAD_SLOT_ID,
                        null_block_id=0,
                        head_num=conv_head_num,
                    )
                    mixed_qkv_non_spec = mixed_qkv_non_spec_output
                    if prefill_cache_indices.shape[0] > 0:
                        self_kv_cache[0][prefill_cache_indices, :state_len, :] = all_last_width_prefill_x[
                            -1, ...
                        ].transpose(-1, -2)
                else:
                    if split_conv:
                        num_decodes = attn_metadata.num_decodes
                        num_decode_tokens = attn_metadata.num_decode_tokens
                        decode_meta = attn_metadata.non_spec_decode_metadata.causal_conv1d
                        decode_input = mixed_qkv_non_spec[:num_decode_tokens]
                        decode_output = causal_conv1d_update(
                            decode_input,
                            self_kv_cache[0],
                            conv_weights_T,
                            bias=self.conv1d.bias,
                            activation="silu" if self.activation else None,
                            conv_state_indices=_normalize_causal_cache_indices(decode_meta.cache_indices[:num_decodes]),
                            query_start_loc=decode_meta.query_start_loc[: num_decodes + 1],
                            max_query_len=1,
                            null_block_id=0,
                            out=torch.empty_like(decode_input),
                        )
                        decode_conv_qkv = _rearrange_decode_qkv(
                            decode_output,
                            self.key_dim // self.tp_size,
                            self.value_dim // self.tp_size,
                            self.head_k_dim,
                            self.head_v_dim,
                            allow_strided=fuse_recurrent,
                        )
                        mixed_qkv_non_spec = mixed_qkv_non_spec[num_decode_tokens:]
                        prefill_starts = attn_metadata.prefill_query_start_loc
                        if prefill_starts.numel() != query_start_loc_opt.numel() - num_decodes:
                            # Convolution retains rows omitted by the recurrence.
                            query_start_loc_opt = query_start_loc_opt[num_decodes:] - num_decode_tokens
                        else:
                            query_start_loc_opt = prefill_starts
                        cache_indices_opt = cache_indices_opt[num_decodes:]
                        if initial_state_mode_opt is not None:
                            initial_state_mode_opt = initial_state_mode_opt[num_decodes:]
                    mixed_qkv_non_spec_output = causal_conv1d_fn(
                        mixed_qkv_non_spec,
                        conv_weights_T,
                        self.conv1d.bias,
                        conv_states=self_kv_cache[0],
                        query_start_loc=query_start_loc_opt,
                        cache_indices=_normalize_causal_cache_indices(cache_indices_opt),
                        has_initial_state=initial_state_mode_opt,
                        activation="silu" if self.activation else None,
                        pad_slot_id=PAD_SLOT_ID,
                        null_block_id=0,
                        head_num=conv_head_num,
                    )
                    mixed_qkv_non_spec = mixed_qkv_non_spec_output
        elif attn_metadata.num_decodes > 0:
            non_spec_causal_conv1d_meta = attn_metadata.non_spec_decode_metadata.causal_conv1d
            non_spec_query_start_loc_device = non_spec_causal_conv1d_meta.query_start_loc
            output_non_spec = torch.empty_like(mixed_qkv_non_spec)
            output_non_spec = causal_conv1d_update(
                mixed_qkv_non_spec,
                self_kv_cache[0],
                conv_weights_T,
                bias=self.conv1d.bias,
                activation="silu" if self.activation else None,
                conv_state_indices=_normalize_causal_cache_indices(non_spec_causal_conv1d_meta.cache_indices),
                query_start_loc=non_spec_query_start_loc_device,
                max_query_len=1,
                null_block_id=0,
                out=output_non_spec,
            )
            mixed_qkv_non_spec = output_non_spec
        else:
            mixed_qkv_non_spec = None

        tree_qkv_prepared = False
        if mixed_qkv_spec is not None:
            tree_qkv_prepared = (
                attn_metadata.spec_decode_metadata.init_state_indices is not None
                and mixed_qkv_spec.dtype == torch.bfloat16
                and mixed_qkv_spec.device.type == "npu"
                and not USE_DEFAULT_FLA_NORM
            )
            if tree_qkv_prepared:
                from vllm_ascend.ops.triton.mamba.gdn_tree_qkv import prepare_tree_qkv

                query_spec, key_spec, value_spec = prepare_tree_qkv(
                    mixed_qkv_spec,
                    self.key_dim // self.tp_size // self.head_k_dim,
                    self.value_dim // self.tp_size // self.head_v_dim,
                    self.head_k_dim,
                    self.head_v_dim,
                )
            else:
                query_spec, key_spec, value_spec = _rearrange_decode_qkv(
                    mixed_qkv_spec,
                    self.key_dim // self.tp_size,
                    self.value_dim // self.tp_size,
                    self.head_k_dim,
                    self.head_v_dim,
                    allow_strided=fuse_recurrent,
                )
        else:
            query_spec, key_spec, value_spec = None, None, None
        if attn_metadata.num_prefills > 0 and mixed_qkv_non_spec is not None and conv_head_num:
            query_non_spec, key_non_spec, value_non_spec = _split_head_first_conv_output(
                mixed_qkv_non_spec,
                self.num_k_heads // self.tp_size,
                self.num_v_heads // self.tp_size,
            )
        elif attn_metadata.num_prefills == 0 and mixed_qkv_non_spec is not None:
            query_non_spec, key_non_spec, value_non_spec = _rearrange_decode_qkv(
                mixed_qkv_non_spec,
                self.key_dim // self.tp_size,
                self.value_dim // self.tp_size,
                self.head_k_dim,
                self.head_v_dim,
                allow_strided=fuse_recurrent,
            )
        else:
            query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(mixed_qkv_non_spec)

        # 2. Recurrent attention. RecoverSSM keeps its own preprocessing;
        # native recurrent fusion consumes raw projections for decode.
        recurrent_fusion_kwargs = {}
        if fuse_recurrent:
            recurrent_fusion_kwargs = {
                "use_qk_l2norm_in_kernel": True,
                "use_gate_in_kernel": True,
                "use_beta_sigmoid_in_kernel": True,
                "A_log": self.A_log,
                "dt_bias": recurrent_dt_bias,
            }
        has_non_spec_tokens = attn_metadata.num_prefills > 0 or attn_metadata.num_decodes > 0
        is_mixed_batch = has_spec_decode and has_non_spec_tokens

        a_spec = b_spec = None
        g_spec = beta_spec = None
        g_non_spec = beta_non_spec = None

        if use_recoverssm:
            # Verify computes its own gates from the raw projections.
            a_spec, b_spec = a, b
            if is_mixed_batch:
                a_spec = a.index_select(0, spec_token_indx)
                b_spec = b.index_select(0, spec_token_indx)
                g_non_spec, beta_non_spec = DeviceOperator.fused_gdn_gating(
                    self.A_log,
                    a.index_select(0, non_spec_token_indx),
                    b.index_select(0, non_spec_token_indx),
                    self.dt_bias,
                )
        else:
            if fuse_recurrent:
                g, beta = a.unsqueeze(0), b.unsqueeze(0)
            else:
                g, beta = DeviceOperator.fused_gdn_gating(self.A_log, a, b, self.dt_bias)
            if is_mixed_batch:
                g_spec = g.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
                g_non_spec = g.index_select(1, non_spec_token_indx)
                beta_non_spec = beta.index_select(1, non_spec_token_indx)
            elif has_spec_decode:
                g_spec, beta_spec = g, beta
            else:
                g_non_spec, beta_non_spec = g, beta

        split_non_spec = not has_spec_decode and attn_metadata.num_prefills > 0 and attn_metadata.num_decodes > 0
        num_decode_tokens = attn_metadata.num_decode_tokens

        # 2.1: Process the multi-query part
        if tree_verification:
            assert g_spec is not None and beta_spec is not None
            tree_recover_enabled = bool(
                getattr(attn_metadata.spec_decode_metadata, "tree_recoverssm", False)
            )
            if tree_recover_enabled:
                # RecoverSSM consumes the fused gating outputs verbatim; the
                # kernel applies l2norm itself when the fused tree QKV prep
                # has not produced normalized Q/K (same FLA rounding).
                recover_query_spec = query_spec
                recover_key_spec = key_spec
                recover_qk_norm_in_kernel = not tree_qkv_prepared
            if not tree_qkv_prepared:
                query_spec = l2norm_fwd(query_spec)
                key_spec = l2norm_fwd(key_spec)
            actual_seq_lengths = attn_metadata.spec_decode_metadata.actual_seq_lengths
            init_state_indices = attn_metadata.spec_decode_metadata.init_state_indices
            verify_plan = attn_metadata.spec_decode_metadata.verify_plan
            if tree_recover_enabled:
                # Opt-in tree RecoverSSM: verify writes one compact record per
                # node (checkpoint pages stay read-only); commit composes the
                # accepted root-to-leaf path.
                from vllm_ascend.ops.triton.spec_decode.tree.recover_ssm import (
                    get_tree_snapshot_state,
                    tree_recoverssm_verify,
                    tree_snapshot_branches,
                )

                meta = attn_metadata.spec_decode_metadata
                state_pages = meta.tree_state_pages
                parent_slots = meta.tree_parent_slots
                root_pages = meta.tree_root_state_indices
                query_start_loc = meta.tree_query_start_loc
                rows, slots = state_pages.shape
                hv, dv, dk = value_spec.shape[2], value_spec.shape[3], key_spec.shape[3]
                # One graph-stable replay cache shared by every captured row
                # count (FULL graphs bake addresses; a graph captured at ``rows``
                # stays within them).
                capacity = max(
                    rows, int(getattr(meta, "tree_recover_row_capacity", 0) or 0)
                )
                cache = getattr(self, "_tree_recover_replay_cache", None)
                if cache is None or capacity > self._tree_recover_replay_capacity:
                    cache = self._tree_recover_replay_cache = torch.zeros(
                        (capacity, hv, slots, dv + dk + 1),
                        dtype=torch.float32,
                        device=ssm_state.device,
                    )
                    self._tree_recover_replay_capacity = capacity
                replay = cache[:rows]
                # Per-program walk scratch (slot ids along the ancestor
                # chain); the (head, value-tile) dims keep slices private and
                # the capacity follows the replay cache's discipline.
                chain = getattr(self, "_tree_recover_chain_scratch", None)
                if chain is None or capacity > self._tree_recover_chain_capacity:
                    chain = self._tree_recover_chain_scratch = torch.zeros(
                        (
                            capacity,
                            hv,
                            (dv + verify_block_v(dv) - 1) // verify_block_v(dv),
                            slots,
                        ),
                        dtype=torch.int32,
                        device=ssm_state.device,
                    )
                    self._tree_recover_chain_capacity = capacity
                # Snapshot pool shared by layers and capture sizes (geometry-keyed,
                # pre-sized like the replay cache); each launch consumes what it writes.
                snapshots = None
                if RECOVERSSM_SNAPSHOT:
                    snapshots = get_tree_snapshot_state(
                        capacity, hv, dv, dk, ssm_state.device
                    )[:rows]
                # Consume the host-side fused gating exactly like the baseline
                # recurrent paths: FP32 log-decay g and fused sigmoid beta, so
                # the record kernel performs no softplus/sigmoid of its own.
                if g_spec is not None:
                    g_in, beta_in = g_spec, beta_spec
                elif attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                    g_in, beta_in = g, beta
                else:
                    g_in = g.index_select(1, spec_token_indx)
                    beta_in = beta.index_select(1, spec_token_indx)
                core_attn_out_spec = tree_recoverssm_verify(
                    g_in,
                    beta_in,
                    recover_query_spec.squeeze(0),
                    recover_key_spec.squeeze(0),
                    value_spec.squeeze(0),
                    checkpoint_state=ssm_state,
                    replay_cache=replay,
                    query_start_loc=query_start_loc,
                    root_state_indices=root_pages,
                    parent_slots=parent_slots,
                    visit_order=(
                        getattr(meta, "tree_visit_order", None)
                        if RECOVERSSM_VISIT_ORDER
                        else None
                    ),
                    branch_index=(
                        getattr(meta, "tree_branch_index", None)
                        if snapshots is not None
                        else None
                    ),
                    snapshot_state=snapshots,
                    chain_scratch=chain[:rows],
                    scale=key_spec.shape[-1] ** -0.5,
                    use_qk_l2norm_in_kernel=recover_qk_norm_in_kernel,
                ).unsqueeze(0)
                meta.tree_replay_cache = replay
                committers = meta.tree_recover_committers
                if committers is not None:
                    # Register each GDN layer once on its builder-owned list;
                    # the commit coordinator folds every layer's replayed SSM
                    # state into the accepted path with a single launch.
                    registered_list = getattr(self, "_tree_recover_committer_list", None)
                    if registered_list is not committers:
                        committers.append(self)
                        self._tree_recover_committer_list = committers
            elif verify_plan is not None:
                core_attn_out_spec = _verify_gdn_tree_indexed(
                    query_spec,
                    key_spec,
                    value_spec,
                    g_spec,
                    beta_spec,
                    ssm_state,
                    spec_state_indices_tensor,
                    scale=key_spec.shape[-1] ** -0.5,
                    plan=verify_plan,
                    num_actual_tokens=num_actual_tokens,
                ).unsqueeze(0)
            elif init_state_indices is not None:
                from vllm_ascend.ops.gdn_tree_triton import npu_recurrent_gated_delta_rule_tree_triton

                core_attn_out_spec = npu_recurrent_gated_delta_rule_tree_triton(
                    query=query_spec.squeeze(0),
                    key=key_spec.squeeze(0),
                    value=value_spec.squeeze(0),
                    state=ssm_state,
                    g=g_spec.squeeze(0),
                    beta=beta_spec.squeeze(0),
                    scale=key_spec.shape[-1] ** -0.5,
                    actual_seq_lengths=actual_seq_lengths,
                    ssm_state_indices=_flatten_recurrent_state_indices(
                        spec_state_indices_tensor,
                        query_spec.shape[1],
                        spec_causal_conv1d_meta.query_start_loc,
                    ),
                    init_state_indices=init_state_indices.reshape(-1),
                ).unsqueeze(0)
        elif has_spec_decode:
            if use_recoverssm:
                assert a_spec is not None
                assert b_spec is not None
                core_attn_out_spec = gdn_recoverssm_verify(
                    self.A_log,
                    a_spec,
                    b_spec,
                    self.dt_bias,
                    query_spec,
                    key_spec,
                    value_spec,
                    checkpoint_state=ssm_state,
                    replay_cache=self_kv_cache[2],
                    query_start_loc=spec_causal_conv1d_meta.query_start_loc,
                    state_indices=spec_state_indices_tensor[:, 0],
                    spec_query_len=self.num_spec + 1,
                )
            else:
                assert g_spec is not None
                assert beta_spec is not None
                if not fuse_recurrent:
                    query_spec = l2norm_fwd(query_spec)
                    key_spec = l2norm_fwd(key_spec)
                if use_upstream_recurrent:
                    # The native packed-index API bounds accepted_prev by the
                    # current query length. Reuse vLLM's strided state-table API
                    # for adaptive graphs, whose next query may be only one token.
                    core_attn_out_spec, _ = fused_recurrent_gated_delta_rule(
                        q=query_spec,
                        k=key_spec,
                        v=value_spec,
                        g=g_spec,
                        beta=beta_spec,
                        scale=key_spec.shape[-1] ** -0.5,
                        initial_state=ssm_state,
                        inplace_final_state=True,
                        cu_seqlens=spec_causal_conv1d_meta.query_start_loc,
                        ssm_state_indices=spec_state_indices_tensor,
                        num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens,
                    )
                else:
                    actual_seq_lengths = attn_metadata.spec_decode_metadata.actual_seq_lengths
                    core_attn_out_spec = recurrent_gated_delta_rule(
                        query_spec.squeeze(0),
                        key_spec.squeeze(0),
                        value_spec.squeeze(0),
                        ssm_state,
                        g=g_spec.squeeze(0),
                        beta=beta_spec.squeeze(0),
                        scale=key_spec.shape[-1] ** -0.5,
                        actual_seq_lengths=actual_seq_lengths,
                        ssm_state_indices=(
                            spec_state_indices_tensor
                            if attn_metadata.spec_decode_metadata.use_native_2d_state_indices
                            else _flatten_recurrent_state_indices(
                                spec_state_indices_tensor,
                                query_spec.shape[1],
                                spec_causal_conv1d_meta.query_start_loc,
                            )
                        ),
                        num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens.to(torch.int32),
                        **recurrent_fusion_kwargs,
                    ).unsqueeze(0)
        else:
            core_attn_out_spec, last_recurrent_state = None, None

        # 2.2: Process non-spec-decode part in mixed non-spec batches
        if split_non_spec:
            assert g_non_spec is not None
            assert beta_non_spec is not None
            if split_conv:
                assert decode_conv_qkv is not None
                query_decode, key_decode, value_decode = decode_conv_qkv
            else:
                query_decode = query_non_spec[:, :num_decode_tokens]
                key_decode = key_non_spec[:, :num_decode_tokens]
                value_decode = value_non_spec[:, :num_decode_tokens]
            actual_seq_lengths = attn_metadata.non_spec_decode_metadata.actual_seq_lengths
            if not fuse_recurrent:
                query_decode = l2norm_fwd(query_decode.contiguous())
                key_decode = l2norm_fwd(key_decode.contiguous())
            core_attn_out_decode = recurrent_gated_delta_rule(
                query_decode.squeeze(0),
                key_decode.squeeze(0),
                value_decode.squeeze(0),
                ssm_state,
                g=g_non_spec[:, :num_decode_tokens].squeeze(0),
                beta=beta_non_spec[:, :num_decode_tokens].squeeze(0),
                scale=key_decode.shape[-1] ** -0.5,
                actual_seq_lengths=actual_seq_lengths,
                ssm_state_indices=_flatten_recurrent_state_indices(
                    non_spec_state_indices_tensor,
                    num_decode_tokens,
                ),
                **recurrent_fusion_kwargs,
            ).unsqueeze(0)
        else:
            core_attn_out_decode = None

        # 2.3: Process the remaining part
        if attn_metadata.num_prefills > 0:
            prefill_query_start_loc = attn_metadata.prefill_query_start_loc
            prefill_state_indices = attn_metadata.prefill_state_indices
            prefill_has_initial_state = attn_metadata.prefill_has_initial_state
            assert prefill_query_start_loc is not None
            assert prefill_state_indices is not None
            assert prefill_has_initial_state is not None
            assert g_non_spec is not None
            assert beta_non_spec is not None
            if split_non_spec:
                if not split_conv:
                    query_non_spec = query_non_spec[:, num_decode_tokens:]
                    key_non_spec = key_non_spec[:, num_decode_tokens:]
                    value_non_spec = value_non_spec[:, num_decode_tokens:]
                g_non_spec = g_non_spec[:, num_decode_tokens:]
                beta_non_spec = beta_non_spec[:, num_decode_tokens:]

            if fuse_recurrent:
                g_non_spec, beta_non_spec = DeviceOperator.fused_gdn_gating(
                    self.A_log,
                    g_non_spec.squeeze(0).contiguous(),
                    beta_non_spec.squeeze(0).contiguous(),
                    self.dt_bias,
                )

            # Both fused prefill kernels (torch_npu.npu_chunk_gated_delta_rule and
            # fla_npu's chunk_gated_delta_rule_fwd) only support bfloat16 inputs.
            # Gate on the model dtype so fp16 models (e.g. ColQwen3.5) fall back
            # to the Triton pipeline instead of hitting an aclnn dtype error.
            use_checkpoint_prefill = (
                getattr(self, "_ascend_internal_checkpoint_enabled", False) and self._exports_checkpoints
            )
            supports_fused_prefill = (
                query_non_spec.dtype == torch.bfloat16
                and not use_checkpoint_prefill
                and (head_sharded_pcp or get_pcp_group().world_size == 1)
            )
            use_fla_gdn_prefill = supports_fused_prefill and get_current_hardware_profile().supports(
                HardwareCapability.FLA_GDN_PREFILL
            )
            fla_gdn_prefill_op = _get_fla_gdn_prefill_op() if use_fla_gdn_prefill else None
            # The built-in fused operator is NPU-only. Keep CPU/unit-test
            # dispatch on the Triton-compatible path even when its availability
            # probe was cached globally.
            use_fused_chunk = (
                fla_gdn_prefill_op is None
                and supports_fused_prefill
                and query_non_spec.device.type != "cpu"
                and AscendGatedDeltaNetAttention._probe_fused_chunk()
            )
            # Keep the same numerical recurrence on cold requests and
            # cache-hit tails, even when the tail creates no new checkpoint.
            if use_checkpoint_prefill:
                initial_state = gather_ssm_states(ssm_state, prefill_state_indices, prefill_has_initial_state)
                core_attn_out_non_spec, last_recurrent_state = run_gdn_checkpoint_prefill(
                    self,
                    attn_metadata,
                    raw_prefill_qkv,
                    query_non_spec,
                    key_non_spec,
                    value_non_spec,
                    g_non_spec,
                    beta_non_spec,
                    initial_state,
                )
                scatter_ssm_states_(ssm_state, prefill_state_indices, last_recurrent_state.to(ssm_state.dtype))
            elif fla_gdn_prefill_op is not None:
                initial_state = gather_ssm_states(
                    ssm_state,
                    prefill_state_indices,
                    prefill_has_initial_state,
                )
                # The A5 chunk32 kernel applies sigmoid internally: pass raw b,
                # while decode and other prefill routes keep the processed beta.
                # beta = sigmoid(b); dt_bias belongs only to the decay gate
                # g = -exp(A_log) * softplus(a + dt_bias), computed above.
                beta_fla = beta_non_spec
                if get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL_CHUNK32):
                    beta_fla = b.unsqueeze(0)
                    if has_spec_decode:
                        beta_fla = beta_fla.index_select(1, non_spec_token_indx)
                    if split_non_spec:
                        beta_fla = beta_fla[:, num_decode_tokens:]
                (core_attn_out_non_spec, last_recurrent_state) = DeviceOperator.fla_gdn_prefill(
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    g=g_non_spec,
                    beta=beta_fla,
                    initial_state=initial_state,
                    scale=key_non_spec.shape[-1] ** -0.5,
                    prebuilt_meta=attn_metadata.non_spec_prefill_metadata.chunk,
                    fused_fwd=fla_gdn_prefill_op,
                )
                scatter_ssm_states_(
                    ssm_state,
                    prefill_state_indices,
                    last_recurrent_state.to(ssm_state.dtype).contiguous(),
                )
            elif use_fused_chunk:
                # Gather only the selected rows. Generic advanced indexing first
                # materializes the complete cache when ssm_state has a padded
                # batch stride under the hybrid KV-cache manager.
                initial_state = gather_ssm_states(
                    ssm_state,
                    prefill_state_indices,
                    prefill_has_initial_state,
                    output_dtype=torch.bfloat16,
                )
                core_attn_out_non_spec, last_recurrent_state = (
                    AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused(
                        q=query_non_spec,
                        k=key_non_spec,
                        v=value_non_spec,
                        g=g_non_spec,
                        beta=beta_non_spec,
                        initial_state=initial_state,
                        cu_seqlens=prefill_query_start_loc,
                        scale=key_non_spec.shape[-1] ** -0.5,
                    )
                )
                scatter_ssm_states_(
                    ssm_state,
                    prefill_state_indices,
                    last_recurrent_state,
                )
            else:
        # Under the hybrid KV-cache manager the state cache is a full
        # page-table view, so index by page rather than by request.

                padded_state = ssm_state.stride(0) != ssm_state[0].numel()
                if padded_state:
                    initial_state = gather_ssm_states(
                        ssm_state,
                        prefill_state_indices,
                        prefill_has_initial_state,
                    )
                else:
                    initial_state = ssm_state[prefill_state_indices]
                    clear_ssm_states(initial_state, prefill_has_initial_state)
                (core_attn_out_non_spec, last_recurrent_state) = chunk_gated_delta_rule(
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    g=g_non_spec,
                    beta=beta_non_spec,
                    initial_state=initial_state.transpose(-1, -2).contiguous(),
                    output_final_state=True,
                    cu_seqlens=prefill_query_start_loc,
                    prebuilt_meta=attn_metadata.non_spec_prefill_metadata.chunk,
                    head_first=False,
                    use_qk_l2norm_in_kernel=True,
                )
                final_state = last_recurrent_state.transpose(-1, -2).contiguous().to(ssm_state.dtype)
                if padded_state:
                    scatter_ssm_states_(ssm_state, prefill_state_indices, final_state)
                else:
                    ssm_state[prefill_state_indices] = final_state
            if split_non_spec:
                core_attn_out_non_spec = torch.cat(
                    [core_attn_out_decode, core_attn_out_non_spec],
                    dim=1,
                )
        elif attn_metadata.num_decodes > 0:
            actual_seq_lengths = attn_metadata.non_spec_decode_metadata.actual_seq_lengths
            if not fuse_recurrent:
                query_non_spec = l2norm_fwd(query_non_spec)
                key_non_spec = l2norm_fwd(key_non_spec)
            core_attn_out_non_spec = recurrent_gated_delta_rule(
                query_non_spec.squeeze(0),
                key_non_spec.squeeze(0),
                value_non_spec.squeeze(0),
                ssm_state,
                g=g_non_spec.squeeze(0) if g_non_spec is not None else g_non_spec,
                beta=beta_non_spec.squeeze(0) if beta_non_spec is not None else beta_non_spec,
                scale=key_non_spec.shape[-1] ** -0.5,
                actual_seq_lengths=actual_seq_lengths,
                ssm_state_indices=_flatten_recurrent_state_indices(
                    non_spec_state_indices_tensor,
                    num_decode_tokens,
                ),
                **recurrent_fusion_kwargs,
            ).unsqueeze(0)
        else:
            core_attn_out_non_spec, last_recurrent_state = None, None

        # 3. Merge core attention output
        if has_spec_decode and core_attn_out_non_spec is not None:
            merged_out = torch.empty(
                (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),
                dtype=core_attn_out_non_spec.dtype,
                device=core_attn_out_non_spec.device,
            )
            merged_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
            merged_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
            core_attn_out[:num_actual_tokens] = merged_out.squeeze(0)
        elif has_spec_decode:
            core_attn_out[:num_actual_tokens] = core_attn_out_spec.squeeze(0)
        else:
            core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)
        maybe_save_kv_layer_to_connector(self.prefix, [])


class AscendGdnTreeMetadataBuilder(AscendGDNAttentionMetadataBuilder):
    """Stock GDN metadata builder plus the draft-tree machinery."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # The stock __init__ whitelists block-table updates for the two stock
        # builder classes with an exact-type tuple; the tree code used to live
        # inside those classes, so the capability was on for them.  The tree
        # subclasses fail that whitelist, so the stock init skipped both the
        # capability and the state behind it -- recompute it here to restore
        # the old behaviour (checkpoint / PCP conditions unchanged).
        self.supports_update_block_table = (
            not self._ascend_gdn_checkpoints
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
        )
        if self.supports_update_block_table:
            self.mamba_aligned_state_indices: torch.Tensor | None = None
            # Lazy load for MRV2 graph-state updates.
            from vllm_ascend.ops.triton.mamba.graph_state import GDNGraphStateUpdater

            self.graph_state_updater = GDNGraphStateUpdater()
        # Draft-tree state layout, filled in by _resize_spec_buffers_for_tree;
        # ``None`` means the linear MTP chain (default).
        self.spec_tree_slots: int | None = None
        self.spec_init_state_indices: torch.Tensor | None = None
        self.spec_conv_width: int | None = None
        self.spec_conv_window_rows: torch.Tensor | None = None
        self.spec_conv_prefix_src: torch.Tensor | None = None
        # Stable tensors for the indexed Tree verifier under FULL replay.
        self.spec_verify_plan_buffers: TreeVerifyPlanBuffers | None = None
        self._spec_verify_plan_views: TreeVerifyPlan | None = None
        # Opt-in tree RecoverSSM record-based verification path; the baseline
        # MegaTree verify path is untouched when the flag is off.
        from vllm_ascend.ascend_config import gdn_tree_recoverssm_enabled

        self.tree_recover_buffers: TreeRecoverBuffers | None = None
        self.tree_recoverssm = gdn_tree_recoverssm_enabled(vllm_config)
        # Filled with per-layer committer callbacks by the GDN forward pass.
        self.tree_recover_committers: list | None = None
        # Upper bound (exclusive) of rows that may hold True in the row
        # mask; lets the FULL refresh clear stale tails lazily.
        self._tree_row_mask_true_extent = 0
        self._resize_spec_buffers_for_tree(device)

    @classmethod
    def get_varlen_cudagraph_max_query_len(cls, vllm_config: VllmConfig, kv_cache_spec: KVCacheSpec) -> int | None:
        # Only adaptive verification advertises variable-length graph replay.
        # Long fixed queries can share the strided recurrent kernel while
        # retaining uniform graph dispatch.
        spec_config = vllm_config.speculative_config
        if spec_config is None or not spec_config.enable_adaptive_verification:
            return None
        if vllm_version_is("0.34.0"):
            return 1 + spec_config.num_speculative_tokens
        return 1 + vllm_config.num_spec_tokens_for_verification


    def _init_reorder_batch_threshold(
        self,
        reorder_batch_threshold: int | None = 1,
        supports_spec_as_decode: bool = False,
        supports_dcp_with_varlen: bool = False,
    ) -> None:
        super()._init_reorder_batch_threshold(
            reorder_batch_threshold,
            supports_spec_as_decode,
            True,
        )
        if self.reorder_batch_threshold != 1:  # type: ignore
            speculative_config = self.vllm_config.speculative_config
            method = getattr(speculative_config, "method", None)
            num_spec = getattr(speculative_config, "num_speculative_tokens", None)
            if num_spec is not None and method in ("dflash", "dspark"):
                # The target-model verification query always contains the
                # base token plus N speculative tokens. DSpark's
                # sample_from_anchor only makes the draft-model forward use N
                # queries; it must not change target batch reordering.
                if not vllm_version_is("0.34.0"):
                    num_spec = self.vllm_config.num_spec_tokens_for_verification
                self.reorder_batch_threshold = 1 + num_spec


    def _copy_sequence_indices_to_device(
        self,
        spec_sequence_masks_cpu: torch.Tensor,
        num_spec_decodes: int,
        spec_indices_np: np.ndarray | None = None,
        non_spec_indices_np: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_reqs = spec_sequence_masks_cpu.numel()
        num_non_spec_decodes = num_reqs - num_spec_decodes

        spec_indices_cpu = self.spec_sequence_indices_cpu[:num_spec_decodes]
        if spec_indices_np is not None:
            # Shared per-step numpy result (see _get_shared_spec_setup).
            spec_indices_cpu.numpy()[:] = spec_indices_np
        else:
            spec_indices_cpu.copy_(
                torch.nonzero(spec_sequence_masks_cpu, as_tuple=True)[0],
            )
        spec_indices = self.spec_sequence_indices[:num_spec_decodes]
        spec_indices.copy_(spec_indices_cpu, non_blocking=True)

        non_spec_indices_cpu = self.non_spec_sequence_indices_cpu[:num_non_spec_decodes]
        if non_spec_indices_np is not None:
            non_spec_indices_cpu.numpy()[:] = non_spec_indices_np
        else:
            non_spec_indices_cpu.copy_(
                torch.nonzero(~spec_sequence_masks_cpu, as_tuple=True)[0],
            )
        non_spec_indices = self.non_spec_sequence_indices[:num_non_spec_decodes]
        non_spec_indices.copy_(non_spec_indices_cpu, non_blocking=True)

        return spec_indices, non_spec_indices


    def _reset_spec_decode_graph_inputs(self, graph_batch_size: int) -> None:
        """Make a captured speculative branch a no-op for this replay."""
        self.spec_state_indices_tensor[:graph_batch_size].fill_(PAD_SLOT_ID)
        self.spec_query_start_loc[: graph_batch_size + 1].zero_()
        self.num_accepted_tokens[:graph_batch_size].zero_()
        if self.spec_actual_seq_lengths is not None:
            self.spec_actual_seq_lengths[: graph_batch_size + 1].zero_()
        if self.spec_init_state_indices is not None:
            self.spec_init_state_indices[:graph_batch_size].fill_(NULL_BLOCK_ID)
        if self.tree_recover_buffers is not None:
            buffers = self.tree_recover_buffers
            buffers.state_pages[:graph_batch_size].zero_()
            buffers.parent_slots[:graph_batch_size].fill_(-1)
            slots = buffers.visit_order.shape[1]
            buffers.visit_order[:graph_batch_size].copy_(
                torch.arange(slots, dtype=torch.int32, device=buffers.visit_order.device)
            )
            buffers.root_state_indices[:graph_batch_size].zero_()
            buffers.row_mask[:graph_batch_size].zero_()
        if self.spec_verify_plan_buffers is not None:
            self.spec_verify_plan_buffers.zero_lengths()


    def _resize_spec_buffers_for_tree(self, device: torch.device) -> None:
        """Follow the draft-tree state width in the spec-sized buffers.

        ``GDNAttentionMetadataBuilder.__init__`` sizes every spec-sized buffer
        with ``1 + num_speculative_tokens``, the number of queries of a linear
        draft chain, but a draft tree verifies ``1 + budget`` tokens per request
        and caches one state per node. ``MambaSpec`` is widened as needed by
        ``attn_utils.get_kv_cache_spec``. The tensors allocated below mirror the
        upstream constructor and have to stay in sync with it.
        """
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            tree_state_slot_count,
            validate_tree_state_slots,
        )

        slots = tree_state_slot_count(self.vllm_config)
        if slots is None:
            return
        mamba_type = getattr(self.kv_cache_spec, "mamba_type", None)
        if mamba_type is not None:
            validate_tree_state_slots(slots, mamba_type)
        self.spec_tree_slots = slots
        self.spec_init_state_indices = torch.empty(
            (self.decode_cudagraph_max_bs, slots), dtype=torch.int32, device=device
        )
        # ``attn_utils.get_kv_cache_spec`` widens the conv-state shape from the
        # linear-chain ``num_spec`` state columns to the tree's ``slots`` ones as
        # soon as the tree is wider than the chain, so the kernel width has to be
        # recovered with the column count the shape actually carries.
        state_columns = max(self.num_spec, slots)
        conv_width = _tree_conv_width(self.kv_cache_spec, mamba_type, state_columns)
        self.spec_conv_width = conv_width
        if conv_width is not None:
            # Row tables of the tree short conv, indexed by the spec-sized batch
            # and, for the windows, by its tokens; see _build_tree_conv_rows.
            self.spec_conv_window_rows = torch.empty(
                (self.decode_cudagraph_max_bs * slots, conv_width), dtype=torch.int32, device=device
            )
            self.spec_conv_prefix_src = torch.empty(
                (self.decode_cudagraph_max_bs, conv_width - 1), dtype=torch.int32, device=device
            )
        if slots == self.num_spec + 1:
            # The tree is exactly as wide as the draft chain, so the buffers the
            # upstream constructor allocated already carry its width. The verify
            # may still outgrow one op call, hence the chunk buffers first.
            self._allocate_tree_verify_plan_buffers(device, slots)
            self._allocate_tree_recover_buffers(device, slots)
            return

        self.num_spec = slots - 1
        self.decode_cudagraph_max_bs = self.vllm_config.scheduler_config.max_num_seqs * slots
        max_capture_size = self.compilation_config.max_cudagraph_capture_size
        if max_capture_size is not None:
            self.decode_cudagraph_max_bs = min(self.decode_cudagraph_max_bs, max_capture_size)

        max_bs = self.decode_cudagraph_max_bs
        self.spec_state_indices_tensor = torch.empty((max_bs, slots), dtype=torch.int32, device=device)
        self.non_spec_state_indices_tensor = torch.empty((max_bs,), dtype=torch.int32, device=device)
        self.spec_token_indx = torch.empty((max_bs * slots,), dtype=torch.int32, device=device)
        self.non_spec_token_indx = torch.empty((max_bs * slots,), dtype=torch.int32, device=device)
        self.spec_query_start_loc = torch.empty((max_bs + 1,), dtype=torch.int32, device=device)
        self.non_spec_query_start_loc = torch.empty((max_bs + 1,), dtype=torch.int32, device=device)
        self.num_accepted_tokens = torch.empty((max_bs,), dtype=torch.int32, device=device)
        if self.use_spec_decode and self.reorder_batch_threshold != 1:
            # The threshold counts the queries of one verification batch, and a
            # tree verification always runs the root plus every node.
            self.reorder_batch_threshold = slots

        self._allocate_tree_verify_plan_buffers(device, slots)
        self._allocate_tree_recover_buffers(device, slots)


    def _allocate_tree_recover_buffers(self, device: torch.device, slots: int) -> None:
        """Allocate graph-stable RecoverSSM metadata buffers.

        Tree rows are padded to the captured graph batch size.  The actual
        state-page and parent values are copied into the leading rows before
        each replay, while inactive rows retain safe no-op values.
        """
        if not self.tree_recoverssm:
            return

        capacity = max(
            self.decode_cudagraph_max_bs,
            self.vllm_config.scheduler_config.max_num_seqs,
            1,
        )
        self.tree_recover_buffers = TreeRecoverBuffers(
            state_pages=torch.zeros((capacity, slots), dtype=torch.int32, device=device),
            parent_slots=torch.full(
                (capacity, slots), -1, dtype=torch.int32, device=device
            ),
            # Visitation order for the record kernel's slot scan: rows start
            # as the identity permutation; padded/-1 parent rows fold back to
            # identity inside the order kernel.
            visit_order=torch.arange(
                slots, dtype=torch.int32, device=device
            ).repeat(capacity, 1),
            # Scratch for the visit-order kernel: the first_child/next_sibling
            # tables it rebuilds each refresh, one [slots] block each per row.
            visit_scratch=torch.empty(
                (capacity, 2 * slots), dtype=torch.int32, device=device
            ),
            # Compact branch-point table (same launch as the visit order):
            # slot id -> snapshot rank for nodes with >=2 live children, -1
            # otherwise.
            branch_index=torch.full(
                (capacity, slots), -1, dtype=torch.int32, device=device
            ),
            root_state_indices=torch.zeros((capacity,), dtype=torch.int32, device=device),
            row_mask=torch.zeros((capacity,), dtype=torch.bool, device=device),
        )


    def _allocate_tree_verify_plan_buffers(self, device: torch.device, slots: int) -> None:
        """Allocate stable indexed-plan tensors for wide-tree graph replay.

        Graphs retain these addresses while each step updates their values.
        Eager verification can allocate a fresh plan instead.
        """
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            GDN_TREE_DIRECT_VERIFY_MAX_SLOTS,
            allocate_tree_verify_plan_buffers,
        )

        if slots <= GDN_TREE_DIRECT_VERIFY_MAX_SLOTS or not self.use_full_cuda_graph:
            return
        self.spec_verify_plan_buffers = allocate_tree_verify_plan_buffers(slots, self.decode_cudagraph_max_bs, device)


    def _build_tree_verify_plan(
        self,
        row_widths: torch.Tensor,
        state_indices: torch.Tensor,
        init_state_indices: torch.Tensor | None,
        scratch_base: int,
        shared_gdn_tree: "SharedGDNTreeMetadata | None" = None,
    ) -> "TreeVerifyPlan | None":
        """Build the indexed plan for trees above the direct-path threshold.

        ``None`` keeps direct verification for small trees. Wider trees use one
        whole-tree Triton call with token indirection and stable state tables.

        A full graph reads its plan tensors by address, so the live data is
        copied into the builder's stable buffers before replay.
        ``row_widths`` has one entry per op row, i.e. including the padded rows of
        a graph batch (they have length 0 and the kernel skips them).

        Both tables have to be in the packed token-major order of the step
        (``_pack_tree_rows_to_tokens``), where ``table.reshape(-1)[p]`` is token
        ``p`` of the step; the caller only builds a plan when that packing ran.
        """
        if init_state_indices is None or self.spec_tree_slots is None:
            return None
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            GDN_TREE_DIRECT_VERIFY_MAX_SLOTS,
            compute_tree_verify_plan,
        )

        if state_indices.shape[1] <= GDN_TREE_DIRECT_VERIFY_MAX_SLOTS:
            return None
        plan = (
            shared_gdn_tree.bind_plan(state_indices, init_state_indices)
            if shared_gdn_tree is not None
            else compute_tree_verify_plan(row_widths, state_indices, init_state_indices, scratch_base)
        )
        if not self.use_full_cuda_graph:
            return plan
        if self.spec_verify_plan_buffers is None:
            raise RuntimeError("FULL graph replay requires stable buffers for indexed GDN Tree verification.")

        graph_plan = self._spec_verify_plan_views
        if graph_plan is None or (graph_plan.rows, graph_plan.slots) != (plan.rows, plan.slots):
            graph_plan = self.spec_verify_plan_buffers.views(plan.rows, plan.slots)
            self._spec_verify_plan_views = graph_plan
        plan.copy_into(graph_plan)
        return graph_plan


    def _build_tree_init_state_indices(
        self,
        state_indices: torch.Tensor | None,
        num_accepted_tokens: torch.Tensor,
        query_lens_cpu: torch.Tensor,
        spec_sequence_masks_cpu: torch.Tensor,
        tree_parents: torch.Tensor | None,
        tree_num_nodes: torch.Tensor | None,
        spec_sequence_indices: torch.Tensor,
    ) -> torch.Tensor | None:
        """Per-token state page each draft-tree node starts from.

        The result keeps the ``[rows, slots]`` shape but is packed token-major,
        because the recurrent kernel indexes the table by global token offset.
        Returns ``None`` for the linear MTP chain, where the recurrent kernel
        carries the state of the previous token in registers.
        """
        if self.spec_tree_slots is None or state_indices is None:
            return None
        if tree_parents is None or tree_num_nodes is None:
            raise RuntimeError(
                "draft-tree GDN state rollback needs the tree layout; "
                "tree_parents/tree_num_nodes were not passed to build()."
            )
        slots = self.spec_tree_slots
        # A row may verify fewer than ``1 + budget`` tokens: the scheduler
        # truncates the draft of a request near ``max_model_len`` and the tree
        # search can run out of candidates. The tables are packed token-major
        # below, so only the per-row bounds matter here.
        spec_query_lens_cpu = query_lens_cpu[spec_sequence_masks_cpu]
        if bool(((spec_query_lens_cpu < 1) | (spec_query_lens_cpu > slots)).any()):
            raise ValueError(
                "draft-tree GDN state rollback needs 1 <= verified tokens <= "
                f"1 + budget = {slots} per speculative request, got "
                f"{spec_query_lens_cpu.tolist()}."
            )
        # Lazy import: the tree spec-decode package imports this module.
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            compute_tree_init_state_indices,
        )

        init_state_indices = compute_tree_init_state_indices(
            state_indices,
            num_accepted_tokens,
            torch.index_select(tree_parents, 0, spec_sequence_indices),
            torch.index_select(tree_num_nodes, 0, spec_sequence_indices),
        )
        return _pack_tree_rows_to_tokens(init_state_indices, spec_query_lens_cpu, slots)


    def _select_spec_state_indices(
        self,
        block_table_tensor: torch.Tensor,
        spec_sequence_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Select the per-request GDN state pages for speculative rows.

        The chain path keeps its original ``num_spec + 1`` pages.  A tree
        verify owns one page per verified node, so its table must use the
        widened ``1 + budget`` capacity allocated by ``attn_utils``.  Using
        the chain width here silently aliases tree nodes and corrupts the
        recurrent state after the first branch.

        The RecoverSSM record path allocates a small state-block ring instead
        of one block per tree node; see ``_map_state_page_columns``.
        """
        if self.spec_tree_slots is None:
            return torch.index_select(
                block_table_tensor[:, : self.num_spec + 1],
                0,
                spec_sequence_indices,
            )
        selected = torch.index_select(
            block_table_tensor[:, : self.spec_tree_slots],
            0,
            spec_sequence_indices,
        )
        return self._map_state_page_columns(selected)


    def _map_state_page_columns(self, table: torch.Tensor) -> torch.Tensor:
        """Map mamba block-table columns onto the RecoverSSM state ring.

        The record path allocates a small ring of state blocks per request
        (``RECOVERSSM_STATE_RING_BLOCKS`` in ``state_rollback``) while the
        kernels keep the wide ``[rows, slots]`` page-table shape.  Expand the
        row-selected mamba block table back to that shape by repeating the
        ring cyclically: kernel column ``j`` addresses block ``j % ring``.
        The mechanism's page invariants survive the mapping — verify reads
        only the previous commit's destination column (``cursor - 1``) and
        commit writes only this step's destination column, and those are the
        same column one step apart, so a committed state is always reunited
        with its next-step reader.  Column 0 stays block 0, which the tree
        conv kernel reads as the row's whole conv page; the SSM and conv
        caches are separate tensors, so the SSM rotation never disturbs it.
        The baseline path keeps one block per node and returns ``table``
        unchanged.
        """
        if not self.tree_recoverssm or self.spec_tree_slots is None:
            return table
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            RECOVERSSM_STATE_RING_BLOCKS,
        )

        ring = min(RECOVERSSM_STATE_RING_BLOCKS, table.shape[1])
        repeats = -(-self.spec_tree_slots // ring)
        return (
            table[:, :ring].repeat(1, repeats)[:, : self.spec_tree_slots].contiguous()
        )


    def _build_tree_conv_rows(
        self,
        num_accepted_tokens: torch.Tensor,
        tree_parents: torch.Tensor | None,
        tree_num_nodes: torch.Tensor | None,
        spec_sequence_indices: torch.Tensor,
        prev_path_node_ids: torch.Tensor | None = None,
        prev_num_sampled: torch.Tensor | None = None,
        row_widths: torch.Tensor | None = None,
        conv_op_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        """Conv tap table of every draft-tree node and the committed history.

        ``window_rows`` indexes ``cat([committed history, this step's
        activations])`` and ``prefix_src`` names the conv-state columns of the
        history the next step resumes from, both consumed by
        ``tree_causal_conv1d_triton``. ``(None, None)`` keeps the
        sliding-window custom operator of the linear MTP chain.

        ``conv_op_rows`` is the number of speculative rows the conv operator
        will run with, which is the logical batch unless a FULL graph replay
        pads it. The kernel reserves ``conv_op_rows * (width - 1)`` committed
        history rows ahead of the activations, so the table has to be anchored
        on that same count; anchoring it on the logical row count makes every
        tap of a padded replay resolve to the wrong source row.
        """
        if self.spec_tree_slots is None or self.spec_conv_window_rows is None:
            return None, None
        if tree_parents is None or tree_num_nodes is None:
            raise RuntimeError(
                "draft-tree GDN state rollback needs the tree layout; "
                "tree_parents/tree_num_nodes were not passed to build()."
            )
        if prev_path_node_ids is None or prev_num_sampled is None:
            raise RuntimeError(
                "draft-tree GDN short conv needs the accepted path of the previous step; it was not passed to build()."
            )
        rows = num_accepted_tokens.shape[0]
        assert self.spec_conv_width is not None
        # Lazy import: the tree spec-decode package imports this module.
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            compute_tree_conv_rows,
            compute_tree_prefix_source,
        )

        window_rows = compute_tree_conv_rows(
            torch.index_select(tree_parents, 0, spec_sequence_indices),
            torch.index_select(tree_num_nodes, 0, spec_sequence_indices),
            self.spec_conv_width,
            # The committed history comes first, then this step's
            # request-major activations; ``conv_op_rows`` includes the graph
            # padding rows the kernel reserves history for.
            (conv_op_rows if conv_op_rows is not None else rows) * (self.spec_conv_width - 1),
            row_widths=row_widths,
        )
        prefix_src = compute_tree_prefix_source(
            torch.index_select(prev_path_node_ids, 0, spec_sequence_indices),
            torch.index_select(prev_num_sampled, 0, spec_sequence_indices),
            self.spec_conv_width,
        )
        return window_rows, prefix_src


    def _materialize_tree_recover_buffers(
        self,
        tree_state_pages: torch.Tensor | None,
        tree_parent_slots: torch.Tensor | None,
        tree_root_state_indices: torch.Tensor | None,
        tree_row_mask: torch.Tensor | None,
        row_count: int,
        tree: "SharedGDNTreeMetadata | None" = None,
    ) -> TreeRecoverTables | None:
        """Copy dynamic tree metadata into graph-stable tensors.

        ``row_count`` is taken from the final speculative query offsets, so it
        includes graph padding when a full decode graph is being replayed.
        Padded rows use a valid root page and an empty query span, and the row
        mask prevents the commit kernel from touching them.
        """
        if self.tree_recover_buffers is None:
            return None
        if row_count < 0 or row_count > self.tree_recover_buffers.state_pages.shape[0]:
            raise ValueError(
                f"tree metadata rows ({row_count}) exceed graph buffer capacity "
                f"({self.tree_recover_buffers.state_pages.shape[0]})"
            )

        buffers = self.tree_recover_buffers
        buffers.state_pages[:row_count].zero_()
        buffers.parent_slots[:row_count].fill_(-1)
        buffers.root_state_indices[:row_count].zero_()
        buffers.row_mask[:row_count].zero_()

        if tree_state_pages is None:
            # The zeroed prefix cannot hold True; only an older, wider build's
            # rows beyond row_count survive.
            extent = self._tree_row_mask_true_extent
            self._tree_row_mask_true_extent = extent if extent > row_count else 0
            return None
        if (
            tree_parent_slots is None
            or tree_root_state_indices is None
            or tree_row_mask is None
        ):
            raise RuntimeError("RecoverSSM tree metadata must provide all state and row tensors")
        actual_rows = tree_state_pages.shape[0]
        if actual_rows > row_count:
            raise ValueError(
                f"tree metadata rows ({actual_rows}) exceed query rows ({row_count})"
            )
        if (
            tree_state_pages.ndim != 2
            or tree_parent_slots.shape != tree_state_pages.shape
            or tree_root_state_indices.shape != (actual_rows,)
            or tree_row_mask.shape != (actual_rows,)
        ):
            raise ValueError("RecoverSSM tree metadata shapes do not agree")

        buffers.state_pages[:actual_rows].copy_(tree_state_pages, non_blocking=True)
        buffers.parent_slots[:actual_rows].copy_(tree_parent_slots, non_blocking=True)
        buffers.root_state_indices[:actual_rows].copy_(tree_root_state_indices, non_blocking=True)
        buffers.row_mask[:actual_rows].copy_(tree_row_mask, non_blocking=True)
        extent = self._tree_row_mask_true_extent
        self._tree_row_mask_true_extent = max(
            actual_rows, extent if extent > row_count else 0
        )
        # ``tree`` carries the shared metadata's creation stamp: the first
        # group to materialize launches the order kernel, later groups with
        # the same stamp copy its buffer.
        visit_order = self._refresh_tree_visit_order(row_count, tree=tree)
        return TreeRecoverTables(
            state_pages=buffers.state_pages[:row_count],
            parent_slots=buffers.parent_slots[:row_count],
            visit_order=visit_order,
            branch_index=buffers.branch_index[:row_count],
            root_state_indices=buffers.root_state_indices[:row_count],
            row_mask=buffers.row_mask[:row_count],
        )


    def _refresh_tree_visit_order(
        self, row_count: int, tree: "SharedGDNTreeMetadata | None" = None
    ) -> torch.Tensor:
        """Recompute the chain-first (preorder DFS) visitation order in place.

        The record kernel's slot scan pays an ancestor walk whenever the next
        slot's parent is neither the previous slot (register carry) nor the
        cached walk parent.  A preorder DFS maximizes carries — it follows
        parent-child chains to the leaf before moving to the next sibling
        subtree, so the few remaining jumps land on shallow branch points.

        One launch against the graph-stable order/scratch buffers (grid = one
        program per row); the eager launch feeds FULL-graph inputs exactly
        like the parent-table refresh it runs next to.  See
        ``visit_order.py`` for the kernel's construction.
        ``RECOVERSSM_VISIT_ORDER=0`` falls back to plain slot order.
        """
        if not RECOVERSSM_VISIT_ORDER:
            return self.tree_recover_buffers.visit_order[:row_count]
        # Cache groups share one order computation per creation stamp: the
        # first builder launches, the rest copy; stampless (mixed prefill)
        # builds invalidate the entry.
        seq = getattr(tree, "seq", None)
        key = (
            self.tree_recover_buffers.parent_slots.device.index,
            self.tree_recover_buffers.parent_slots.shape[1],
        )
        entry = _TREE_ORDER_REFRESH_STATE.get(key)
        if (
            entry is not None
            and seq is not None
            and entry[0] == seq
            and entry[1] is not self.tree_recover_buffers.visit_order
        ):
            self.tree_recover_buffers.visit_order[:row_count].copy_(entry[1][:row_count])
            self.tree_recover_buffers.branch_index[:row_count].copy_(entry[2][:row_count])
            return self.tree_recover_buffers.visit_order[:row_count]
        parent_slots_buffer = self.tree_recover_buffers.parent_slots
        slots = parent_slots_buffer.shape[1]
        _tree_visit_order_kernel[(row_count,)](
            parent_slots_buffer,
            self.tree_recover_buffers.visit_order,
            self.tree_recover_buffers.branch_index,
            self.tree_recover_buffers.visit_scratch,
            parent_slots_buffer.stride(0),
            self.tree_recover_buffers.visit_order.stride(0),
            self.tree_recover_buffers.branch_index.stride(0),
            self.tree_recover_buffers.visit_scratch.stride(0),
            tree_snapshot_branches(),
            S=slots,
            BS=1 << max(0, (slots - 1).bit_length()),
            num_warps=1,
        )
        if seq is not None:
            _TREE_ORDER_REFRESH_STATE[key] = (
                seq,
                self.tree_recover_buffers.visit_order,
                self.tree_recover_buffers.branch_index,
            )
        else:
            _TREE_ORDER_REFRESH_STATE.pop(key, None)
        return self.tree_recover_buffers.visit_order[:row_count]


    def _attach_non_spec_prefill_metadata(
        self,
        attn_metadata: GDNAttentionMetadata,
        chunk_metadata: GDNChunkedPrefillMetadata | None,
        non_spec_cache_indices: torch.Tensor | None,
    ) -> GDNAttentionMetadata:
        attn_metadata.non_spec_prefill_metadata = None
        if not self._USE_COMMON_KERNEL_METADATA or attn_metadata.num_prefills <= 0:
            return attn_metadata

        if attn_metadata.non_spec_query_start_loc is None:
            raise RuntimeError("Expected attn_metadata.non_spec_query_start_loc for Ascend GDN non-spec prefill path.")
        if attn_metadata.prefill_query_start_loc is None:
            raise RuntimeError("Expected attn_metadata.prefill_query_start_loc for Ascend GDN non-spec prefill path.")
        if chunk_metadata is None:
            raise RuntimeError("Expected chunk metadata for Ascend GDN non-spec prefill path.")

        initial_state_mode = attn_metadata.has_initial_state
        if non_spec_cache_indices is None:
            raise RuntimeError("Expected non_spec_cache_indices for Ascend GDN prefill conv1d path.")
        prefill_num_rows = attn_metadata.non_spec_query_start_loc.size(0) - 1
        # MRV2 builds complete request metadata for recurrent attention.
        # Fresh requests must ignore reused convolution state on every rank.
        attn_metadata.non_spec_prefill_metadata = GDNPrefillMetadata(
            causal_conv1d=GDNCausalConv1dMetadata(
                query_start_loc=attn_metadata.non_spec_query_start_loc,
                cache_indices=non_spec_cache_indices[:prefill_num_rows],
                initial_state_mode=initial_state_mode,
            ),
            chunk=chunk_metadata,
        )
        return attn_metadata


    def _attach_spec_decode_metadata(
        self,
        attn_metadata: GDNAttentionMetadata,
        actual_seq_lengths: torch.Tensor | None = None,
        cache_indices: torch.Tensor | None = None,
        init_state_indices: torch.Tensor | None = None,
        conv_window_rows: torch.Tensor | None = None,
        conv_prefix_src: torch.Tensor | None = None,
        shared_gdn_tree: "SharedGDNTreeMetadata | None" = None,
        tree_state_pages: torch.Tensor | None = None,
        tree_parent_slots: torch.Tensor | None = None,
        tree_visit_order: torch.Tensor | None = None,
        tree_branch_index: torch.Tensor | None = None,
        tree_root_state_indices: torch.Tensor | None = None,
        tree_row_mask: torch.Tensor | None = None,
    ) -> GDNAttentionMetadata:
        attn_metadata.spec_decode_metadata = None
        if attn_metadata.spec_sequence_masks is None:
            return attn_metadata

        if attn_metadata.spec_query_start_loc is None:
            raise RuntimeError("Expected attn_metadata.spec_query_start_loc for Ascend GDN speculative path.")
        if attn_metadata.spec_state_indices_tensor is None:
            raise RuntimeError("Expected spec_state_indices_tensor for Ascend GDN speculative conv1d path.")
        if attn_metadata.num_accepted_tokens is None:
            raise RuntimeError("Expected num_accepted_tokens for Ascend GDN speculative conv1d path.")

        num_sequences = attn_metadata.num_spec_decodes
        actual_seq_lengths_buffer = None
        if self.use_full_cuda_graph and attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
            num_sequences = attn_metadata.spec_query_start_loc.size(0) - 1
            actual_seq_lengths_buffer = self.spec_actual_seq_lengths
        spec_num_rows = attn_metadata.spec_query_start_loc.size(0) - 1
        if self.tree_recoverssm and num_sequences == 1:
            # BS1 tree replay already has the exact [base, length] shape the
            # recurrent metadata expects. Reuse its graph-stable view instead
            # of issuing one device copy per GDN layer.
            actual_seq_lengths = attn_metadata.spec_query_start_loc[:2]
        elif conv_window_rows is not None and actual_seq_lengths is None:
            actual_seq_lengths = _build_actual_seq_lengths(
                attn_metadata.spec_query_start_loc,
                num_sequences,
                actual_seq_lengths_buffer,
            )
        # The indexed plan reads packed state tables. Tree packing runs when
        # the convolution has tree rows. Padding has query length zero.
        verify_plan = None
        if conv_window_rows is not None:
            verify_plan = self._build_tree_verify_plan(
                actual_seq_lengths[1:],
                attn_metadata.spec_state_indices_tensor[:spec_num_rows],
                None if init_state_indices is None else init_state_indices[:spec_num_rows],
                attn_metadata.num_actual_tokens,
                shared_gdn_tree,
            )

        if tree_state_pages is not None and self.tree_recover_committers is None:
            # One builder-owned callback list: each GDN layer appends its own
            # committer on its first RecoverSSM forward.
            self.tree_recover_committers = []
            if self.tree_recoverssm and not torch.npu.is_current_stream_capturing():
                # Pre-allocate the snapshot pool before the first compiled forward
                # (an fx-compiled first allocation would hold the compiler lock);
                # geometry from the GDN registry, lazy fallback for empty/in-capture.
                from vllm_ascend.ops.triton.spec_decode.tree.recover_ssm import (
                    get_tree_snapshot_state,
                )

                snapshot_capacity = (
                    self.vllm_config.scheduler_config.max_num_seqs
                )
                for hv, dv, dk in tuple(_TREE_RECOVER_GEOMETRY):
                    get_tree_snapshot_state(
                        snapshot_capacity, hv, dv, dk, tree_state_pages.device
                    )
        use_upstream_recurrent = False
        if self._USE_COMMON_KERNEL_METADATA and self.speculative_config:
            if getattr(self.speculative_config, "enable_adaptive_verification", False):
                # Variable query lengths must retain the previous accepted
                # state offset on every supported adaptive backend.
                use_upstream_recurrent = True
            else:
                # Retain the existing hardware-specific numerical workaround.
                fallback_min_query_len = get_current_hardware_profile().gdn_fixed_spec_recurrent_fallback_min_query_len
                use_upstream_recurrent = (
                    fallback_min_query_len is not None and self.num_spec + 1 >= fallback_min_query_len
                )
        # Select the index layout only after the existing recurrent route is
        # decided. Current FLA supports full 2-D checkpoint rows; use the same
        # layout for uniform graph capture and short-query replay.
        use_native_2d_state_indices = bool(
            self._USE_COMMON_KERNEL_METADATA and self.speculative_config and not use_upstream_recurrent
        )
        attn_metadata.spec_decode_metadata = GdnTreeSpecDecodeMetadata(
            use_upstream_recurrent=use_upstream_recurrent,
            use_native_2d_state_indices=use_native_2d_state_indices,
            use_upstream_conv=bool(
                self._USE_COMMON_KERNEL_METADATA
                and self.speculative_config
                and getattr(self.speculative_config, "enable_adaptive_verification", False)
            ),
            spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
                query_start_loc=attn_metadata.spec_query_start_loc,
                cache_indices=(attn_metadata.spec_state_indices_tensor if cache_indices is None else cache_indices)[
                    :spec_num_rows
                ],
                num_accepted_tokens=attn_metadata.num_accepted_tokens[:spec_num_rows],
            ),
            actual_seq_lengths=(
                (
                    actual_seq_lengths[: num_sequences + 1]
                    if actual_seq_lengths is not None
                    else _build_actual_seq_lengths(
                        attn_metadata.spec_query_start_loc,
                        num_sequences,
                        actual_seq_lengths_buffer,
                    )
                )
                if self._USE_COMMON_KERNEL_METADATA and (init_state_indices is not None or not use_upstream_recurrent)
                else None
            ),
            init_state_indices=init_state_indices,
            conv_window_rows=conv_window_rows,
            conv_prefix_src=conv_prefix_src,
            verify_plan=verify_plan,
            tree_recoverssm=bool(tree_state_pages is not None and self.tree_recoverssm),
            tree_state_pages=tree_state_pages,
            tree_root_state_indices=tree_root_state_indices,
            tree_parent_slots=tree_parent_slots,
            tree_visit_order=tree_visit_order,
            tree_branch_index=tree_branch_index,
            tree_query_start_loc=(
                attn_metadata.spec_query_start_loc
                if tree_state_pages is not None and self.tree_recoverssm
                else None
            ),
            tree_row_mask=tree_row_mask,
            tree_replay_cache=None,
            tree_recover_committers=(
                self.tree_recover_committers
                if tree_state_pages is not None
                else None
            ),
            tree_recover_row_capacity=(
                # Request-row bound (NOT the buffer's token-row capacity):
                # tree tables carry one row per scheduled request, and the
                # scheduler never exceeds max_num_seqs of them.
                self.vllm_config.scheduler_config.max_num_seqs
                if tree_state_pages is not None
                else 0
            ),
        )
        return attn_metadata


    def _materialize_cached_spec_decode(self, metadata: GDNAttentionMetadata, graph_request_count: int) -> None:
        """Refresh graph-owned pure decode buffers in one NPU launch."""
        from vllm_ascend.ops.triton.mamba.cached_decode import materialize_cached_gdn_decode

        assert self.spec_actual_seq_lengths is not None
        actual_request_count = metadata.num_spec_decodes
        token_count = metadata.spec_token_indx.numel()
        assert metadata.non_spec_token_indx.numel() == 0
        materialize_cached_gdn_decode(
            self._map_state_page_columns(metadata.spec_state_indices_tensor),
            metadata.spec_query_start_loc,
            metadata.num_accepted_tokens,
            metadata.spec_token_indx,
            self.spec_state_indices_tensor,
            self.spec_query_start_loc,
            self.num_accepted_tokens,
            self.spec_token_indx,
            self.spec_sequence_masks,
            self.spec_actual_seq_lengths,
            actual_request_count,
            graph_request_count,
        )
        metadata.spec_state_indices_tensor = self.spec_state_indices_tensor[:graph_request_count]
        metadata.spec_query_start_loc = self.spec_query_start_loc[: graph_request_count + 1]
        metadata.num_accepted_tokens = self.num_accepted_tokens[:graph_request_count]
        metadata.spec_sequence_masks = self.spec_sequence_masks[:graph_request_count]
        metadata.spec_token_indx = self.spec_token_indx[:token_count]
        metadata.non_spec_token_indx = self.non_spec_token_indx[:0]
        if metadata.spec_decode_metadata is None:
            metadata.spec_decode_metadata = GdnTreeSpecDecodeMetadata(
                spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
                    query_start_loc=metadata.spec_query_start_loc,
                    cache_indices=metadata.spec_state_indices_tensor,
                    num_accepted_tokens=metadata.num_accepted_tokens,
                ),
                actual_seq_lengths=self.spec_actual_seq_lengths[: graph_request_count + 1],
            )
        else:
            # Keep the descriptor's adaptive policy fields and the
            # actual_seq_lengths=None contract; only the refreshed buffers move.
            spec = metadata.spec_decode_metadata
            metadata.spec_decode_metadata = replace(
                spec,
                spec_causal_conv1d=replace(
                    spec.spec_causal_conv1d,
                    query_start_loc=metadata.spec_query_start_loc,
                    cache_indices=metadata.spec_state_indices_tensor,
                    num_accepted_tokens=metadata.num_accepted_tokens,
                ),
            )


    def _get_decode_layout_key(
        self,
        common: CommonAttentionMetadata,
        draft_tokens: torch.Tensor | None,
        accepted_tokens: torch.Tensor | None,
        num_actual_reqs: int | None,
    ) -> tuple | None:
        """Identify a pure MRV2 linear decode layout using host metadata only."""
        # A shape match does not imply a tree match. The linear cache does
        # not refresh parent-state pages or convolution history for each step.
        if self.spec_tree_slots is not None:
            return None
        if not (self.supports_update_block_table and self.use_full_cuda_graph and self.use_spec_decode):
            return None
        if draft_tokens is None or accepted_tokens is None or draft_tokens.device.type != "cpu":
            return None
        graph_reqs = common.num_reqs
        actual_reqs = graph_reqs if num_actual_reqs is None else num_actual_reqs
        if not 0 < actual_reqs <= graph_reqs or draft_tokens.numel() < graph_reqs:
            return None
        prefilling = common.is_prefilling
        if prefilling is not None:
            if prefilling.device.type != "cpu" or any(prefilling[:actual_reqs].tolist()):
                return None
        drafts = tuple(draft_tokens[:graph_reqs].tolist())
        if any(count < 0 for count in drafts[:actual_reqs]):
            return None
        queries = tuple(common.query_start_loc_cpu[: graph_reqs + 1].tolist())
        if len(queries) != graph_reqs + 1 or any(
            not 0 < queries[i + 1] - queries[i] <= self.num_spec + 1 for i in range(actual_reqs)
        ):
            return None
        host_lengths = common.seq_lens_cpu_upper_bound
        # Padding normalization depends on zero host lengths, not their values.
        padding = None if host_lengths is None else tuple(length == 0 for length in host_lengths[:graph_reqs].tolist())
        return (graph_reqs, actual_reqs, queries, drafts, padding, common.num_actual_tokens)


    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
        num_actual_reqs: int | None = None,
        tree_parents: torch.Tensor | None = None,
        tree_num_nodes: torch.Tensor | None = None,
        prev_path_node_ids: torch.Tensor | None = None,
        prev_num_sampled: torch.Tensor | None = None,
        shared_gdn_tree: "SharedGDNTreeMetadata | None" = None,
        tree_order_stamp: "_StepOrderStamp | None" = None,
    ) -> GDNAttentionMetadata:
        runtime_batch = num_actual_reqs is not None
        # Normalize FIA's full-width dummy queries before slicing requests:
        # its common token count may still include those inactive rows.
        layout_key = self._get_decode_layout_key(
            common_attn_metadata, num_decode_draft_tokens_cpu, num_accepted_tokens, num_actual_reqs
        )
        # Preserve padding normalization and its current query Tensor before
        # reusing a host layout. Captured inputs can be overwritten by other
        # executions even when the next batch has the same host shape.
        if self.use_full_cuda_graph and self.use_spec_decode:
            common_attn_metadata = _remove_spec_graph_padding_queries(
                common_attn_metadata,
                num_decode_draft_tokens_cpu,
                num_actual_reqs=num_actual_reqs,
            )
        if layout_key is not None and layout_key == self._decode_layout_key:
            assert self._decode_layout_metadata is not None
            assert num_accepted_tokens is not None
            # Ascend descriptors are attached dynamically on older vLLM
            # releases, so dataclasses.replace would discard those fields.
            metadata = copy(self._decode_layout_metadata)
            num_reqs = metadata.gdn_num_reqs
            metadata.gdn_seq_lens = common_attn_metadata.seq_lens[:num_reqs]
            metadata.spec_query_start_loc = common_attn_metadata.query_start_loc[: num_reqs + 1]
            # A cached pure decode layout has an identity speculative row map.
            # Keep current accepted counts in the graph-owned buffer below.
            metadata.num_accepted_tokens = num_accepted_tokens[:num_reqs]
            aligned = self.mamba_aligned_state_indices
            block_table = (
                aligned[:num_reqs]
                if aligned is not None
                else self._get_mamba_block_table(
                    common_attn_metadata.block_table_tensor[:num_reqs],
                    metadata.gdn_seq_lens,
                    get_mamba_cache_mode(self.vllm_config.cache_config),
                )
            )
            metadata.spec_state_indices_tensor = block_table[:, : self.num_spec + 1]
            if (
                self._USE_COMMON_KERNEL_METADATA
                and metadata.spec_state_indices_tensor.device.type == "npu"
                and all(
                    value.dtype == torch.int32
                    for value in (
                        metadata.spec_state_indices_tensor,
                        metadata.spec_query_start_loc,
                        metadata.num_accepted_tokens,
                        metadata.spec_token_indx,
                    )
                )
            ):
                self._materialize_cached_spec_decode(metadata, common_attn_metadata.num_reqs)
            else:
                self._pad_spec_decode_metadata(metadata, common_attn_metadata.num_reqs)
                self._attach_spec_decode_metadata(metadata)
            # Re-attaching the descriptors above drops the host-only bindings
            # (dedicated 1-D convolution indices and the shared output buffer),
            # so the cache-hit path must finalize like the full build does.
            return self._finalize_metadata(metadata)
        self._decode_layout_key = None
        self._decode_layout_metadata = None
        m = common_attn_metadata
        # Common metadata follows the padded graph shape. Build request-phase
        # metadata from the logical batch, then materialize graph-sized buffers.
        graph_request_count = m.num_reqs
        if num_actual_reqs is None:
            num_actual_reqs = graph_request_count
        elif not 0 <= num_actual_reqs <= graph_request_count:
            raise ValueError(
                f"num_actual_reqs ({num_actual_reqs}) must be between 0 and graph_request_count ({graph_request_count})"
            )

        if num_actual_reqs < graph_request_count:
            m = m.unpadded(m.num_actual_tokens, num_actual_reqs)
            if num_accepted_tokens is not None:
                num_accepted_tokens = num_accepted_tokens[:num_actual_reqs]
            if num_decode_draft_tokens_cpu is not None:
                num_decode_draft_tokens_cpu = num_decode_draft_tokens_cpu[:num_actual_reqs]
        m = _treat_single_token_prefills_with_state_as_decodes(m)

        spec_sequence_masks_cpu: torch.Tensor | None = None
        spec_sequence_indices: torch.Tensor | None = None
        non_spec_sequence_indices: torch.Tensor | None = None
        spec_setup = None
        if not self.use_spec_decode or num_decode_draft_tokens_cpu is None:
            spec_sequence_masks = None
            num_spec_decodes = 0
        elif self.spec_tree_slots is None:
            num_reqs = num_decode_draft_tokens_cpu.numel()
            spec_sequence_masks_cpu = self.spec_sequence_masks_cpu[:num_reqs]
            # Zero-draft decode rows still need the previous accepted state.
            torch.ge(num_decode_draft_tokens_cpu, 0, out=spec_sequence_masks_cpu)
            adaptive = bool(
                self.speculative_config and getattr(self.speculative_config, "enable_adaptive_verification", False)
            )
            if (
                not self._USE_COMMON_KERNEL_METADATA
                and not adaptive
                and not runtime_batch
                and not torch.any(num_decode_draft_tokens_cpu > 0).item()
            ):
                # Preserve the legacy 310P capture route. Common-kernel
                # backends must retain the speculative route even at length 1.
                spec_sequence_masks_cpu.zero_()
            num_spec_decodes = int(spec_sequence_masks_cpu.sum())
            if num_spec_decodes == 0:
                spec_sequence_masks = None
                spec_sequence_masks_cpu = None
            else:
                spec_sequence_masks = self.spec_sequence_masks[:num_reqs]

        else:
            num_reqs = num_decode_draft_tokens_cpu.numel()
            # One shared numpy pass per step instead of an aten dispatch
            # chain (ge/sum/item/nonzero) per cache group.
            spec_setup = _get_shared_spec_setup(
                m.query_start_loc_cpu,
                num_decode_draft_tokens_cpu,
                num_reqs,
            )
            spec_sequence_masks_cpu = self.spec_sequence_masks_cpu[:num_reqs]
            mask_np = spec_setup["mask_np"]
            if bool(mask_np.any()):
                spec_sequence_masks_cpu.numpy()[:] = mask_np
            else:
                # Dynamic speculative decoding can be enabled while this batch
                # carries no draft tokens. Keep the normal prefill/decode split.
                spec_sequence_masks_cpu.numpy()[:].fill(False)
            num_spec_decodes = spec_setup["num_spec_decodes"]
            if num_spec_decodes == 0:
                spec_sequence_masks = None
                spec_sequence_masks_cpu = None
            else:
                spec_sequence_masks = self.spec_sequence_masks[:num_reqs]
                spec_sequence_masks.copy_(spec_sequence_masks_cpu, non_blocking=True)
                spec_sequence_indices, non_spec_sequence_indices = self._copy_sequence_indices_to_device(
                    spec_sequence_masks_cpu,
                    num_spec_decodes,
                    spec_setup["spec_indices_np"],
                    spec_setup["non_spec_indices_np"],
                )

        batch = _split_gdn_batch(m, spec_sequence_masks_cpu, num_spec_decodes)
        (
            num_decodes,
            num_prefills,
            num_decode_tokens,
            num_prefill_tokens,
            num_spec_decode_tokens,
            non_spec_query_start_loc_cpu,
        ) = batch
        pad_spec_decode = (
            self.use_full_cuda_graph
            and num_spec_decodes > 0
            and num_prefills == 0
            and num_decodes == 0
            and self._can_pad_spec_decode(graph_request_count, num_spec_decode_tokens)
        )
        if (
            self.spec_tree_slots is None
            and runtime_batch
            and num_actual_reqs > 0
            and not (self._ascend_gdn_checkpoints and num_prefills)
        ):
            fused = self._build_fused_metadata(
                m, num_accepted_tokens, spec_sequence_masks_cpu, num_spec_decodes, graph_request_count, batch
            )
            if fused is not None:
                # This path returns before the request-level fields below are
                # attached, but ``update_block_table`` still needs them when a
                # later cache group reuses this metadata.
                fused.gdn_num_reqs = m.num_reqs
                fused.gdn_seq_lens = m.seq_lens
                # Pure speculative rows already form a prefix. Only a mixed
                # batch needs row indices to rebind the next group's table.
                if spec_sequence_masks_cpu is not None and (num_prefills or num_decodes):
                    spec_sequence_indices, non_spec_sequence_indices = self._copy_sequence_indices_to_device(
                        spec_sequence_masks_cpu, num_spec_decodes
                    )
                fused.spec_sequence_indices = spec_sequence_indices
                fused.non_spec_sequence_indices = non_spec_sequence_indices
                return fused

        query_start_loc = m.query_start_loc
        query_start_loc_cpu = m.query_start_loc_cpu
        mamba_cache_mode = get_mamba_cache_mode(self.vllm_config.cache_config)
        mamba_block_table = m.block_table_tensor
        # Restrict recurrent state lookup to real request rows.
        if mamba_cache_mode != "none" and mamba_block_table.shape[0] != m.seq_lens.shape[0]:
            mamba_block_table = mamba_block_table[: m.seq_lens.shape[0]]
        aligned_indices = getattr(self, "mamba_aligned_state_indices", None)
        if aligned_indices is not None:
            block_table_tensor = aligned_indices[: m.num_reqs]
        elif m.num_reqs == 0 and mamba_cache_mode == "align":
            # Match the helper's (0, state_slots) shape without device work.
            block_table_tensor = mamba_block_table[:0, : 1 + self._num_mamba_speculative_blocks]
        else:
            block_table_tensor = self._get_mamba_block_table(mamba_block_table, m.seq_lens, mamba_cache_mode)

        non_spec_conv1d_cache_indices: torch.Tensor | None = None
        if spec_sequence_masks is not None and self.spec_tree_slots is None:
            assert spec_sequence_masks_cpu is not None
            spec_sequence_masks.copy_(spec_sequence_masks_cpu, non_blocking=True)

        spec_init_state_indices: torch.Tensor | None = None
        spec_conv_window_rows: torch.Tensor | None = None
        spec_conv_prefix_src: torch.Tensor | None = None
        tree_recover_state_pages: torch.Tensor | None = None
        tree_recover_parent_slots: torch.Tensor | None = None
        tree_recover_root_pages: torch.Tensor | None = None
        tree_recover_rows: torch.Tensor | None = None
        if spec_sequence_masks is None:
            spec_token_indx = None
            non_spec_token_indx = None
            spec_state_indices_tensor = None
            non_spec_state_indices_tensor = block_table_tensor[:, 0]
            non_spec_conv1d_cache_indices = block_table_tensor
            spec_query_start_loc = None
            non_spec_query_start_loc = query_start_loc
            num_accepted_tokens = None
        else:
            assert spec_sequence_masks_cpu is not None
            total_tokens = m.num_actual_tokens if spec_setup is not None else query_start_loc_cpu[-1].item()

            if num_prefills == 0 and num_decodes == 0:
                spec_token_size = min(
                    num_spec_decodes * (self.num_spec + 1),
                    total_tokens,
                )
                if spec_setup is None:
                    spec_token_indx = torch.arange(spec_token_size, dtype=torch.int32, device=query_start_loc.device)
                else:
                    # Share only tree metadata; width and device distinguish
                    # builders that happen to see the same CPU request layout.
                    arange_key = (self.num_spec, query_start_loc.device)
                    ranges = spec_setup.setdefault("spec_token_aranges", {})
                    if arange_key not in ranges:
                        ranges[arange_key] = torch.arange(
                            num_spec_decodes * (self.num_spec + 1),
                            dtype=torch.int32,
                            device=query_start_loc.device,
                        )
                    spec_token_indx = ranges[arange_key][:spec_token_size]
                non_spec_token_indx = torch.empty(
                    0,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                if self.spec_tree_slots is None:
                    spec_state_indices_tensor = block_table_tensor[:num_spec_decodes, : self.num_spec + 1]
                else:
                    spec_state_indices_tensor = self._select_spec_state_indices(
                        block_table_tensor, spec_sequence_indices
                    )
                non_spec_state_indices_tensor = None
                spec_query_start_loc = query_start_loc[: num_spec_decodes + 1]
                non_spec_query_start_loc = None
                non_spec_query_start_loc_cpu = None
            else:
                if spec_setup is None:
                    spec_sequence_indices, non_spec_sequence_indices = self._copy_sequence_indices_to_device(
                        spec_sequence_masks_cpu, num_spec_decodes
                    )
                query_lens = query_start_loc[1:] - query_start_loc[:-1]
                spec_token_masks = torch.repeat_interleave(
                    spec_sequence_masks,
                    query_lens,
                    output_size=total_tokens,
                )
                index = _stable_argsort_for_npu(spec_token_masks)
                num_non_spec_tokens = num_prefill_tokens + num_decode_tokens
                non_spec_token_indx = index[:num_non_spec_tokens]
                spec_token_indx = index[num_non_spec_tokens:]

                spec_state_indices_tensor = self._select_spec_state_indices(
                    block_table_tensor,
                    spec_sequence_indices,
                )
                non_spec_state_indices_tensor = torch.index_select(
                    block_table_tensor[:, 0],
                    0,
                    non_spec_sequence_indices,
                )
                non_spec_conv1d_cache_indices = non_spec_state_indices_tensor
                spec_query_lens = torch.index_select(
                    query_lens,
                    0,
                    spec_sequence_indices,
                )
                non_spec_query_lens = torch.index_select(
                    query_lens,
                    0,
                    non_spec_sequence_indices,
                )

                spec_query_start_loc = torch.zeros(
                    num_spec_decodes + 1,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                torch.cumsum(
                    spec_query_lens,
                    dim=0,
                    out=spec_query_start_loc[1:],
                )
                non_spec_query_start_loc = torch.zeros(
                    query_lens.size(0) - num_spec_decodes + 1,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                torch.cumsum(
                    non_spec_query_lens,
                    dim=0,
                    out=non_spec_query_start_loc[1:],
                )

            assert num_accepted_tokens is not None
            if num_prefills == 0 and num_decodes == 0 and (spec_setup is None or spec_setup["num_zero_len"] == 0):
                # Every row is a speculative row, so the spec selection is the
                # identity: the leading rows already are the spec rows. A view
                # keeps the current step's values (the accepted counts change
                # every step) without a dispatch.
                num_accepted_tokens = num_accepted_tokens[:num_spec_decodes]
            else:
                num_accepted_tokens = torch.index_select(
                    num_accepted_tokens,
                    0,
                    spec_sequence_indices,
                )
            if self.spec_tree_slots is not None:
                query_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
                # Tokens each speculative request verifies; a row may be shorter
                # than the tree width, see _build_tree_init_state_indices.
                spec_row_widths = query_lens_cpu[spec_sequence_masks_cpu]
                if self.tree_recoverssm and spec_state_indices_tensor.ndim == 2:
                    # RecoverSSM tree tables from the unpacked state-page
                    # table: pages, root column and live-row mask.

                    tree_recover_state_pages = spec_state_indices_tensor
                    selected_parents = torch.index_select(
                        tree_parents.to(spec_sequence_indices.device, non_blocking=True),
                        0,
                        spec_sequence_indices,
                    )
                    selected_nodes = torch.index_select(
                        tree_num_nodes.to(spec_sequence_indices.device, non_blocking=True),
                        0,
                        spec_sequence_indices,
                    )
                    tree_recover_parent_slots = torch.full(
                        (selected_parents.shape[0], self.spec_tree_slots),
                        -1,
                        dtype=torch.int32,
                        device=selected_parents.device,
                    )
                    tree_recover_parent_slots[:, 1:] = selected_parents[
                        :, : self.spec_tree_slots - 1
                    ].to(torch.int32)
                    chain = torch.arange(
                        self.spec_tree_slots - 1,
                        device=selected_parents.device,
                        dtype=torch.int32,
                    ).unsqueeze(0).expand_as(tree_recover_parent_slots[:, 1:])
                    tree_recover_parent_slots[:, 1:] = torch.where(
                        selected_nodes[:, None] > 0,
                        tree_recover_parent_slots[:, 1:],
                        chain,
                    )
                    # The committed checkpoint page is the previous step's
                    # accepted cursor, not necessarily column zero.
                    tree_recover_root_pages = (
                        torch.gather(
                            tree_recover_state_pages,
                            1,
                            (num_accepted_tokens - 1)
                            .clamp_min(0)
                            .to(torch.long)
                            .unsqueeze(1),
                        )
                        .squeeze(1)
                        .contiguous()
                    )
                    tree_recover_rows = (selected_nodes > 0).to(torch.bool)
                if shared_gdn_tree is not None:
                    # Complete uniform rows already have token-major order.
                    # Share logical columns/windows and bind this group's pages.
                    if (
                        self.spec_tree_slots != shared_gdn_tree.slots
                        or self.spec_conv_width != shared_gdn_tree.conv_width
                        or graph_request_count != shared_gdn_tree.rows
                        or num_spec_decodes != shared_gdn_tree.rows
                        or num_prefills != 0
                        or num_decodes != 0
                        or not (spec_row_widths.numpy() == shared_gdn_tree.slots).all()
                    ):
                        raise ValueError("shared GDN tree metadata requires complete speculative tree rows")
                    spec_init_state_indices = shared_gdn_tree.bind_init_state_indices(spec_state_indices_tensor)
                    spec_conv_window_rows = shared_gdn_tree.conv_window_rows
                    spec_conv_prefix_src = shared_gdn_tree.conv_prefix_src
                else:
                    spec_init_state_indices = self._build_tree_init_state_indices(
                        spec_state_indices_tensor,
                        num_accepted_tokens,
                        query_lens_cpu,
                        spec_sequence_masks_cpu,
                        tree_parents,
                        tree_num_nodes,
                        spec_sequence_indices,
                    )
                    spec_conv_window_rows, spec_conv_prefix_src = self._build_tree_conv_rows(
                        num_accepted_tokens,
                        tree_parents,
                        tree_num_nodes,
                        spec_sequence_indices,
                        prev_path_node_ids,
                        prev_num_sampled,
                        row_widths=spec_row_widths,
                        conv_op_rows=graph_request_count if pad_spec_decode else num_spec_decodes,
                    )
                    if spec_init_state_indices is not None and self.spec_conv_window_rows is not None:
                        # Same token-offset packing for the state pages; the conv path
                        # keeps reading the table per row at each token start.
                        spec_state_indices_tensor = _pack_tree_rows_to_tokens(
                            spec_state_indices_tensor,
                            spec_row_widths,
                            spec_state_indices_tensor.shape[1],
                        )
        # A FULL graph retains captured speculative conv/recurrent tasks. Clear
        # their stable inputs on every no-spec replay so an idle or prefill
        # batch cannot mutate state belonging to the preceding request.
        if self.use_full_cuda_graph and self.use_spec_decode and num_spec_decodes == 0:
            self._reset_spec_decode_graph_inputs(graph_request_count)

        chunk_indices: torch.Tensor | None = None
        chunk_offsets: torch.Tensor | None = None
        prefill_query_start_loc: torch.Tensor | None = None
        prefill_query_start_loc_cpu: torch.Tensor | None = None
        prefill_state_indices: torch.Tensor | None = None
        prefill_has_initial_state: torch.Tensor | None = None
        checkpoint = None
        active_prefill_rows = None
        non_spec_chunked_prefill_metadata: GDNChunkedPrefillMetadata | None = None
        if num_prefills > 0:
            if spec_sequence_masks is None and num_decodes > 0:
                assert non_spec_query_start_loc is not None
                assert non_spec_query_start_loc_cpu is not None
                assert non_spec_state_indices_tensor is not None
                prefill_query_start_loc = non_spec_query_start_loc[num_decodes:] - num_decode_tokens
                prefill_query_start_loc_cpu = non_spec_query_start_loc_cpu[num_decodes:] - num_decode_tokens
                prefill_state_indices = non_spec_state_indices_tensor[num_decodes:]
            else:
                prefill_query_start_loc = non_spec_query_start_loc
                prefill_query_start_loc_cpu = non_spec_query_start_loc_cpu
                prefill_state_indices = non_spec_state_indices_tensor

            assert prefill_query_start_loc_cpu is not None
            if self._ascend_gdn_checkpoints:
                assert prefill_state_indices is not None
                if spec_sequence_masks_cpu is None:
                    prefill_rows = list(range(num_decodes, m.num_reqs))
                else:
                    non_spec_rows = [i for i, is_spec in enumerate(spec_sequence_masks_cpu.tolist()) if not is_spec]
                    prefill_rows = non_spec_rows[num_decodes:]
                # Chunk indices use compact row numbers. Keep the planner and
                # recurrence aligned when padded requests have no tokens.
                live_rows = prefill_query_start_loc_cpu.diff() > 0
                if not live_rows.all():
                    active_rows_cpu = live_rows.nonzero(as_tuple=True)[0]
                    active_prefill_rows = active_rows_cpu.to(query_start_loc.device, non_blocking=True)
                    prefill_state_indices = prefill_state_indices.index_select(0, active_prefill_rows)
                    prefill_rows = [prefill_rows[row] for row in active_rows_cpu.tolist()]
                    prefill_query_start_loc_cpu = torch.cat(
                        (prefill_query_start_loc_cpu[:1], prefill_query_start_loc_cpu[1:][live_rows])
                    )
                    prefill_query_start_loc = prefill_query_start_loc_cpu.to(query_start_loc.device, non_blocking=True)
                checkpoint = self.checkpoint_builder.build(m, prefill_rows)
                if checkpoint is not None:
                    # Do not round at a boundary without a reserved cache page.
                    checkpoint.checkpoint_offsets.masked_fill_(checkpoint.state_indices == NULL_BLOCK_ID, 0)
            if self._USE_COMMON_KERNEL_METADATA:
                non_spec_chunked_prefill_metadata = _build_non_spec_chunked_prefill_metadata(
                    self,
                    prefill_query_start_loc_cpu,
                    query_start_loc.device,
                    build_device_metadata=self.build_device_chunk_metadata or self._ascend_gdn_checkpoints,
                )
                # Common GDN/KDA callers also consume the upstream chunk fields.
                chunk_indices = non_spec_chunked_prefill_metadata.chunk_indices_chunk64
                chunk_offsets = non_spec_chunked_prefill_metadata.chunk_offsets_chunk64

        if num_prefills > 0:
            has_initial_state = self._build_prefill_has_initial_state(
                context_lens_tensor=m.compute_num_computed_tokens(),
                non_spec_sequence_indices=non_spec_sequence_indices,
            )
            if spec_sequence_masks is None and num_decodes > 0:
                prefill_has_initial_state = has_initial_state[num_decodes:]
            else:
                prefill_has_initial_state = has_initial_state
            if active_prefill_rows is not None:
                prefill_has_initial_state = prefill_has_initial_state.index_select(0, active_prefill_rows)
        else:
            has_initial_state = None

        assert not (num_decodes > 0 and num_spec_decodes > 0), (
            f"num_decodes: {num_decodes}, num_spec_decodes: {num_spec_decodes}"
        )

        attn_metadata = GDNAttentionMetadata(
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_spec_decodes=num_spec_decodes,
            num_spec_decode_tokens=num_spec_decode_tokens,
            num_actual_tokens=m.num_actual_tokens,
            has_initial_state=has_initial_state,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            prefill_query_start_loc=prefill_query_start_loc,
            prefill_state_indices=prefill_state_indices,
            prefill_has_initial_state=prefill_has_initial_state,
            spec_query_start_loc=spec_query_start_loc,
            non_spec_query_start_loc=non_spec_query_start_loc,
            spec_state_indices_tensor=spec_state_indices_tensor,
            non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            spec_sequence_masks=spec_sequence_masks,
            spec_token_indx=spec_token_indx,
            non_spec_token_indx=non_spec_token_indx,
            num_accepted_tokens=num_accepted_tokens,
            checkpoint=checkpoint,
        )
        if pad_spec_decode:
            self._pad_spec_decode_metadata(attn_metadata, graph_request_count)
            if spec_init_state_indices is not None:
                assert self.spec_init_state_indices is not None
                self.spec_init_state_indices[:num_spec_decodes].copy_(spec_init_state_indices, non_blocking=True)
                spec_init_state_indices = self.spec_init_state_indices[:graph_request_count]
                spec_init_state_indices[num_spec_decodes:].fill_(NULL_BLOCK_ID)
            if spec_conv_window_rows is not None:
                assert spec_conv_prefix_src is not None
                assert self.spec_conv_window_rows is not None and self.spec_conv_prefix_src is not None
                self.spec_conv_window_rows[: spec_conv_window_rows.size(0)].copy_(
                    spec_conv_window_rows, non_blocking=True
                )
                self.spec_conv_prefix_src[: spec_conv_prefix_src.size(0)].copy_(spec_conv_prefix_src, non_blocking=True)
                spec_conv_window_rows = self.spec_conv_window_rows[: graph_request_count * self.spec_tree_slots]
                spec_conv_prefix_src = self.spec_conv_prefix_src[:graph_request_count]
        elif (
            self.use_full_cuda_graph
            and num_prefills == 0
            and num_spec_decodes == 0
            and graph_request_count <= self.decode_cudagraph_max_bs
        ):
            self._pad_decode_metadata(attn_metadata, graph_request_count)
            non_spec_conv1d_cache_indices = attn_metadata.non_spec_state_indices_tensor
        # Attach once, using the final graph-stable Tensor references.
        tree_row_count = (
            0
            if attn_metadata.spec_query_start_loc is None
            else attn_metadata.spec_query_start_loc.size(0) - 1
        )
        tree_recover = self._materialize_tree_recover_buffers(
            tree_recover_state_pages,
            tree_recover_parent_slots,
            tree_recover_root_pages,
            tree_recover_rows,
            tree_row_count,
            tree=(
                shared_gdn_tree
                if shared_gdn_tree is not None
                else tree_order_stamp
            ),
        )
        self._attach_non_spec_prefill_metadata(
            attn_metadata, non_spec_chunked_prefill_metadata, non_spec_conv1d_cache_indices
        )
        self._attach_spec_decode_metadata(
            attn_metadata,
            init_state_indices=spec_init_state_indices,
            conv_window_rows=spec_conv_window_rows,
            conv_prefix_src=spec_conv_prefix_src,
            shared_gdn_tree=shared_gdn_tree,
            tree_state_pages=None if tree_recover is None else tree_recover.state_pages,
            tree_parent_slots=None if tree_recover is None else tree_recover.parent_slots,
            tree_visit_order=None if tree_recover is None else tree_recover.visit_order,
            tree_branch_index=None if tree_recover is None else tree_recover.branch_index,
            tree_root_state_indices=(
                None if tree_recover is None else tree_recover.root_state_indices
            ),
            tree_row_mask=None if tree_recover is None else tree_recover.row_mask,
        )
        self._attach_non_spec_decode_metadata(attn_metadata, non_spec_conv1d_cache_indices)
        # NPU gathers must use device indices, avoiding host-mask transfers on
        # every cache group. These request-level results remain shared on update.
        attn_metadata.gdn_num_reqs = m.num_reqs
        attn_metadata.gdn_seq_lens = m.seq_lens
        attn_metadata.spec_sequence_indices = spec_sequence_indices
        attn_metadata.non_spec_sequence_indices = non_spec_sequence_indices
        if (
            layout_key is not None
            and num_spec_decodes == num_actual_reqs
            and num_prefills == 0
            and num_decodes == 0
            and self._can_pad_spec_decode(graph_request_count, num_spec_decode_tokens)
            and getattr(attn_metadata, "checkpoint", None) is None
        ):
            self._decode_layout_key = layout_key
            # The template owns immutable layout sources, not captured inputs.
            # Every hit copies them back into the current graph buffers.
            template = copy(attn_metadata)
            for name in (
                "spec_sequence_masks",
                "spec_token_indx",
                "non_spec_token_indx",
                "spec_sequence_indices",
                "non_spec_sequence_indices",
            ):
                layout_source = getattr(attn_metadata, name)
                setattr(template, name, None if layout_source is None else layout_source.clone())
            self._decode_layout_metadata = template
        return self._finalize_metadata(attn_metadata)


    def build_for_cudagraph_capture(
        self,
        common_attn_metadata: CommonAttentionMetadata,
    ) -> GDNAttentionMetadata:
        if self.spec_tree_slots is None:
            return super().build_for_cudagraph_capture(common_attn_metadata)
        m = common_attn_metadata
        device = m.query_start_loc.device
        tree_parents = torch.zeros((m.num_reqs, self.spec_tree_slots - 1), dtype=torch.int32, device=device)
        tree_num_nodes = torch.zeros((m.num_reqs,), dtype=torch.int32, device=device)
        prev_path_node_ids = torch.zeros_like(tree_parents)
        prev_num_sampled = torch.zeros((m.num_reqs,), dtype=torch.int32, device=device)
        num_accepted_tokens = torch.diff(m.query_start_loc)
        num_decode_draft_tokens_cpu = (num_accepted_tokens - 1).cpu()
        return self.build(
            0,
            m,
            num_accepted_tokens,
            num_decode_draft_tokens_cpu,
            tree_parents=tree_parents,
            tree_num_nodes=tree_num_nodes,
            prev_path_node_ids=prev_path_node_ids,
            prev_num_sampled=prev_num_sampled,
        )


class AscendGdnTreeHostMetadataBuilder(AscendGdnTreeMetadataBuilder, AscendGDNHostMetadataBuilder):
    """Host metadata builder with the tree full-metadata reuse cache.

    Base order matters: ``AscendGdnTreeMetadataBuilder`` precedes
    ``AscendGDNHostMetadataBuilder`` so ``super().build(...)`` from this
    build resolves to the tree base build (extended signature), while the
    host fused-metadata machinery stays reachable below it.  This mirrors
    the single-class layout the tree code used before the relocation.
    """

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._full_tree_metadata: GDNAttentionMetadata | None = None
        self._full_tree_request_id: str | tuple[str, ...] | None = None
        self._using_full_tree_inputs = False
        self._tree_input_layouts = None

    def _can_reuse_full_tree_metadata(
        self,
        common: CommonAttentionMetadata,
        tree: "SharedGDNTreeMetadata",
        num_accepted_tokens: torch.Tensor | None,
        draft_widths_cpu: torch.Tensor | None,
        num_actual_reqs: int | None,
    ) -> bool:
        # The producer supplies shared topology only for complete uniform FULL
        # decode. Other users of build(), including capture, may call it directly.
        return (
            self.use_full_cuda_graph
            and self.use_spec_decode
            and self.vllm_config.parallel_config.pipeline_parallel_size == 1
            and (not self.vllm_config.scheduler_config.async_scheduling or tree.request_id is not None)
            and not getattr(self.speculative_config, "enable_adaptive_verification", False)
            and not getattr(common, "for_cudagraph_capture", False)
            and getattr(common, "pcp_context", None) is None
            and self.spec_tree_slots == tree.slots
            and self.spec_conv_width == tree.conv_width
            and num_actual_reqs == common.num_reqs == tree.rows
            and common.num_actual_tokens == tree.rows * tree.slots
            and common.max_query_len == tree.slots
            and common.query_start_loc_cpu.shape == (tree.rows + 1,)
            and common.query_start_loc_cpu.numpy()[0] == 0
            and (np.diff(common.query_start_loc_cpu.numpy()) == tree.slots).all()
            and draft_widths_cpu is not None
            and draft_widths_cpu.device.type == "cpu"
            and draft_widths_cpu.shape == (tree.rows,)
            and (draft_widths_cpu.numpy() == tree.slots - 1).all()
            and num_accepted_tokens is not None
            and num_accepted_tokens.shape == (tree.rows,)
            and common.block_table_tensor.shape[0] == common.seq_lens.shape[0] == tree.rows
        )


    def select_full_tree_inputs(self, active: bool, common_buffers: dict) -> None:
        """Bind stable destinations before capture or replay of the uniform BS1 descriptor."""
        if self._using_full_tree_inputs == active or self.spec_verify_plan_buffers is None:
            return
        if self._tree_input_layouts is None:
            original = (
                self.num_accepted_tokens,
                self.spec_conv_prefix_src,
                self.spec_conv_window_rows,
                self.spec_verify_plan_buffers,
            )
            if any(t is None for t in original) or self.spec_init_state_indices is None:
                return
            key = (
                self.spec_tree_slots,
                self.spec_conv_width,
                tuple((t.shape, t.stride(), t.device, t.dtype) for t in original[:3]),
            )
            if key not in common_buffers:
                common_buffers[key] = tuple(torch.empty_like(t) for t in original[:3])
            # One complete row already has the plan's exact packed token order.
            # Every group keeps its own two physical page tables.
            plan = replace(
                self.spec_verify_plan_buffers,
                state_indices=self.spec_state_indices_tensor[0],
                init_state_indices=self.spec_init_state_indices[0],
            )
            self._tree_input_layouts = original, (*common_buffers[key], plan)
        (
            self.num_accepted_tokens,
            self.spec_conv_prefix_src,
            self.spec_conv_window_rows,
            self.spec_verify_plan_buffers,
        ) = self._tree_input_layouts[int(active)]
        self._using_full_tree_inputs = active
        self._spec_verify_plan_views = None
        self._full_tree_metadata = None


    def try_refresh_tree_group(
        self,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        tree: "SharedGDNTreeMetadata",
        accepted: torch.Tensor,
    ) -> GDNAttentionMetadata | None:
        """Refresh this group's warm descriptor for a prevalidated full row."""
        if (
            self._full_tree_metadata is None
            or not self._using_full_tree_inputs
            or self._full_tree_request_id != tree.request_id
            or self.spec_tree_slots != tree.slots
            or self.spec_conv_width != tree.conv_width
            or block_table.shape[0] != 1
            or seq_lens.shape[0] != 1
        ):
            return None
        return self._refresh_full_tree_metadata(self._full_tree_metadata, block_table, seq_lens, tree, accepted)


    def _refresh_full_tree_metadata(
        self,
        metadata: GDNAttentionMetadata,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        tree: "SharedGDNTreeMetadata",
        accepted: torch.Tensor,
    ) -> GDNAttentionMetadata:
        # All shape-only fields are still valid in the builder's capture
        # buffers. Refresh every data-dependent field from this group's pages.
        spec = metadata.spec_decode_metadata
        table = self._get_mamba_block_table(
            block_table,
            seq_lens,
            get_mamba_cache_mode(self.vllm_config.cache_config),
        )
        # The ring shrink leaves this path's block table ``ring`` blocks wide,
        # while every consumer below slices ``slots`` columns.  Expand it the
        # same way the generic build path does through
        # ``_select_spec_state_indices``.
        table = self._map_state_page_columns(table)
        pool = id(self.num_accepted_tokens)
        if not self._using_full_tree_inputs or pool not in tree._written_graph_inputs:
            metadata.num_accepted_tokens.copy_(accepted)
            spec.conv_window_rows.copy_(tree.conv_window_rows)
            spec.conv_prefix_src.copy_(tree.conv_prefix_src)
            if self._using_full_tree_inputs:
                tree._written_graph_inputs.add(pool)
        spec.spec_causal_conv1d.cache_indices = metadata.spec_state_indices_tensor
        if (
            self.tree_recoverssm
            and self.tree_recover_buffers.state_pages is not None
            and tree.rows <= self.tree_recover_buffers.state_pages.shape[0]
            and tree.slots == self.tree_recover_buffers.state_pages.shape[1]
        ):
            # Captured kernels read the graph-stable tree buffers, so every
            # replay rebinds the page table, root column and row mask before
            # the graph runs (same discipline as the generic build path).
            recover_pages = table[: tree.rows, : tree.slots]
            columns = tree.init_state_columns
            self.tree_recover_buffers.state_pages[: tree.rows].copy_(recover_pages)
            self.tree_recover_buffers.root_state_indices[: tree.rows].copy_(
                recover_pages.gather(1, columns[:, :1]).reshape(-1)
            )
            recover_parent_slots = self.tree_recover_buffers.parent_slots[: tree.rows]
            recover_parent_slots[:, 0].fill_(-1)
            recover_parent_slots[:, 1:].copy_(columns[:, 1:])
            self._refresh_tree_visit_order(tree.rows, tree=tree)
            if tree.row_mask is not None:
                self.tree_recover_buffers.row_mask[: tree.rows].copy_(tree.row_mask)
            # The commit kernel's only padded-row guard is the row mask;
            # the extent tracks the highest row that may hold True, so the
            # clear fires only when the live row count shrank.
            extent = self._tree_row_mask_true_extent
            if tree.rows < extent:
                self.tree_recover_buffers.row_mask[tree.rows : extent].fill_(False)
            self._tree_row_mask_true_extent = tree.rows
        if (
            self._using_full_tree_inputs
            and tree.page_batch is not None
            and tree.page_batch.add(tree.init_state_columns, table, self, metadata)
        ):
            return metadata
        pages = table[: tree.rows, : tree.slots]
        init_pages = tree.bind_init_state_indices(pages)
        metadata.spec_state_indices_tensor.copy_(pages)
        spec.init_state_indices.copy_(init_pages)
        if not self._using_full_tree_inputs:
            page_grid = spec.verify_plan.state_indices.view(tree.rows, tree.slots)
            page_grid.copy_(pages)
            spec.verify_plan.init_state_indices.copy_(init_pages.reshape(-1))
        return self._finalize_metadata(metadata)


    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
        num_actual_reqs: int | None = None,
        tree_parents: torch.Tensor | None = None,
        tree_num_nodes: torch.Tensor | None = None,
        prev_path_node_ids: torch.Tensor | None = None,
        prev_num_sampled: torch.Tensor | None = None,
        shared_gdn_tree: "SharedGDNTreeMetadata | None" = None,
        tree_order_stamp: "_StepOrderStamp | None" = None,
    ) -> GDNAttentionMetadata:
        self._ensure_conv_index_buffers()
        self._ensure_conv_output_buffer()
        complete = (
            common_prefix_len == 0
            and shared_gdn_tree is not None
            and self._can_reuse_full_tree_metadata(
                common_attn_metadata, shared_gdn_tree, num_accepted_tokens, num_decode_draft_tokens_cpu, num_actual_reqs
            )
        )
        # Worker dispatch enqueues the previous target, tree publication and
        # these dynamic writes in order on the same compute stream, including
        # when the scheduler has already queued the next 33-slot descriptor.
        if (
            complete
            and self._full_tree_metadata is not None
            and self._full_tree_request_id == shared_gdn_tree.request_id
        ):
            return self._refresh_full_tree_metadata(
                self._full_tree_metadata,
                common_attn_metadata.block_table_tensor,
                common_attn_metadata.seq_lens,
                shared_gdn_tree,
                num_accepted_tokens,
            )
        if self._full_tree_metadata is not None:
            # Other graph shapes can overwrite the stable Tree buffers.
            self._full_tree_metadata = None
        metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            fast_build=fast_build,
            num_actual_reqs=num_actual_reqs,
            tree_parents=tree_parents,
            tree_num_nodes=tree_num_nodes,
            prev_path_node_ids=prev_path_node_ids,
            prev_num_sampled=prev_num_sampled,
            shared_gdn_tree=shared_gdn_tree,
            tree_order_stamp=tree_order_stamp,
        )
        metadata.pcp_context = getattr(common_attn_metadata, "pcp_context", None)
        if complete and metadata.spec_decode_metadata is not None:
            spec = metadata.spec_decode_metadata
            plan = spec.verify_plan
            if (
                metadata.num_spec_decodes == shared_gdn_tree.rows
                and metadata.num_prefills == metadata.num_decodes == 0
                and metadata.spec_state_indices_tensor.shape == (shared_gdn_tree.rows, shared_gdn_tree.slots)
                and spec.init_state_indices is not None
                and spec.conv_window_rows is not None
                and spec.conv_prefix_src is not None
                and plan is not None
                and plan.rows == shared_gdn_tree.rows
                and plan.slots == shared_gdn_tree.slots
            ):
                self._full_tree_metadata = metadata
                self._full_tree_request_id = shared_gdn_tree.request_id
        return metadata




class AscendGdnTreeFusedAttentionBackend(AscendGDNFusedAttentionBackend):
    """Fused GDN backend returning the tree metadata builders."""

    @staticmethod
    def get_builder_cls() -> type[AscendGDNAttentionMetadataBuilder]:
        # Reuse the parent's probe (PCP world size + host-metadata prefill)
        # and map its answer to the tree subclass, so selection follows the
        # stock conditions instead of restating them.
        stock = AscendGDNFusedAttentionBackend.get_builder_cls()
        if stock is AscendGDNHostMetadataBuilder:
            return AscendGdnTreeHostMetadataBuilder
        return AscendGdnTreeMetadataBuilder
