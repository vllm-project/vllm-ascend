# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501
# mypy: ignore-errors
import warnings

import torch
from einops import rearrange
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context

from .chunk_delta_h import chunk_gated_delta_rule_fwd_h  # noqa: F401
from .chunk_delta_hupdate import chunk_gated_delta_rule_fwd_hupdate
from .chunk_o import chunk_fwd_o
from .chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from .cumsum import chunk_local_cumsum
from .l2norm import l2norm_fwd
from .solve_tril import solve_tril
from .utils import input_guard, prepare_final_chunk_indices
from .wy_fast import recompute_w_u_fwd


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
    prebuilt_meta=None,
    checkpoint_output=None,
    checkpoint_offsets=None,
    use_triton_recurrence: bool = False,
    checkpoint_state_dtype: torch.dtype = torch.float32,
):
    # Deferred import: the upstream module runs a triton device query at
    # import time, which would initialize the NPU before the worker has
    # selected the device (#19210). Importing it here keeps the kernel
    # override table loadable without device side effects.
    from vllm.third_party.flash_linear_attention.ops.utils import SUPPRESS_LEVEL

    chunk_size = 64
    block_indices_cumsum = None if prebuilt_meta is None else prebuilt_meta.block_indices_cumsum
    cu_seqlens_host = None if prebuilt_meta is None else prebuilt_meta.cu_seqlens_host
    chunk_indices_chunk64 = None if prebuilt_meta is None else prebuilt_meta.chunk_indices_chunk64
    chunk_indices_chunk64_host = None if prebuilt_meta is None else prebuilt_meta.chunk_indices_chunk64_host
    chunk_offsets_chunk64 = None if prebuilt_meta is None else prebuilt_meta.chunk_offsets_chunk64
    update_chunk_offsets_chunk64 = None if prebuilt_meta is None else prebuilt_meta.update_chunk_offsets_chunk64
    final_chunk_indices_chunk64 = None if prebuilt_meta is None else prebuilt_meta.final_chunk_indices_chunk64
    chunk_indices_large_block = None if prebuilt_meta is None else prebuilt_meta.chunk_indices_large_block
    # A wheel without the AscendC extension still has both Triton kernels.
    # PCP chains state across ranks and requires the existing AscendC path.
    # The recurrence checkpoint path already computes H with the Triton/Python
    # fallback, so it only needs the AscendC O operator when it is available.
    ascend_ops = getattr(torch.ops, "_C_ascend", None)
    has_ascend_h = ascend_ops is not None and hasattr(ascend_ops, "chunk_gated_delta_rule_fwd_h_vllm")
    has_ascend_o = ascend_ops is not None and hasattr(ascend_ops, "chunk_fwd_o_vllm")
    triton_only = get_pcp_group().world_size == 1 and (
        (not has_ascend_o)
        if (checkpoint_output is not None or use_triton_recurrence)
        else not (has_ascend_h and has_ascend_o)
    )

    # prepare_chunk_indices numbers only nonempty sequences. Look up token
    # ranges in that same compact order, but keep all rows for H/O and the
    # final states, including the initial state of each empty sequence.
    chunk_cu = cu_seqlens
    if triton_only and cu_seqlens is not None:
        if cu_seqlens_host is None:
            cu_seqlens_host = tuple(cu_seqlens.tolist())
        compact = tuple(dict.fromkeys(cu_seqlens_host))
        if len(compact) != len(cu_seqlens_host):
            chunk_cu = cu_seqlens.new_tensor(compact)

    g = chunk_local_cumsum(
        g,
        chunk_size=chunk_size,
        cu_seqlens=chunk_cu,
        block_indices=block_indices_cumsum,
    )
    # obtain WY representation. u is actually the new v.
    A = chunk_scaled_dot_kkt_fwd(
        k=k,
        beta=beta,
        g_cumsum=g,
        cu_seqlens=chunk_cu,
        chunk_indices=chunk_indices_chunk64,
        output_dtype=torch.float32,
    )
    A = solve_tril(
        A=A,
        cu_seqlens=chunk_cu,
        chunk_indices_large_block=chunk_indices_large_block,
        chunk_indices_bt=chunk_indices_chunk64,
        output_dtype=k.dtype,
    )
    g_transpose = g.transpose(1, 2).contiguous()
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g_cumsum=g_transpose,
        cu_seqlens=chunk_cu,
        chunk_indices=chunk_indices_chunk64,
    )

    cu_seqlens = None if cu_seqlens is None else cu_seqlens.to(torch.int64)
    if not triton_only:
        k_ascendc = k.to(torch.bfloat16).transpose(1, 2).contiguous()
        q_ascendc = q.to(torch.bfloat16).transpose(1, 2).contiguous()

        if cu_seqlens_host is None and cu_seqlens is not None:
            cu_seqlens_host = tuple(cu_seqlens.tolist())
        if chunk_indices_chunk64_host is None and chunk_indices_chunk64 is not None:
            chunk_indices_chunk64_host = tuple(chunk_indices_chunk64.flatten().tolist())
    if checkpoint_output is not None or use_triton_recurrence or triton_only:
        if get_pcp_group().world_size != 1:
            raise ValueError("GDN internal checkpoints require PCP=1")
        # Keep FP32 snapshots of the recurrence before each 64-token chunk.
        # The AscendC H output is BF16 and cannot represent an FP32 SSM cache.
        h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g_transpose,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices_chunk64,
            chunk_offsets=chunk_offsets_chunk64,
            checkpoint_output=checkpoint_output,
            checkpoint_offsets=checkpoint_offsets,
            checkpoint_state_dtype=checkpoint_state_dtype,
        )
        if triton_only:
            o = chunk_fwd_o(
                q, k, v_new, h, g=g, scale=scale, cu_seqlens=cu_seqlens, chunk_offsets=chunk_offsets_chunk64
            ).to(torch.bfloat16)
            if SUPPRESS_LEVEL < 3:
                return g, o, A, final_state, None, None, None
            return g, o, A, final_state, w, h.to(torch.bfloat16), v_new.to(torch.bfloat16)
        h = h.transpose(1, 2).contiguous()
        v_new = v_new.transpose(1, 2).contiguous()
    else:
        # Compact zero-length segments for the AscendC kernels (see
        # _compact_empty_segments).  chunk_indices_chunk64 is already compact-
        # ranked and is reused as-is; only cu_seqlens / initial_state need
        # compacting.
        if prebuilt_meta is not None and hasattr(prebuilt_meta, "keep_meta"):
            cu_seqlens_kern = (
                cu_seqlens_host if prebuilt_meta.cu_seqlens_kern is None else prebuilt_meta.cu_seqlens_kern
            )
            keep_meta = prebuilt_meta.keep_meta
            initial_state_kern = (
                initial_state[keep_meta] if initial_state is not None and keep_meta is not None else initial_state
            )
        else:
            cu_seqlens_kern, initial_state_kern = cu_seqlens_host, initial_state
            keep_meta = None
        w_ascendc = w.to(torch.bfloat16).transpose(1, 2).contiguous()
        u_ascendc = u.to(torch.bfloat16).transpose(1, 2).contiguous()
        h, v_new, final_state = torch.ops._C_ascend.chunk_gated_delta_rule_fwd_h_vllm(
            k_ascendc,
            w_ascendc,
            u_ascendc,
            g=g_transpose,
            gk=None,
            initial_state=initial_state_kern,
            output_final_state=True,
            chunk_size=64,
            save_new_value=True,
            cu_seqlens=cu_seqlens_kern,
            chunk_indices=chunk_indices_chunk64_host,
            use_exp2=False,
            transpose_state_layout=False,
        )
        if keep_meta is not None:
            # Scatter the compacted final_state back to the original [N, H, K, V]
            # layout the PCP state recursion expects; empty segments keep their
            # initial state.
            _fs_full = initial_state.clone()
            _fs_full[keep_meta] = final_state
            final_state = _fs_full

    # Head-sharded PCP already processes the full token sequence on each rank.
    if not getattr(prebuilt_meta, "head_sharded_pcp", False) and get_pcp_group().world_size > 1:
        # When integrating mtp, since `mix_qkv` has been split, `num_decode`
        # cannot be directly obtained from the metadata and needs to be recalculated.
        actual_num_decodes = getattr(prebuilt_meta, "num_decodes", None)
        if actual_num_decodes is None:
            attn_metadata = get_forward_context().attn_metadata
            if isinstance(attn_metadata, dict):
                attn_metadata = next(iter(attn_metadata.values()), None)
            actual_num_decodes = 0 if attn_metadata is None else attn_metadata.num_decodes
        h_update = chunk_gated_delta_rule_fwd_hupdate(
            k=k,
            w=w,
            u=u,
            g=g_transpose,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices_chunk64,
            chunk_offsets=chunk_offsets_chunk64,
            update_chunk_offsets=update_chunk_offsets_chunk64,
            num_decodes=actual_num_decodes,
        )
        all_final_state = get_pcp_group().all_gather(final_state.unsqueeze(0), 0)
        final_chunk_indices = final_chunk_indices_chunk64
        if final_chunk_indices is None:
            final_chunk_indices = prepare_final_chunk_indices(cu_seqlens, chunk_size)
        final_h_update = h_update[:, final_chunk_indices, :, :, :]
        all_final_h_update = get_pcp_group().all_gather(final_h_update, 0)

        updated_state = final_state.new_empty(get_pcp_group().world_size, *final_state.shape)
        updated_state[0, ...] = all_final_state[0]
        for i in range(1, get_pcp_group().world_size):
            # correct_i = all_final_state[i] + Φ_i · (correct_{i-1} - s0) = Φ_i · correct_{i-1} + p_i
            updated_final_state = all_final_state[i] + torch.matmul(
                all_final_h_update[i, ...], updated_state[i - 1, ...] - initial_state
            )
            updated_state[i, ...] = updated_final_state

        final_state = updated_state[-1, ...]

        if get_pcp_group().rank_in_group == 0:
            updated_h_state = torch.zeros_like(final_state)
        else:
            updated_h_state = updated_state[get_pcp_group().rank_in_group - 1, ...]

        if get_pcp_group().rank_in_group > 0:
            rerun_initial_state = initial_state.clone()
            prefill_seq_offset = actual_num_decodes
            prefill_slice = slice(prefill_seq_offset, final_state.shape[0])
            rerun_initial_state[prefill_slice] = updated_h_state[prefill_slice]
            h, v_new, _ = chunk_gated_delta_rule_fwd_h(
                k=k,
                w=w,
                u=u,
                g=g_transpose,
                initial_state=rerun_initial_state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices_chunk64,
                chunk_offsets=chunk_offsets_chunk64,
            )
            h = h.transpose(1, 2).contiguous()
            v_new = v_new.transpose(1, 2).contiguous()

    o_ascendc = torch.ops._C_ascend.chunk_fwd_o_vllm(
        q_ascendc,
        k_ascendc,
        v_new,
        h,
        scale,
        g=g_transpose,
        g_gamma=None,
        cu_seqlens=cu_seqlens_host,
        chunk_indices=chunk_indices_chunk64_host,
        chunk_size=64,
        transpose_state_layout=False,
    )

    o = o_ascendc.to(torch.bfloat16).transpose(1, 2).contiguous()
    if SUPPRESS_LEVEL < 3:
        return g, o, A, final_state, None, None, None
    elif SUPPRESS_LEVEL >= 3:
        v_new = v_new.to(torch.bfloat16).transpose(1, 2).contiguous()
        h = h.to(torch.bfloat16).transpose(1, 2).contiguous()
        return g, o, A, final_state, w, h, v_new


class ChunkGatedDeltaRuleFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.LongTensor | None = None,
        prebuilt_meta=None,
        use_qk_l2norm_in_kernel: bool = False,
    ):
        if use_qk_l2norm_in_kernel:
            q = l2norm_fwd(q)
            k = l2norm_fwd(k)
        g, o, A, final_state, w, h, v_new = chunk_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            prebuilt_meta=prebuilt_meta,
        )
        ctx.scale = scale
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        return o.to(q.dtype), final_state


@torch.compiler.disable
def chunk_gated_delta_rule_checkpoint(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    cu_seqlens,
    prebuilt_meta,
    checkpoint_output,
    checkpoint_offsets,
    checkpoint_state_dtype=torch.float32,
):
    required_fields = (
        "chunk_indices_chunk64",
        "chunk_offsets_chunk64",
        "chunk_indices_large_block",
        "block_indices_cumsum",
    )
    if prebuilt_meta is None or any(getattr(prebuilt_meta, field, None) is None for field in required_fields):
        raise ValueError("GDN checkpoints require prebuilt device chunk metadata; host-only fallback is unsupported")
    # Head-first convolution returns strided [1, T, H, D] views. The
    # Triton pipeline uses dense pointer arithmetic, just as the ordinary
    # prefill path guarded by input_guard does. Normalize read inputs only:
    # checkpoint_output must remain the caller's buffer for in-place export.
    q = l2norm_fwd(q.contiguous())
    k = l2norm_fwd(k.contiguous())
    v = v.contiguous()
    g = g.contiguous()
    beta = beta.contiguous()
    initial_state = initial_state.contiguous()
    cu_seqlens = cu_seqlens.contiguous()
    checkpoint_offsets = None if checkpoint_offsets is None else checkpoint_offsets.contiguous()
    _, output, _, final_state, _, _, _ = chunk_gated_delta_rule_fwd(
        q,
        k,
        v,
        g,
        beta,
        k.shape[-1] ** -0.5,
        initial_state,
        True,
        cu_seqlens=cu_seqlens,
        prebuilt_meta=prebuilt_meta,
        checkpoint_output=checkpoint_output,
        checkpoint_offsets=checkpoint_offsets,
        use_triton_recurrence=True,
        checkpoint_state_dtype=checkpoint_state_dtype,
    )
    return output, final_state


@torch.compiler.disable
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    core_attn_out: torch.Tensor | None = None,
    # vLLM pin 65ada0c40 grew the original signature with in-place
    # per-chunk state export; the names mirror the caller-facing
    # contract even where NPU behavior is not wired yet (see body).
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    # NPU-only parameters stay in the tail with defaults so a
    # keyword-only [grid] relaunch binds every upstream argument to
    # its slot (plain callers pass both by name).
    prebuilt_meta=None,
    head_first: bool = False,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]` if `head_first=False` else `[B, H, T, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]` if `head_first=False` else `[B, H, T, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]` if `head_first=False` else `[B, H, T, V]`.
        g (torch.Tensor):
            (forget) gating tensor (in log space!) of shape `[B, T, H]` if `head_first=False` else `[B, H, T]`.
        beta (torch.Tensor):
            betas of shape `[B, T, H]` if `head_first=False` else `[B, H, T]`.
        scale (Optional[int]):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, H, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, K, V]`. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        checkpoint_state (Optional[torch.Tensor]):
            Contiguous buffer of shape `[N, H, V, K]`; row `n` receives the state of
            sequence `n` after `checkpoint_offsets[n]` tokens. Accepted to mirror the
            original signature; in-place export through this wrapper is not wired on
            NPU yet and raises `NotImplementedError`. The NPU GDN attention path
            exports the same snapshots via `chunk_gated_delta_rule_checkpoint`.
        checkpoint_offsets (Optional[torch.Tensor]):
            Token offsets of shape `[N]`, `0` for none. Only multiples of the 64-token
            chunk below the sequence length are stored.
        head_first (Optional[bool]):
            Whether the inputs are in the head-first format, which is not supported for variable-length inputs.
            Default: `False`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]` if `head_first=False` else `[B, H, T, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, K, V]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        # inputs with equal lengths
        >>> B, T, H, K, V = 4, 2048, 4, 512, 512
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, H, V, dtype=torch.bfloat16, device='cuda')
        >>> beta = torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda').sigmoid()
        >>> g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda'))
        >>> h0 = torch.randn(B, H, K, V, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, beta, g = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, beta, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o_var, ht_var = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    assert q.dtype == k.dtype == v.dtype
    assert q.dtype != torch.float32, "ChunkGatedDeltaRuleFunction does not support float32. Please use bfloat16."
    assert len(beta.shape) == 3, "beta must be of shape [B, T, H] if head_first=False, or [B, H, T] otherwise."

    if head_first:
        raise DeprecationWarning(
            "chunk_gated_delta_rule: head_first is deprecated and will be removed in a future version. "
            "Please use head_first=False for now instead.",
            stacklevel=2,
        )
        q, k, v, beta, g = map(lambda x: rearrange(x, "b h t ... -> b t h ..."), (q, k, v, beta, g))
    if not head_first and q.shape[1] < q.shape[2]:
        warnings.warn(
            f"chunk_gated_delta_rule: Input tensor shape suggests potential format mismatch: seq_len ({q.shape[1]}) < num_heads ({q.shape[2]}). "
            "This may indicate the inputs were passed in head-first format [B, H, T, ...] "
            "when head_first=False was specified. "
            "Please verify your input tensor format matches the expected shape [B, T, H, ...].",
            stacklevel=2,
        )
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"chunk_gated_delta_rule: The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing."
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"chunk_gated_delta_rule: The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}."
            )
    if (checkpoint_state is None) != (checkpoint_offsets is None):
        raise ValueError("checkpoint_state and checkpoint_offsets go together")
    if checkpoint_state is not None:
        # The NPU checkpoint pipeline (ops/gdn_checkpoint.py) exports the
        # same per-chunk FP32 snapshots through the dedicated
        # chunk_gated_delta_rule_checkpoint entry with prebuilt device
        # chunk metadata. Wiring the upstream-style plain-call form needs
        # metadata this wrapper cannot synthesize yet, so refuse loudly
        # instead of dropping the export silently.
        raise NotImplementedError(
            "chunk_gated_delta_rule: in-place checkpoint_state export is not "
            "wired on NPU; use chunk_gated_delta_rule_checkpoint with "
            "prebuilt chunk metadata (ops/gdn_checkpoint.py)."
        )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    o, final_state = ChunkGatedDeltaRuleFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        prebuilt_meta,
        use_qk_l2norm_in_kernel,
    )
    if head_first:
        o = rearrange(o, "b t h ... -> b h t ...")
    return o, final_state
