# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cache binding and commit orchestration for GDN RecoverSSM."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

from vllm_ascend.attention.gdn_fused_replayssm_state import gdn_fused_replayssm_record_commit
from vllm_ascend.models.qwen_gdn_recoverssm import uses_gdn_fused_replayssm
from vllm_ascend.ops.tilelang import gdn_recoverssm_adapter as gdn_ops
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import validate_gdn_state_replay
from vllm_ascend.ops.triton.mamba.compact_conv_state import compact_conv_state
from vllm_ascend.ops.triton.mamba.prepare_commit_plan import prepare_commit_plan

if TYPE_CHECKING:
    from vllm_ascend.ops.tilelang.gdn_recoverssm.commit import CommitDescriptors

_COMMIT_PLAN_ROWS = 6  # Shared per-request fields in the plan below.
GDN_PAGE_COUNT = 3  # conv, checkpoint, packed FP32 replay


def _inner_stride_signature(tensor):
    return tuple(stride if size > 1 else 0 for size, stride in zip(tensor.shape[1:], tensor.stride()[1:]))


@dataclass(frozen=True)
class GDNRecoverSSMLayerCache:
    """Cache tensors and kernel address metadata for one GDN layer."""

    conv: torch.Tensor
    conv_base_addr: int
    conv_block_stride: int
    conv_dim_stride: int
    conv_token_stride: int
    checkpoint: torch.Tensor
    checkpoint_base_addr: int
    checkpoint_block_stride: int
    replay: torch.Tensor | None
    replay_base_addr: int
    replay_block_stride: int
    num_key_heads: int
    source_conv: torch.Tensor = field(repr=False)

    def matches(self, layer: Any) -> bool:
        # Compare the original view before the optional convolution transpose.
        if self.replay is None:
            if len(layer.kv_cache) != 2:
                return False
            conv, checkpoint = layer.kv_cache
            return conv is self.source_conv and checkpoint is self.checkpoint
        if len(layer.kv_cache) != GDN_PAGE_COUNT:
            return False
        conv, checkpoint, replay = layer.kv_cache
        return conv is self.source_conv and checkpoint is self.checkpoint and replay is self.replay

    @classmethod
    def from_layer(cls, layer: Any) -> "GDNRecoverSSMLayerCache":
        if getattr(layer, "use_gdn_fused_replayssm", False) and len(layer.kv_cache) == 2:
            conv, checkpoint = layer.kv_cache
            replay = None
        elif len(layer.kv_cache) == GDN_PAGE_COUNT:
            conv, checkpoint, replay = layer.kv_cache
        else:
            raise ValueError("GDN RecoverSSM requires conv, checkpoint and replay views")
        if not is_conv_state_dim_first():
            conv = conv.transpose(-1, -2)
        return cls(
            source_conv=layer.kv_cache[0],
            conv=conv,
            conv_base_addr=conv.data_ptr(),
            conv_block_stride=conv.stride(0),
            conv_dim_stride=conv.stride(1),
            conv_token_stride=conv.stride(2),
            checkpoint=checkpoint,
            checkpoint_base_addr=checkpoint.data_ptr(),
            checkpoint_block_stride=checkpoint.stride(0),
            replay=replay,
            replay_base_addr=replay.data_ptr() if replay is not None else 0,
            replay_block_stride=replay.stride(0) if replay is not None else 0,
            num_key_heads=layer.num_k_heads // layer.tp_size,
        )

    def state_pages(self) -> tuple[torch.Tensor, ...]:
        return (self.checkpoint,) if self.replay is None else (self.checkpoint, self.replay)

    def all_pages(self) -> tuple[torch.Tensor, ...]:
        return (self.conv, *self.state_pages())


def _create_state_commit_cache_address_stride_table(
    layer_caches: tuple[GDNRecoverSSMLayerCache, ...],
) -> torch.Tensor:
    """Create the cache-kind-major address/stride table consumed by the kernel."""
    return (
        torch.tensor(
            [
                [
                    [cache.checkpoint_base_addr, cache.checkpoint_block_stride],
                    [cache.replay_base_addr, cache.replay_block_stride],
                ]
                for cache in layer_caches
            ],
            dtype=torch.int64,
            device=layer_caches[0].checkpoint.device,
        )
        .permute(1, 2, 0)
        .contiguous()
    )


def _create_conv_cache_address_stride_table(
    layer_caches: tuple[GDNRecoverSSMLayerCache, ...],
) -> torch.Tensor:
    """Create the field-major convolution address/stride table for the kernel."""
    return torch.tensor(
        [
            [
                cache.conv_base_addr,
                cache.conv_block_stride,
                cache.conv_dim_stride,
                cache.conv_token_stride,
            ]
            for cache in layer_caches
        ],
        dtype=torch.int64,
        device=layer_caches[0].conv.device,
    ).T.contiguous()


def _get_shared_conv_dim_stride(
    layer_caches: tuple[GDNRecoverSSMLayerCache, ...],
) -> int | None:
    """Return the common dim stride, or None when layers use different strides."""
    reference_stride = layer_caches[0].conv_dim_stride
    if all(cache.conv_dim_stride == reference_stride for cache in layer_caches):
        return reference_stride
    return None


@dataclass(frozen=True)
class GDNRecoverSSMCommitPlan:
    """Reusable per-request buffers populated by the commit-plan kernel."""

    commit_lens: torch.Tensor
    state_commit_lens: torch.Tensor
    boundary_commit_lens: torch.Tensor
    final_state_indices: torch.Tensor
    boundary_state_indices: torch.Tensor
    boundary_recovery_lens: torch.Tensor
    storage: torch.Tensor = field(repr=False)

    @classmethod
    def allocate(cls, max_num_reqs: int, device: torch.device) -> "GDNRecoverSSMCommitPlan":
        # Allocate one reusable contiguous buffer for six per-request plan
        # arrays: commit length, non-boundary/boundary commit lengths, final and
        # boundary state indices, and boundary recovery length. The row slices
        # below are views sharing this allocation. The plan kernel overwrites
        # every row in [:batch] before use, so uninitialized capacity beyond the
        # current batch is safe and avoids an unnecessary device-side fill.
        #
        #                                        request 0   request 1   request 2   request 3
        #                                      ┌───────────┬───────────┬───────────┬───────────┐
        # storage[0] commit_lens               │           │           │           │           │
        #                                      ├───────────┼───────────┼───────────┼───────────┤
        # storage[1] state_commit_lens         │           │           │           │           │
        #                                      ├───────────┼───────────┼───────────┼───────────┤
        # storage[2] boundary_commit_lens      │           │           │           │           │
        #                                      ├───────────┼───────────┼───────────┼───────────┤
        # storage[3] final_state_indices       │           │           │           │           │
        #                                      ├───────────┼───────────┼───────────┼───────────┤
        # storage[4] boundary_state_indices    │           │           │           │           │
        #                                      ├───────────┼───────────┼───────────┼───────────┤
        # storage[5] boundary_recovery_lens    │           │           │           │           │
        #                                      └───────────┴───────────┴───────────┴───────────┘
        storage = torch.empty((_COMMIT_PLAN_ROWS, max_num_reqs), dtype=torch.int32, device=device)
        return cls(
            storage=storage,
            commit_lens=storage[0],
            state_commit_lens=storage[1],
            boundary_commit_lens=storage[2],
            final_state_indices=storage[3],
            boundary_state_indices=storage[4],
            boundary_recovery_lens=storage[5],
        )

    @property
    def capacity(self) -> int:
        return self.commit_lens.shape[0]


def _validate_layer_caches(
    layer_caches: tuple[GDNRecoverSSMLayerCache, ...],
    spec_query_len: int,
) -> int:
    reference = layer_caches[0]
    if reference.checkpoint.ndim != 4:
        raise ValueError("GDN RecoverSSM checkpoint must have four dimensions")
    blocks, num_value_heads, value_dim, key_dim = reference.checkpoint.shape
    if not blocks:
        raise ValueError("GDN RecoverSSM requires at least the null page")
    for cache in layer_caches:
        if cache.replay is not None:
            validate_gdn_state_replay(
                cache.checkpoint,
                cache.replay,
                num_value_heads,
                value_dim,
                key_dim,
                spec_query_len,
            )
        else:
            if cache.checkpoint.ndim != 4 or cache.checkpoint.shape[1:] != (num_value_heads, value_dim, key_dim):
                raise ValueError("GDN Fused ReplaySSM checkpoint has incompatible shape")
            if cache.checkpoint.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError("GDN Fused ReplaySSM checkpoint must be BF16 or FP32")
        if cache.num_key_heads != reference.num_key_heads:
            raise ValueError("GDN RecoverSSM layers must share key head geometry")
    num_key_heads = reference.num_key_heads
    if num_key_heads < 1 or num_value_heads % num_key_heads:
        raise ValueError("GDN RecoverSSM requires integral GQA")

    channels = 2 * num_key_heads * key_dim + num_value_heads * value_dim
    if (
        reference.conv.ndim != 3
        or reference.conv.shape[:2] != (blocks, channels)
        or reference.conv.device != reference.checkpoint.device
    ):
        raise ValueError("GDN RecoverSSM convolution page has incompatible layout")
    history_len = reference.conv.shape[2] - spec_query_len + 1
    if history_len < 1:
        raise ValueError("GDN RecoverSSM convolution history is too short")

    for current in layer_caches[1:]:
        if any(
            (tensor.shape, tensor.dtype, tensor.device)
            != (reference_tensor.shape, reference_tensor.dtype, reference_tensor.device)
            for tensor, reference_tensor in zip(current.all_pages(), reference.all_pages())
        ):
            raise ValueError("GDN RecoverSSM layers must share shapes, dtypes and device")
        for name, tensor, reference_tensor in zip(
            ("checkpoint", "replay"),
            current.state_pages(),
            reference.state_pages(),
        ):
            if _inner_stride_signature(tensor) != _inner_stride_signature(reference_tensor):
                raise ValueError(f"GDN RecoverSSM layers must share {name} page inner strides")
    return history_len


@dataclass
class GDNRecoverSSMCommitContext:
    layer_caches: tuple[GDNRecoverSSMLayerCache, ...]
    commit_plan: GDNRecoverSSMCommitPlan
    spec_query_len: int
    # Number of convolution-history tokens retained after committing the
    # accepted prefix: conv_window_len - spec_query_len + 1.
    conv_history_len: int
    # Common conv dim stride used as a compile-time kernel constant. None
    # makes the kernel load each layer's stride from
    # _conv_cache_address_stride_table.
    conv_shared_dim_stride: int | None
    # Contiguous device-side int64 table with shape [4, num_layers]. Column i
    # describes layer_caches[i].conv:
    #   [0, i] = conv.data_ptr(), the base address of layer i's conv cache.
    #   [1, i] = conv.stride(0), the cache-block stride in elements.
    #   [2, i] = conv.stride(1), the channel/dim stride in elements.
    #   [3, i] = conv.stride(2), the token/history stride in elements.
    # The compact-conv kernel indexes each row with its device-side layer id.
    _conv_cache_address_stride_table: torch.Tensor = field(repr=False)
    # Device-side int64 table [2, 2, num_layers]: checkpoint/replay,
    # base address/block stride in elements, layer index.
    _state_commit_cache_address_stride_table: torch.Tensor = field(repr=False)
    # Prepared tensor views only. The operator resolves kernels at execution.
    commit_layout: "CommitDescriptors | None" = field(init=False, repr=False, default=None)
    # Fused Mode B defers SSM state commit to the next step's verify kernel and
    # updates only the shared per-request (prev_acc, prev_bank) metadata here.
    use_fused_replayssm: bool = False
    _fused_layers: tuple[Any, ...] = field(default=(), repr=False)

    @classmethod
    def create(
        cls,
        layers: Sequence[Any],
        *,
        spec_query_len: int,
        max_num_reqs: int,
    ) -> "GDNRecoverSSMCommitContext":
        """Bind named layer caches and allocate reusable commit metadata."""
        if not layers or spec_query_len < 1 or max_num_reqs < 1:
            raise ValueError("GDN RecoverSSM requires layers and positive capacities")
        layer_caches = tuple(GDNRecoverSSMLayerCache.from_layer(layer) for layer in layers)
        history_len = _validate_layer_caches(layer_caches, spec_query_len)
        device = layer_caches[0].checkpoint.device
        use_fused = bool(getattr(layers[0], "use_gdn_fused_replayssm", False))
        context = cls(
            layer_caches=layer_caches,
            commit_plan=GDNRecoverSSMCommitPlan.allocate(max_num_reqs, device),
            spec_query_len=spec_query_len,
            conv_history_len=history_len,
            conv_shared_dim_stride=_get_shared_conv_dim_stride(layer_caches),
            _conv_cache_address_stride_table=_create_conv_cache_address_stride_table(layer_caches),
            _state_commit_cache_address_stride_table=_create_state_commit_cache_address_stride_table(layer_caches),
            use_fused_replayssm=use_fused,
            _fused_layers=tuple(layers) if use_fused else (),
        )
        if not use_fused:
            context.commit_layout = gdn_ops.prepare_gdn_commit(context, getattr(layers[0], "vllm_config", None))
        return context

    def commit(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_indices: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
        mamba_block_size: int | None = None,
        commit_conv: bool = True,
    ) -> None:
        """Commit each request's accepted prefix into every bound GDN layer."""
        if block_table is not None:
            if num_computed_tokens is None or mamba_block_size is None:
                raise ValueError("GDN RecoverSSM align metadata is incomplete")
            if mamba_block_size < self.spec_query_len:
                raise ValueError("GDN RecoverSSM align block size must cover one speculative window")
            if block_table.ndim != 2 or block_table.shape[1] < 1:
                raise ValueError("GDN RecoverSSM block table must be nonempty and two-dimensional")
            if block_table.dtype not in (torch.int32, torch.int64):
                raise ValueError("GDN RecoverSSM block table must use integer indices")
        elif num_computed_tokens is not None or mamba_block_size is not None:
            raise ValueError("GDN RecoverSSM align metadata is incomplete")
        batch = state_indices.numel()
        if batch > self.commit_plan.capacity or state_indices.ndim != 1 or query_start_loc.shape != (batch + 1,):
            raise ValueError("GDN RecoverSSM commit request metadata exceeds capacity or has incompatible shape")
        if request_indices is not None and (request_indices.ndim != 1 or request_indices.shape[0] < batch):
            raise ValueError("GDN RecoverSSM sampler mapping must be one-dimensional and cover every request")
        if request_indices is None and num_accepted_tokens.numel() < batch:
            raise ValueError("GDN RecoverSSM acceptance counts are too short")
        if num_accepted_tokens.ndim != 1 or (num_computed_tokens is not None and num_computed_tokens.ndim != 1):
            raise ValueError("GDN RecoverSSM requires one-dimensional sampler counts")
        if any(
            t is not None and t.dtype not in (torch.int32, torch.int64)
            for t in (num_accepted_tokens, state_indices, query_start_loc, request_indices, num_computed_tokens)
        ):
            raise ValueError("GDN RecoverSSM requires integer request metadata")
        device = self.layer_caches[0].checkpoint.device
        if any(t.device != device for t in (num_accepted_tokens, state_indices, query_start_loc)):
            raise ValueError("GDN RecoverSSM commit tensors must share the cache device")
        if request_indices is not None and request_indices.device != device:
            raise ValueError("GDN RecoverSSM sampler mapping must be on the cache device")
        if block_table is not None and num_computed_tokens is not None:
            if block_table.device != device or num_computed_tokens.device != device:
                raise ValueError("GDN RecoverSSM align metadata must be on the cache device")
            if request_indices is None and (block_table.shape[0] < batch or num_computed_tokens.numel() < batch):
                raise ValueError("GDN RecoverSSM align metadata must cover the sampler rows")
        if request_indices is not None and request_indices.device.type == "cpu":
            limit = num_accepted_tokens.numel()
            if block_table is not None and num_computed_tokens is not None:
                limit = min(limit, block_table.shape[0], num_computed_tokens.numel())
            if any(not 0 <= row < limit for row in request_indices[:batch].tolist()):
                raise ValueError("GDN RecoverSSM mapping exceeds sampler metadata")
        if not batch:
            return

        if self.use_fused_replayssm:
            if block_table is not None:
                raise ValueError("GDN Fused ReplaySSM does not support align/prefix-caching mode")
            plan = self.commit_plan
            prepare_commit_plan(
                num_accepted_tokens,
                state_indices,
                query_start_loc,
                plan.commit_lens,
                plan.state_commit_lens,
                plan.boundary_commit_lens,
                plan.final_state_indices,
                plan.boundary_state_indices,
                plan.boundary_recovery_lens,
                spec_query_len=self.spec_query_len,
                null_block_id=gdn_ops.NULL_BLOCK_ID,
                request_indices=request_indices,
                block_table=None,
                num_computed_tokens=None,
                mamba_block_size=None,
            )
            if commit_conv:
                compact_conv_state(
                    self.layer_caches[0].conv,
                    self._conv_cache_address_stride_table[0],
                    self._conv_cache_address_stride_table[1],
                    self._conv_cache_address_stride_table[2],
                    self._conv_cache_address_stride_table[3],
                    state_indices,
                    plan.commit_lens,
                    plan.final_state_indices,
                    plan.boundary_state_indices,
                    plan.boundary_recovery_lens,
                    conv_history_len=self.conv_history_len,
                    align_mode=False,
                    dim_stride=self.conv_shared_dim_stride,
                    null_block_id=gdn_ops.NULL_BLOCK_ID,
                )
            gdn_fused_replayssm_record_commit(
                self._fused_layers,
                tuple(c.checkpoint for c in self.layer_caches),
                state_indices,
                plan.commit_lens,
                spec_query_len=self.spec_query_len,
            )
            return

        gdn_ops.gdn_recoverssm_commit(
            self,
            num_accepted_tokens,
            state_indices,
            query_start_loc,
            request_indices=request_indices,
            block_table=block_table,
            num_computed_tokens=num_computed_tokens,
            mamba_block_size=mamba_block_size,
            commit_conv=commit_conv,
        )


def prepare_gdn_recoverssm(vllm_config: Any, kv_cache_config: Any) -> None:
    """Bind the final GDN cache views while the worker warmup registry is active."""
    if uses_gdn_fused_replayssm(vllm_config) or not gdn_ops.uses_tilelang_gdn_recovery(vllm_config):
        return
    forward_ctx = vllm_config.compilation_config.static_forward_context
    window = int(vllm_config.speculative_config.num_speculative_tokens) + 1
    for group in kv_cache_config.kv_cache_groups:
        layers = [
            forward_ctx[name]
            for name in group.layer_names
            if name in forward_ctx and getattr(forward_ctx[name], "use_gdn_recoverssm", False)
        ]
        if not layers or not getattr(layers[0], "kv_cache", None):
            continue
        caches = tuple(GDNRecoverSSMLayerCache.from_layer(layer) for layer in layers)
        gdn_ops.register_gdn_warmup(
            vllm_config,
            group.block_size if hasattr(group, "block_size") else group.kv_cache_spec.block_size,
            layers,
            caches,
            window,
            _validate_layer_caches(caches, window),
            _get_shared_conv_dim_stride(caches),
        )
