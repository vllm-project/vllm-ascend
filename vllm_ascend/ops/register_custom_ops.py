import torch
import torch_npu
from vllm.distributed import (
    get_dp_group,
    get_ep_group,
    get_pcp_group,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType, get_moe_comm_type_for_layer
from vllm_ascend.ops.rotary_embedding import rope_forward_oot
from vllm_ascend.ops.triton.muls_add import muls_add_triton



_QWEN4_RL_ALIGNMENT = __import__("os").environ.get("QWEN4_RL_ALIGNMENT") == "1"

def _get_ep_local_sizes(dp_metadata, ep_group) -> list[int] | None:
    """Return the SP token layout when the MoE runner installed it."""
    if dp_metadata is None:
        return None

    try:
        local_sizes = dp_metadata.get_chunk_sizes_across_dp_rank()
    except (AssertionError, AttributeError):
        return None

    if local_sizes is None:
        return None
    if len(local_sizes) != ep_group.world_size:
        pcp_size = get_pcp_group().world_size
        dp_size = get_dp_group().world_size
        if len(local_sizes) * pcp_size != ep_group.world_size or len(local_sizes) % dp_size:
            return None
        sp_size = len(local_sizes) // dp_size
        # Upstream describes DP x SP; EP ranks are ordered DP x PCP x TP.
        local_sizes = [
            size
            for dp_rank in range(dp_size)
            for _ in range(pcp_size)
            for size in local_sizes[dp_rank * sp_size : (dp_rank + 1) * sp_size]
        ]
    return [int(size) for size in local_sizes]


def _pad_to_ep_local_size(x: torch.Tensor, max_local_size: int) -> torch.Tensor:
    """Make an EP all-gather input have the same first dimension on every rank."""
    if x.shape[0] == max_local_size:
        return x

    padded = x.new_zeros((max_local_size, *x.shape[1:]))
    copy_size = min(x.shape[0], max_local_size)
    padded[:copy_size].copy_(x[:copy_size])
    return padded


def _maybe_all_gather_and_maybe_unpad_impl(x: torch.Tensor) -> torch.Tensor:
    """EP communication only: EP all_gather followed by unpad according to the DP token distribution."""
    input_tensor = x
    forward_context = get_forward_context()
    dp_metadata = forward_context.dp_metadata
    ep_group = get_ep_group()
    local_sizes = _get_ep_local_sizes(dp_metadata, ep_group)
    if local_sizes is not None:
        max_local_size = max(local_sizes)
        # all_gather requires equal-length inputs on every rank: pad to
        # max_local_size first, then trim back to each rank's real local size.
        x = _pad_to_ep_local_size(x, max_local_size)
    x = ep_group.all_gather(x, 0)
    # Copy a single-rank result before any trimming, which can return a view of it.
    if x is input_tensor:
        x = x.clone(memory_format=torch.contiguous_format)
    if dp_metadata is not None:
        if local_sizes is not None:
            # Uniform SP layout (ceil-div + repeat_interleave, the common
            # SP-MoE case): every rank holds the same token count, so the
            # gathered rows are already the global tokens in EP rank order
            # and the re-assembly below would be an identity copy — run it
            # only for genuinely uneven layouts.
            if not all(size == local_sizes[0] for size in local_sizes):
                max_local_size = max(local_sizes)
                x = x.view(len(local_sizes), max_local_size, *x.shape[1:])
                x = torch.cat([x[idx, :size] for idx, size in enumerate(local_sizes)], dim=0)
        else:
            dp_size = get_dp_group().world_size
            num_tokens_across_dp_cpu = dp_metadata.num_tokens_across_dp_cpu
            if dp_size == 1:
                # FlashComm topology (DP=1 + MoE sequence parallelism): the
                # gathered tensor already holds the global tokens in EP rank
                # order, so trimming the SP tail padding needs no copy.
                x = x[: int(num_tokens_across_dp_cpu[0])]
            else:
                result = torch.empty((num_tokens_across_dp_cpu.sum(), *x.shape[1:]), device=x.device, dtype=x.dtype)
                x = x.view(dp_size, _EXTRA_CTX.padded_length, *x.shape[1:])
                offset = 0
                for idx in range(dp_size):
                    num_tokens_dp = int(num_tokens_across_dp_cpu[idx])
                    result[offset : offset + num_tokens_dp] = x[idx, :num_tokens_dp]
                    offset += num_tokens_dp
                x = result

    return x


def _maybe_pad_and_reduce(x: torch.Tensor) -> torch.Tensor:
    """EP communication only: pad according to the DP token distribution, then EP reduce_scatter."""
    forward_context = get_forward_context()

    dp_metadata = forward_context.dp_metadata
    if dp_metadata is None:
        return get_ep_group().reduce_scatter(x, 0)

    ep_group = get_ep_group()
    local_sizes = _get_ep_local_sizes(dp_metadata, ep_group)
    if local_sizes is not None:
        # Non-uniform layout: pad each rank's shard to the common length
        # before the collective, then trim the result back to this rank's
        # original token count.
        if not all(size == local_sizes[0] for size in local_sizes):
            max_local_size = max(local_sizes)
            padded_x = x.new_zeros((len(local_sizes), max_local_size, *x.shape[1:]))
            offset = 0
            for idx, size in enumerate(local_sizes):
                padded_x[idx, :size] = x[offset : offset + size]
                offset += size
            reduced = ep_group.reduce_scatter(padded_x.view(-1, *x.shape[1:]), 0)
            # The collective needs equal-sized chunks, while the next
            # sequence-parallel layer expects this rank's original token count.
            return reduced[: local_sizes[ep_group.rank_in_group]]
        # Uniform SP layout: x is already the (world_size * max_local_size,
        # ...) buffer that reduce_scatter consumes, and the per-rank trim
        # above would be a no-op — skip the identity pad/rebuild.
        return ep_group.reduce_scatter(x, 0)

    # Pad each DP shard back to the common length before EP reduce-scatter.
    dp_size = get_dp_group().world_size
    num_tokens_across_dp_cpu = dp_metadata.num_tokens_across_dp_cpu
    if dp_size == 1:
        # FlashComm topology (DP=1 + MoE sequence parallelism): all ranks hold
        # the same global token count, so only the SP tail needs padding
        # instead of rebuilding the full padded buffer.
        padded_length = _EXTRA_CTX.padded_length
        if x.shape[0] != padded_length:
            x = torch.nn.functional.pad(x, (0, 0) * (x.ndim - 1) + (0, padded_length - x.shape[0]))
        return ep_group.reduce_scatter(x, 0)

    padded_x = x.new_zeros((dp_size, _EXTRA_CTX.padded_length, *x.shape[1:]))
    offset = 0
    for idx in range(dp_size):
        num_tokens_dp = int(num_tokens_across_dp_cpu[idx])
        padded_x[idx, :num_tokens_dp] = x[offset : offset + num_tokens_dp]
        offset += num_tokens_dp

    return ep_group.reduce_scatter(padded_x.view(-1, *x.shape[1:]), 0)


def _maybe_pad_and_reduce_impl(x: torch.Tensor) -> torch.Tensor:
    output = _maybe_pad_and_reduce(x)
    # The single-rank bypass can return x, so give the custom op an independent output.
    return x.clone(memory_format=torch.contiguous_format) if output is x else output


def _routed_output_is_reduced(layer_name: str) -> bool:
    runner = get_forward_context().no_compile_layers[layer_name]
    is_sequence_parallel = runner.moe_config.is_sequence_parallel
    comm = get_moe_comm_type_for_layer(_EXTRA_CTX, layer_name)
    return comm in {
        MoECommType.MC2,
        MoECommType.ALLTOALL,
        MoECommType.FUSED_MC2,
    } or (comm == MoECommType.ALLGATHER and is_sequence_parallel)


def _tensor_model_parallel_all_reduce_inplace(tensor: torch.Tensor) -> None:
    tp_group = get_tp_group()
    if tp_group.world_size == 1:
        return
    comm = tp_group.device_communicator
    if comm is None or getattr(comm, "quantized_ar", None) is not None:
        reduced = tensor_model_parallel_all_reduce(tensor)
        if reduced is not tensor:
            tensor.copy_(reduced)
        return
    if _QWEN4_RL_ALIGNMENT:
        if (tp_group.world_size == 4 and tensor.dtype == torch.bfloat16
                and tensor.ndim == 2 and tensor.shape[1] == 2048 and tensor.shape[0] > 1024):
            for block in tensor.split(2048, dim=0):
                parts = block.split(1024, dim=0) if 1024 < block.shape[0] < 2048 else (block,)
                for part in parts:
                    torch.distributed.all_reduce(part, group=tp_group.device_group)
            return
    torch.distributed.all_reduce(tensor, group=tp_group.device_group)


def _maybe_all_reduce_tensor_model_parallel_impl(
    states: torch.Tensor,
    layer_name: str,
) -> None:
    """Reduce routed output in place only if dispatch has not already reduced it."""
    if _routed_output_is_reduced(layer_name):
        return
    runner = get_forward_context().no_compile_layers[layer_name]
    if getattr(runner, "_shared_gate_add_returns_reduced_output", False):
        # Shared-DP shard fusion reduced routed output inside _forward_impl.
        # Evaluate inside the opaque op, not while tracing the outer FX graph.
        # ACL capture records the selected collectives; ACL replay does not
        # re-run this Python branch. Its captured per-layer communication route
        # and static shared-fusion policy must therefore remain unchanged.
        return
    _tensor_model_parallel_all_reduce_inplace(states)


def _maybe_all_reduce_shared_expert_impl(
    shared_output: torch.Tensor,
    layer_name: str,
) -> None:
    """Reduce shared TP output in place when routed output is already reduced."""
    if not _routed_output_is_reduced(layer_name):
        return
    _tensor_model_parallel_all_reduce_inplace(shared_output)


def _maybe_all_gather_and_maybe_unpad_fake(x: torch.Tensor) -> torch.Tensor:
    forward_context = get_forward_context()
    ep_group = get_ep_group()
    local_sizes = _get_ep_local_sizes(forward_context.dp_metadata, ep_group)
    if local_sizes is not None:
        return torch.empty((sum(local_sizes), *x.shape[1:]), device=x.device, dtype=x.dtype)

    return torch.empty((x.shape[0] * ep_group.world_size, *x.shape[1:]), device=x.device, dtype=x.dtype)


def _maybe_pad_and_reduce_fake(x: torch.Tensor) -> torch.Tensor:
    forward_context = get_forward_context()
    ep_group = get_ep_group()
    local_sizes = _get_ep_local_sizes(forward_context.dp_metadata, ep_group)
    if local_sizes is not None:
        return torch.empty(
            (local_sizes[ep_group.rank_in_group], *x.shape[1:]),
            device=x.device,
            dtype=x.dtype,
        )

    return torch.empty((x.shape[0] // ep_group.world_size, *x.shape[1:]), device=x.device, dtype=x.dtype)


# TODO(Angazenn): The reason why we use a custom op to encapsulate npu_quantize
# is that aclnnAscendQuantV3(npu_quantize) use div_mode=False, while
# aclnnAddRmsNormQuantV2(npu_add_rms_norm_quant) use div_moe=True. We have to
# pass input_scale and input_scale_reciprocal at the same time to avoid redundant
# reciprocal calculation in fussion pass. We shall remove this once
# aclnnAddRmsNormQuantV2 supports div_moe=False.
def _quantize_impl(
    in_tensor: torch.Tensor, input_scale: torch.Tensor, input_scale_reciprocal: torch.Tensor, input_offset: torch.Tensor
) -> torch.Tensor:
    return torch_npu.npu_quantize(in_tensor, input_scale_reciprocal, input_offset, torch.qint8, -1, False)


def _quantize_impl_fake(
    in_tensor: torch.Tensor, input_scale: torch.Tensor, input_scale_reciprocal: torch.Tensor, input_offset: torch.Tensor
) -> torch.Tensor:
    return torch_npu.npu_quantize(in_tensor, input_scale_reciprocal, input_offset, torch.qint8, -1, False)


def _rope_forward_oot_impl_fake(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_size: int,
    rotary_dim: int,
    is_neox_style: bool = True,
    offsets: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if offsets is not None:
        raise NotImplementedError("Batched rotary embedding is currently not supported on NPU.")
    if out_dtype is not None and out_dtype != torch.float8_e4m3fn:
        raise NotImplementedError(f"Unsupported RoPE output dtype: {out_dtype}")
    return (
        torch.empty_like(query, dtype=out_dtype, memory_format=torch.contiguous_format),
        torch.empty_like(key, dtype=out_dtype, memory_format=torch.contiguous_format),
    )


def _muls_add_impl_fake(
    x: torch.Tensor,
    y: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="maybe_all_gather_and_maybe_unpad",
    op_func=_maybe_all_gather_and_maybe_unpad_impl,
    fake_impl=_maybe_all_gather_and_maybe_unpad_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="maybe_pad_and_reduce",
    op_func=_maybe_pad_and_reduce_impl,
    fake_impl=_maybe_pad_and_reduce_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="maybe_all_reduce_tensor_model_parallel",
    op_func=_maybe_all_reduce_tensor_model_parallel_impl,
    fake_impl=lambda states, layer_name: None,
    mutates_args=["states"],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="maybe_all_reduce_shared_expert",
    op_func=_maybe_all_reduce_shared_expert_impl,
    fake_impl=lambda shared_output, layer_name: None,
    mutates_args=["shared_output"],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="quantize",
    op_func=_quantize_impl,
    fake_impl=_quantize_impl_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="npu_rotary_embedding",
    op_func=rope_forward_oot,
    fake_impl=_rope_forward_oot_impl_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="muls_add",
    op_func=muls_add_triton,
    fake_impl=_muls_add_impl_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
