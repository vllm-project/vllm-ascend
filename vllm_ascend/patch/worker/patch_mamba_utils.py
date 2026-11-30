# mypy: ignore-errors

import torch
from vllm.v1.worker import mamba_utils

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.batch_memcpy import batch_memcpy_kernel
from vllm_ascend.ops.triton.mamba.aligned_indices import compute_aligned_state_indices
from vllm_ascend.ops.triton.mamba.postprocess import postprocess_mamba_fused_kernel

# Upstream uses 16 temporal-copy tiles to saturate H100/GB200. K3 already
# exposes 138 independent state programs per request, while Triton-Ascend
# flattens all grid dimensions into a coreDim that cannot exceed 65535. Keep
# the pre-tiling launch shape on Ascend: it has enough state-level parallelism
# and remains valid at the configured request limit (for example,
# 32 * 138 * 1 instead of 32 * 138 * 16).
#
# Consumed by the V2 Mamba-Hybrid state, which reads ``_TEMPORAL_TILES`` and
# ``precopy_mamba_align_fused_kernel`` off this module at call time (the precopy
# kernel itself is rebound by ``patch_triton.py``), and launches
# ``postprocess_mamba_fused_kernel`` from
# ``MambaSpecDecodeGPUContext.run_fused_postprocess_align``.
mamba_utils._TEMPORAL_TILES = 1


_upstream_aligned_state_indices = mamba_utils.MambaSpecDecodeGPUContext.compute_aligned_state_indices


def _compute_aligned_state_indices(self, seq_lens: torch.Tensor, num_reqs: int) -> torch.Tensor:
    if seq_lens.device.type != "npu":
        return _upstream_aligned_state_indices(self, seq_lens, num_reqs)
    return compute_aligned_state_indices(self, seq_lens, num_reqs)


mamba_utils.MambaSpecDecodeGPUContext.compute_aligned_state_indices = _compute_aligned_state_indices

_upstream_initialize_from_forward_context = mamba_utils.MambaSpecDecodeGPUContext.initialize_from_forward_context


def _initialize_from_forward_context(
    self,
    kv_cache_config,
    forward_context,
    mamba_state_copy_funcs,
    block_tables,
    aligned_index_block_tables=None,
):
    if not self.is_initialized:
        # These are persistent tensors whose contents are refreshed in place.
        # Keep the batch-row-ordered gather tables separate from the
        # request-slot-ordered state-copy tables; their rows are not
        # interchangeable when speculative requests have multiple slots.
        self.aligned_index_block_tables = aligned_index_block_tables or block_tables
    return _upstream_initialize_from_forward_context(
        self,
        kv_cache_config,
        forward_context,
        mamba_state_copy_funcs,
        block_tables,
        aligned_index_block_tables,
    )


mamba_utils.MambaSpecDecodeGPUContext.initialize_from_forward_context = _initialize_from_forward_context


def _can_launch_triton_batch_memcpy() -> bool:
    return get_current_hardware_profile().supports(HardwareCapability.TRITON_BATCH_MEMCPY)


def _batch_memcpy_triton(src_ptrs, dst_ptrs, sizes):
    batch = src_ptrs.shape[0]
    assert dst_ptrs.shape[0] == batch
    assert sizes.shape[0] == batch
    # using larger block_size to accelerate copy.
    BLOCK_SIZE = 8192
    batch_memcpy_kernel[(batch,)](src_ptrs, dst_ptrs, sizes, BLOCK_SIZE=BLOCK_SIZE)


# Upstream's batch_memcpy_kernel fails to lower on Ascend. The port above keeps
# the same signature and raw-pointer semantics, so do_mamba_copy_block and any
# other caller reached through the module attribute pick it up unchanged.
if _can_launch_triton_batch_memcpy():
    mamba_utils.batch_memcpy_kernel = batch_memcpy_kernel
    mamba_utils.batch_memcpy = _batch_memcpy_triton
    mamba_utils.postprocess_mamba_fused_kernel = postprocess_mamba_fused_kernel
