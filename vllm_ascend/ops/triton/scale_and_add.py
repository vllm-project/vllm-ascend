import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num


@triton.jit
def scale_and_add_kernel(
    x_ptr,  # *Pointer* to first input vector.
    y_ptr,  # *Pointer* to second input vector.
    output_ptr,  # *Pointer* to output vector.
    scale,  # Scale factor.
    n_elements,  # Size of the vector.
    n_blocks,  # Total number of blocks.
    BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
):
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    for block_id in range(pid, n_blocks, num_programs):
        block_start = block_id * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        output = x * scale + y
        tl.store(output_ptr + offsets, output, mask=mask)


def scale_and_add_triton(x: torch.Tensor, y: torch.Tensor, scale: float) -> torch.Tensor:
    if x.shape != y.shape:
        raise ValueError(f"Input tensors must have the same shape, got {x.shape} and {y.shape}.")
    if x.dtype != y.dtype:
        raise ValueError(f"Input tensors must have the same dtype, got {x.dtype} and {y.dtype}.")
    # The kernel reads inputs via linear pointer offsets and does not consult
    # tensor strides, so non-contiguous inputs would silently compute on the
    # wrong elements. Reject them explicitly (raise, not assert) so the guard
    # survives `python -O` and surfaces misuse rather than returning a
    # numerically wrong result.
    if not x.is_contiguous():
        raise ValueError("x must be contiguous.")
    if not y.is_contiguous():
        raise ValueError("y must be contiguous.")
    hidden_size = x.shape[-1]

    n_elements = x.numel()
    output = torch.empty_like(x)

    # Determine the number of vector cores available
    num_cores = get_vectorcore_num()

    # Define block size
    BLOCK_SIZE = max(hidden_size // 2, 1024)

    # Calculate the number of programs to launch
    num_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_programs = min(num_blocks, num_cores)

    # Launch the Triton kernel
    scale_and_add_kernel[(num_programs,)](
        x,
        y,
        output,
        scale,
        n_elements,
        num_blocks,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return output
