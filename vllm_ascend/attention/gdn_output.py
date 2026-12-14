# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch


def grouped_spec_first(spec_mask_cpu: torch.Tensor, num_spec_reqs: int) -> bool | None:
    """Report the order of two contiguous request groups in the host partition plan."""
    if spec_mask_cpu[:num_spec_reqs].all().item():
        return True
    if spec_mask_cpu[-num_spec_reqs:].all().item():
        return False
    return None


def merge_mixed_gdn_output(
    out: torch.Tensor,
    spec: torch.Tensor,
    non_spec: torch.Tensor,
    spec_indices: torch.Tensor,
    non_spec_indices: torch.Tensor,
    spec_first: bool | None,
) -> None:
    if (
        spec_first is not None
        and out.size(0) == spec.size(1) + non_spec.size(1)
        and out.is_contiguous()
        and out.dtype == spec.dtype == non_spec.dtype
    ):
        # A source sharing storage with out could be overwritten by the first copy.
        destination = out.untyped_storage().data_ptr()
        if destination != spec.untyped_storage().data_ptr() and destination != non_spec.untyped_storage().data_ptr():
            first, second = (spec, non_spec) if spec_first else (non_spec, spec)
            split = first.size(1)
            out[:split].copy_(first.squeeze(0))
            out[split:].copy_(second.squeeze(0))
            return

    merged = non_spec.new_empty((1, out.size(0), *spec.shape[2:]))
    merged.index_copy_(1, spec_indices, spec)
    merged.index_copy_(1, non_spec_indices, non_spec)
    out.copy_(merged.squeeze(0))
