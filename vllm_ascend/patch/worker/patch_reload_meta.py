# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from functools import wraps

import torch
from vllm.model_executor.model_loader.reload import meta


def install() -> None:
    original = meta.materialize_meta_tensor
    if getattr(original, "_ascend_e8m0_patched", False):
        return

    @wraps(original)
    def materialize_meta_tensor(meta_tensor: torch.Tensor) -> torch.Tensor:
        # The active device context selects the destination, including CPU staging.
        if meta_tensor.dtype != torch.float8_e8m0fnu or torch.get_default_device().type != "npu":
            return original(meta_tensor)

        # TODO: Remove this byte-view workaround once aclnnInplaceZero accepts
        # E8M0 on Ascend 950 (EZ1001). vLLM zeroes the allocation before returning it.
        tensor = torch.empty_strided(
            size=tuple(meta_tensor.size()),
            stride=tuple(meta_tensor.stride()),
            dtype=meta_tensor.dtype,
            requires_grad=False,
        )
        tensor.view(torch.uint8).zero_()
        tensor.__class__ = meta_tensor.__class__
        tensor.__dict__ = meta_tensor.__dict__.copy()
        return tensor

    materialize_meta_tensor._ascend_e8m0_patched = True  # type: ignore[attr-defined]
    meta.materialize_meta_tensor = materialize_meta_tensor


install()
