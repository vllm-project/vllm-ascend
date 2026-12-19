# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional flashinfer-ascend fused chunk-32 KDA prefill for GLM-5.3-Flash.

``glm.flash_kda`` is an AOT-only model operator: it must ship in the installed
``flashinfer_ascend`` wheel. This module stays importable without flashinfer
and torch_npu; both are imported lazily at call time. The default
``kda_prefill_backend=auto`` never reaches this path, and an explicit
``flashinfer`` request that cannot serve the layer fails fast at layer init
instead of silently detouring to different numerics.
"""

from collections.abc import Sequence

import torch
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

_FLASHINFER_KDA_OP = "glm.flash_kda"
FLASHINFER_KDA_MAX_TOKENS = 131072
_FLASHINFER_KDA_HEADS = (4, 8)
_LOWER_BOUND_MIN = -5.0
# Probe result cached once per process: the wheel either carries the operator
# or it does not. Workers are single-threaded per rank, so no locking is needed.
_flashinfer_kda_probed: bool | None = None


def _flashinfer_kda_operator_present() -> bool:
    global _flashinfer_kda_probed
    if _flashinfer_kda_probed is None:
        try:
            from flashinfer.operators.catalog import definition

            definition(_FLASHINFER_KDA_OP)
            _flashinfer_kda_probed = True
        except (ImportError, LookupError, RuntimeError, ValueError):
            # Missing wheel, missing operator, or a catalog that fails to load.
            _flashinfer_kda_probed = False
    return _flashinfer_kda_probed


def unavailable_reasons(heads: int, lower_bound: float | None) -> tuple[str, ...]:
    """Return why the flashinfer-ascend KDA prefill cannot serve this layer.

    An empty tuple means the backend is usable. Only static properties are
    checked: the SoC capability, the operator's head and gate contracts, and
    whether the installed wheel carries the operator.
    """
    reasons: list[str] = []
    profile = get_current_hardware_profile()
    if not profile.supports(HardwareCapability.FLASHINFER_KDA_PREFILL):
        reasons.append("this SoC has no flashinfer-ascend KDA prefill capability")
    if heads not in _FLASHINFER_KDA_HEADS:
        reasons.append(f"glm.flash_kda requires 4 or 8 heads, got {heads}")
    if lower_bound is None or not _LOWER_BOUND_MIN <= lower_bound < 0.0:
        reasons.append("glm.flash_kda requires a bounded KDA gate in [-5.0, 0.0)")
    if not _flashinfer_kda_operator_present():
        reasons.append("the installed flashinfer-ascend wheel has no glm.flash_kda operator")
    return tuple(reasons)


def resolve_flashinfer_kda_prefill(requested_backend: str, heads: int, lower_bound: float | None) -> bool:
    """Resolve at layer init whether KDA prefill uses flashinfer-ascend.

    ``auto`` and ``triton`` keep the FLA NPU kernels without importing
    flashinfer. An explicit ``flashinfer`` request that cannot serve the
    layer raises instead of silently falling back to different numerics.
    """
    if requested_backend != "flashinfer":
        return False
    reasons = unavailable_reasons(heads, lower_bound)
    if reasons:
        raise ValueError("kda_prefill_backend=flashinfer cannot serve this GLM KDA layer: " + "; ".join(reasons))
    logger.info_once(
        "GLM KDA prefill uses the flashinfer-ascend glm.flash_kda operator: "
        "fused chunk-32 with in-kernel Q/K L2 norm, beta sigmoid and bounded gate."
    )
    return True


def chunk_kda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: Sequence[int],
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    lower_bound: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one fused chunk-32 KDA prefill; return (attn_out, final_state).

    Mirrors ``run_chunk_kda`` with the operator's own contract: q/k/v stay
    BF16 ``[1, T, H, 128]``; the gate and beta logits are cast to FP32 here
    and the kernel applies sigmoid(beta) and the bounded gate itself, so the
    caller must not pre-sigmoid beta; ``state_v_first`` matches the VK
    recurrent-cache layout. cu_seqlens metadata is consumed on the host, so
    the call must stay in the eager KDA region, never inside a replayed graph.
    """
    import flashinfer
    import torch_npu

    def _nd(tensor: torch.Tensor) -> torch.Tensor:
        """Return ``tensor`` as a contiguous tensor in the ACL ND format.

        The format tag belongs to the storage, not the shape: a ``reshape`` view
        of a 4-D NCHW parameter stays NCHW (format 0), so rank says nothing
        about it. The operator rejects every input that is not ND, and casting
        is the only way to give such a view an ND buffer.
        """
        if tensor.device.type != "npu":
            return tensor.contiguous()
        tensor = tensor.contiguous()
        if int(torch_npu.get_npu_format(tensor)) != int(torch_npu.Format.ND):
            tensor = torch_npu.npu_format_cast(tensor, torch_npu.Format.ND)
        return tensor

    cu = torch.tensor(tuple(cu_seqlens), dtype=torch.int64, device=q.device)
    return flashinfer.glm.flash_kda(
        _nd(q),
        _nd(k),
        _nd(v),
        _nd(raw_gate.float()),
        _nd(raw_beta.float()),
        _nd(a_log.reshape(-1)),
        _nd(dt_bias.reshape(-1)),
        initial_state=_nd(initial_state),
        cu_seqlens=_nd(cu),
        scale=q.shape[-1] ** -0.5,
        lower_bound=lower_bound,
        state_v_first=True,
        output_final_state=True,
        backend="ascendc",
    )
