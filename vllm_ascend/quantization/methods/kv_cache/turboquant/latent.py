# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM signed Hadamard/codebook flow with the ops-nn TurboQuant ABI."""

import math
from collections.abc import Callable
from functools import cache, lru_cache
from importlib import import_module

import numpy as np
import torch

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE

from . import HEAD_DIM

# The historical DeepSeek V4 Lloyd-Max codebook was trained from 400,000
# standard-normal samples using the same seed-0 RNG as the Hadamard signs.
# Consume exactly that many samples to preserve the rotation sequence with
# the fixed codebook; this is a compatibility constant, not a tuning parameter.
_LEGACY_LLOYD_MAX_SAMPLE_COUNT = 400_000


@lru_cache
def _get_turbo_quant_op() -> Callable:
    try:
        import_module("cann_ops_nn")
        return torch.ops.cann_ops_nn.turbo_quant
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("DeepSeek V4 TurboQuant requires TurboQuant from a matching ops-nn package.") from exc


CENTROIDS = (
    -0.12091285,
    -0.09111122,
    -0.07112455,
    -0.05513602,
    -0.04132067,
    -0.02874970,
    -0.01700489,
    -0.00568677,
    0.00547294,
    0.01680406,
    0.02857605,
    0.04108622,
    0.05492980,
    0.07101817,
    0.09115373,
    0.12037795,
)


def unpack_dsa_tq4(packed: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    """Dequantize packed TurboQuant rows back to the rotated latent.

    ``packed`` holds ``[..., code_bytes + 2]`` bytes: one byte per pair of
    4-bit Lloyd-Max codes followed by the FP16 scale ``s_t``. Byte ``j``
    carries ``codes[2j]`` in its low nibble and ``codes[2j + 1]`` in its high
    nibble (the layout ``compress`` packs and the fused TurboQuant channel
    reads), so the dims interleave rather than split into halves.

    Element ``2j`` is ``centroids[low]`` and ``2j + 1`` is ``centroids[high]``,
    both scaled by ``s_t``. Pure torch with no ops-nn dependency, so the
    geometry and the round trip stay testable on CPU without an NPU.
    """
    code_bytes = int(packed.shape[-1]) - 2
    if code_bytes <= 0 or code_bytes % 2:
        raise ValueError(f"TurboQuant row width must be 2 + an even byte count, got {packed.shape[-1]}")
    # int32 keeps both the codes and the gather indices at half the int64
    # footprint, which matters at one gather per layer per decode step.
    codes = packed[..., :code_bytes].to(torch.int32)
    low = codes & 0x0F
    high = (codes >> 4) & 0x0F
    scale = packed[..., code_bytes:].contiguous().view(torch.float16).to(torch.float32)
    low_value = centroids[low] * scale
    high_value = centroids[high] * scale
    interleaved = torch.stack((low_value, high_value), dim=-1)
    return interleaved.reshape(*packed.shape[:-1], 2 * code_bytes)


class TurboQuantLatent:
    """Initialize before graph capture.

    ``legacy_hadamard`` selects the historical post-Lloyd-Max rotation sequence
    with shared transforms and fused NPU packing. The default retains the SFA
    initialization and packing path.
    """

    def __init__(self, *, legacy_hadamard: bool = False):
        self._legacy_hadamard = legacy_hadamard
        self.inverse_rotation: torch.Tensor | None = None
        self.rotation: torch.Tensor | None = None
        self.centroids: torch.Tensor | None = None
        self.norm_lut: torch.Tensor | None = None
        self.centroid_consts: tuple[float, ...] | None = None

    def _initialize(self, device):
        if self.rotation is not None:
            if self.rotation.device != device:
                raise RuntimeError("TurboQuant transform cannot move devices after initialization")
            return
        if self._legacy_hadamard:
            self.rotation, self.inverse_rotation, self.centroids, self.norm_lut = _get_legacy_transforms(device)
        else:
            self._initialize_transforms(device)
        if self.centroid_consts is None:
            assert self.centroids is not None
            self.centroid_consts = tuple(float(v) for v in self.centroids.detach().to("cpu").tolist())

    def _initialize_transforms(self, device):
        h = np.ones((1, 1), dtype=np.float32)
        while h.shape[0] < HEAD_DIM:
            h = np.block([[h, h], [h, -h]])
        rng = np.random.default_rng(0)
        if self._legacy_hadamard:
            # Historical DSV4 code drew Lloyd-Max training samples before the
            # signs. Preserve that sequence even though the codebook is fixed.
            rng.standard_normal(_LEGACY_LLOYD_MAX_SAMPLE_COUNT)
        signs = rng.choice([-1.0, 1.0], HEAD_DIM).astype(np.float32)
        self.rotation = torch.tensor(signs[:, None] * h / math.sqrt(HEAD_DIM), device=device)
        self.centroids = torch.tensor(CENTROIDS, dtype=torch.float32, device=device)
        cent = np.asarray(CENTROIDS, dtype=np.float32)
        codes = np.arange(256)
        self.norm_lut = torch.tensor(cent[codes & 15] ** 2 + cent[codes >> 4] ** 2, device=device)

    def forward(self, x):
        self._initialize(x.device)
        rotation = self.rotation
        assert rotation is not None
        return (x.float().reshape(-1, HEAD_DIM) @ rotation).to(x.dtype).reshape(x.shape)

    def inverse(self, x):
        self._initialize(x.device)
        rotation = self.rotation
        assert rotation is not None
        inverse_rotation = self.inverse_rotation if self._legacy_hadamard else rotation.T
        assert inverse_rotation is not None
        return (x.float().reshape(-1, HEAD_DIM) @ inverse_rotation).to(x.dtype).reshape(x.shape)

    def unpack(self, packed):
        """Expand 258B TurboQuant rows back into rotated latents.

        Exact inverse of the byte layout :meth:`compress` writes: one nibble
        pair per byte (``codes[2j]`` in the low nibble, ``codes[2j + 1]`` in
        the high one) followed by the FP16 scale. The result stays in the
        rotated basis the operator consumes; call :meth:`inverse` on the
        attention output, not here.
        """
        self._initialize(packed.device)
        centroids = self.centroids
        assert centroids is not None
        return unpack_dsa_tq4(packed, centroids)

    def compress(self, x):
        self._initialize(x.device)
        rotation = self.rotation
        centroids = self.centroids
        norm_lut = self.norm_lut
        assert rotation is not None
        assert centroids is not None
        assert norm_lut is not None
        rotated = (x.float().reshape(-1, HEAD_DIM) @ rotation).contiguous()
        packed, norm = _get_turbo_quant_op()(rotated, centroids)
        # ops-nn returns the original norm. MixedQuantSparseFlashMla multiplies
        # centroids by scale directly; retain the old DS norm correction here.
        if self._legacy_hadamard and packed.device.type == "npu":
            from vllm_ascend.ops.triton.turboquant_finalize import turboquant_finalize

            return turboquant_finalize(packed, norm, norm_lut)
        selected_norm = norm_lut[packed.long()].sum(-1).sqrt()
        scale = (norm.float() / selected_norm).to(torch.float16)
        return torch.cat((packed, scale.view(torch.uint8).reshape(-1, 2)), dim=-1).unsqueeze(1)


def unpack_c8_kv(packed, tile_size=SFA_QSFA_TILE_SIZE):
    """Decode the existing SFA C8 ABI, retaining BF16 RoPE and FP32 scales."""
    rope_dim = 64
    if tile_size <= 0 or HEAD_DIM % tile_size:
        raise ValueError("Invalid SFA INT8 quantization tile size")
    scale_count = HEAD_DIM // tile_size
    rope_end = HEAD_DIM + rope_dim * 2
    if (packed.dtype != torch.int8
            or packed.shape[-1] != rope_end + scale_count * 4):
        raise ValueError("Invalid SFA INT8 cache layout")
    rows = packed.reshape(-1, packed.shape[-1])
    scales = rows[:, rope_end:].contiguous().view(torch.float32)
    nope = (rows[:, :HEAD_DIM].float().reshape(-1, scale_count, tile_size)
            * scales.unsqueeze(-1)).reshape(-1, HEAD_DIM).bfloat16()
    rope = rows[:, HEAD_DIM:rope_end].contiguous().view(torch.bfloat16)
    return nope, rope


def pack_c8_kv(packed, quantizer):
    """Convert a bounded C8 chunk using the unchanged TurboQuant quantizer."""
    return pack_bf16_kv(*unpack_c8_kv(packed), quantizer)


def pack_bf16_c8(nope, rope, tile_size=SFA_QSFA_TILE_SIZE):
    """Pack BF16 SFA latent into the existing C8 ABI (int8 nope + bf16 rope + fp32 scales)."""
    import torch_npu

    if tile_size <= 0 or HEAD_DIM % tile_size:
        raise ValueError("Invalid SFA INT8 quantization tile size")
    k_nope, knope_scale = torch_npu.npu_dynamic_block_quant(
        nope.reshape(-1, 1, HEAD_DIM),
        dst_type=torch.int8,
        row_block_size=1,
        col_block_size=tile_size,
    )
    k_nope = k_nope.view(-1, HEAD_DIM)
    k_rope = rope.reshape(-1, 64).contiguous().view(torch.int8)
    scales = knope_scale.to(torch.float32).view(-1, HEAD_DIM // tile_size).contiguous().view(torch.int8)
    return torch.cat((k_nope, k_rope, scales), dim=-1)


def pack_bf16_kv(nope, rope, quantizer):
    """Pack GLM BF16 KV identically for the colocated mirror and P/D export."""
    rows = quantizer.compress(nope.reshape(-1, HEAD_DIM)).reshape(-1, HEAD_DIM // 2 + 2)
    scale = rows[:, HEAD_DIM // 2:].contiguous().view(torch.float16).reshape(-1, 1)
    rope = (rope.reshape(-1, 64).float() / (scale.float() + 1e-20)).bfloat16()
    return torch.cat((rows[:, :HEAD_DIM // 2], rope.view(torch.uint8), rows[:, HEAD_DIM // 2:]), -1)


@cache
def _get_legacy_transforms(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Share read-only tensors across DSV4 layers, initialized before graph
    # capture. SFA keeps its original per-layer initialization and math path.
    store = TurboQuantLatent(legacy_hadamard=True)
    store._initialize_transforms(device)
    assert store.rotation is not None
    assert store.centroids is not None
    assert store.norm_lut is not None
    return store.rotation, store.rotation.T.contiguous(), store.centroids, store.norm_lut
