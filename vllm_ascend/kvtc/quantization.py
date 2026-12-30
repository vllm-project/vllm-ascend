"""Grouped native KVTC quantization with compact FP16 metadata.

The grouped reference uses NPU AntiQuant. A2 workers can fuse decode and packing. Wire format
is unchanged: packed payloads plus (q + offset) * scale metadata per token/group.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from .quant_layout import INT_TYPES, QuantLayout

logger = logging.getLogger(__name__)

DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "int8": torch.int8,
    "int4": torch.int32,
}


def require_npu_quantization():
    import torch_npu

    for name in ("npu_dynamic_quant_asymmetric", "npu_anti_quant"):
        if not hasattr(torch_npu, name):
            raise RuntimeError(f"Installed torch_npu is missing {name}")
    if not hasattr(torch, "quint4x2"):
        raise RuntimeError("Installed torch is missing quint4x2")
    return torch_npu


def allocate_quant_buffers(layout: QuantLayout, blocks: int, *, device, pin_memory=False):
    if blocks < 0:
        raise ValueError("blocks must be nonnegative")
    result = {
        dtype: torch.empty((blocks, count), dtype=DTYPES[dtype], device=device, pin_memory=pin_memory)
        for dtype, count in layout.payload_elements
    }
    if layout.metadata_count:
        shape = (blocks, layout.block_size, layout.metadata_count)
        for name in ("scales", "offsets"):
            result[name] = torch.empty(shape, dtype=torch.float16, device=device, pin_memory=pin_memory)
    return result


def buffer_prefix(buffers, blocks):
    return {name: tensor[:blocks] for name, tensor in buffers.items()}


def _validate_buffers(buffers, layout, blocks, device):
    shapes = {t: ((blocks, count), DTYPES[t]) for t, count in layout.payload_elements}
    if layout.metadata_count:
        for name in ("scales", "offsets"):
            shapes[name] = (
                (blocks, layout.block_size, layout.metadata_count),
                torch.float16,
            )
    if set(buffers) != set(shapes):
        raise ValueError(f"Payload fields differ: expected {tuple(shapes)}")
    for name, (shape, dtype) in shapes.items():
        tensor = buffers[name]
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != dtype
            or tensor.device != device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"Invalid {name} payload; expected {shape}, {dtype}, {device}, contiguous")


def _repair_constant_rows(values, q, scale, offset):
    """Repair native zero-range rows before FP16 metadata conversion.

    Native offset uses q=round(x/scale+offset); the wire negates it.
    Exact equality is deliberate: near-constant rows must not be collapsed.
    Device-only operations; no .item(), CPU copy or host branch on tensors.
    Constant magnitudes must fit FP16, as required by scale=1 wire encoding.
    This is not a general fix for FP16 metadata range loss on other rows.
    """
    first = values[:, :1]
    constant = (values == first).all(dim=-1)
    shape = q.shape
    q = q.reshape(values.shape[0], -1).masked_fill(constant[:, None], 0)
    scale = torch.where(constant, 1.0, scale.reshape(-1).float())
    offset = torch.where(constant, -first.reshape(-1).float(), offset.reshape(-1).float())
    return q.reshape(shape), scale, offset


class QuantCodec:
    """One grouped codec per immutable K or V layout, bound to one NPU."""

    def __init__(self, layout: QuantLayout, device):
        self.layout = layout
        self._fused = None
        # Consecutive groups can share one strided payload write. Retain the
        # general grouped encoder for interleaved calibration schemas.
        self._buckets = tuple(tuple(layout.groups[i] for i in ids) for ids in layout.buckets)
        self._ordered = all(ids[-1] - ids[0] + 1 == len(ids) for ids in layout.buckets)
        self.device = torch.device(device)
        if self.device.type != "npu":
            raise ValueError("QuantCodec requires an NPU device")
        if self.device.index is None:
            self.device = torch.device("npu", torch.npu.current_device())
        self.native = require_npu_quantization()
        self.unit_scale = torch.ones(1, dtype=torch.float32, device=self.device)

        # Expand per-token metadata with a feature-sized index shared by all
        # blocks. Floating groups use one extra identity column.
        self._identity = any(g.dtype not in INT_TYPES for g in layout.groups)
        self._columns = torch.tensor(
            [
                g.metadata_index if g.metadata_index is not None else layout.metadata_count
                for g in layout.groups
                for _ in range(g.size)
            ],
            device=self.device,
            dtype=torch.int32,
        )

    @torch.inference_mode()
    def initialize_fused(self):
        """Compile once during worker startup and compare against native CANN."""
        layout = self.layout
        widths = {"int4": (8, 16, 64, 256, 1024), "int8": (16, 64, 256), "bfloat16": (2,)}
        if (
            not self._ordered
            or layout.block_size != 128
            or "int4" not in dict(layout.payload_elements)
            or any(g.size not in widths.get(g.dtype, ()) for g in layout.groups)
        ):
            return
        from vllm.triton_utils import HAS_TRITON

        if not HAS_TRITON:
            return

        from vllm_ascend.device.device_config import get_ascend_device_type
        from vllm_ascend.device.hardware import AscendDeviceType

        if get_ascend_device_type() != AscendDeviceType.A2:
            return

        # No model RNG consumption. Include both constant and varying rows.
        x = torch.arange(2 * layout.block_size * layout.gemm_dim, dtype=torch.int32, device="cpu")
        x = ((x % 127) - 63).bfloat16().view(2, layout.block_size, layout.gemm_dim)
        x[:, 0] = 1.5
        x = x.to(self.device)
        ref = self.quantize(x)
        expected = self.dequantize(ref)
        try:
            from vllm_ascend.ops.triton.kvtc_codec import FusedCodec

            self._fused = FusedCodec(layout, self.device)
            candidate = self.quantize(x)
            decoded = self.dequantize(ref)
            for name in ref:
                torch.testing.assert_close(
                    candidate[name].cpu().view(torch.uint8), ref[name].cpu().view(torch.uint8), rtol=0, atol=0
                )
            torch.testing.assert_close(decoded.cpu(), expected.cpu(), rtol=0, atol=0)
        except Exception:
            self._fused = None
            logger.warning("KVTC fused codec unavailable, using native grouped codec", exc_info=True)
        else:
            logger.info("KVTC fused codec ready for %d features", layout.feature_count)

    def _can_fuse(self, x, buffers):
        # The kernels use signed 32-bit element offsets into aligned staging tensors.
        return (
            self._fused is not None
            and x.numel() < 2**31
            and x.storage_offset() == 0
            and all(t.storage_offset() == 0 for t in buffers.values())
        )

    @torch.inference_mode()
    def quantize(self, x, *, out=None):
        self._check_input(x)
        n = x.shape[0]
        if out is None:
            out = allocate_quant_buffers(self.layout, n, device=self.device)
        _validate_buffers(out, self.layout, n, self.device)
        if n:
            self._quantize_grouped(x, out)
        return out

    @torch.inference_mode()
    def dequantize(self, buffers, *, out=None):
        n = next(iter(buffers.values())).shape[0]
        layout = self.layout
        _validate_buffers(buffers, layout, n, self.device)
        if out is None:
            out = torch.empty((n, layout.block_size, layout.gemm_dim), device=self.device, dtype=torch.bfloat16)
        self._check_input(out)
        if out.shape[0] != n:
            raise ValueError("Incorrect output batch size")
        if n:
            if self._can_fuse(out, buffers):
                self._fused.decode(buffers, out)
            else:
                self._dequantize_grouped(buffers, out)
        return out

    def validate_native_unpack(self):
        """Small startup-only hardware check: all signed nibbles and bit 31.

        Synchronizes only at initialization. Failure must not silently enable
        the previous tensor-shift path, which can fall back to CPU.
        """
        if "int4" not in dict(self.layout.payload_elements):
            return
        codes = np.array([[(row + lane) % 16 - 8 for lane in range(8)] for row in range(16)], dtype=np.int32)
        words = ((codes.astype(np.int64) & 15) << (np.arange(8) * 4)).sum(-1).astype(np.int32)
        inp = torch.from_numpy(words.copy()).reshape(1, -1).to(self.device)
        actual = self._unpack_native(inp).cpu()
        expected = torch.from_numpy(codes).reshape(1, -1).bfloat16()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def _unpack_native(self, packed):
        # Native INT4 has a known nonzero-storage-offset hazard. Full worker
        # staging tensors and their prefix slices have offset 0.
        if packed.storage_offset() != 0 or not packed.is_contiguous():
            packed = packed.clone(memory_format=torch.contiguous_format)
        return self.native.npu_anti_quant(packed, self.unit_scale, dst_dtype=torch.bfloat16, src_dtype=torch.quint4x2)

    def _check_input(self, x):
        layout = self.layout
        if (
            x.ndim != 3
            or tuple(x.shape[1:]) != (layout.block_size, layout.gemm_dim)
            or x.dtype != torch.bfloat16
            or x.device != self.device
            or not x.is_contiguous()
        ):
            raise ValueError("QuantCodec expects contiguous BF16 [S,B,C_padded] on its device")

    def _quantize_grouped(self, x, out):
        """Quantize equal-width/type groups together; repair constant rows."""
        n, b = x.shape[0], self.layout.block_size
        fused = self._can_fuse(x, out)
        for groups in self._buckets:
            dtype, width = groups[0].dtype, groups[0].size
            if dtype not in INT_TYPES:
                for g in groups:
                    out[dtype][:, g.payload_start : g.payload_end].copy_(x[:, :, g.start : g.end].reshape(n, -1))
                continue
            if self._ordered:
                values = x[:, :, groups[0].start : groups[-1].end].contiguous().view(-1, width)
            else:
                values = torch.stack([x[:, :, g.start : g.end] for g in groups]).view(-1, width)
            q, scale, offset = self.native.npu_dynamic_quant_asymmetric(
                values, dst_type=torch.quint4x2 if dtype == "int4" else torch.int8
            )
            words = width // 8 if dtype == "int4" else width
            if q.dtype != DTYPES[dtype] or q.numel() != len(groups) * n * b * words:
                raise RuntimeError("Unexpected native packed quantizer output")
            if fused:
                self._fused.pack(values, q, scale, offset, out, groups[0], len(groups))
                continue
            q, scale, offset = _repair_constant_rows(values, q, scale, offset)
            if self._ordered:
                # Quantizer input is [block, token, group, channel]. Only the
                # wire payload is group-major. Metadata is already token-major.
                first, last = groups[0], groups[-1]
                target = out[dtype][:, first.payload_start : last.payload_end]
                target.view(n, len(groups), b, words).copy_(q.view(n, b, len(groups), words).transpose(1, 2))
                columns = slice(first.metadata_index, last.metadata_index + 1)
                out["scales"][:, :, columns].copy_(scale.view(n, b, -1))
                out["offsets"][:, :, columns].copy_(-offset.view(n, b, -1))
                continue
            q = q.reshape(len(groups), n, b * words)
            scale = scale.reshape(len(groups), n, b)
            offset = offset.reshape(len(groups), n, b)
            for j, group in enumerate(groups):
                out[dtype][:, group.payload_start : group.payload_end].copy_(q[j])
                out["scales"][:, :, group.metadata_index].copy_(scale[j])
                out["offsets"][:, :, group.metadata_index].copy_(-offset[j])
        return out

    def _dequantize_grouped(self, buffers, out):
        """Unpack once per payload, then apply one FP32 affine transform."""
        layout, n, b = self.layout, out.shape[0], self.layout.block_size
        payload = {}
        for dtype, _ in layout.payload_elements:
            data = buffers[dtype]
            if dtype == "int4":
                data = self._unpack_native(data.view(1, -1)).view(n, -1)
            payload[dtype] = data.bfloat16()
        parts = []
        for g in layout.groups:
            lanes = 8 if g.dtype == "int4" else 1
            parts.append(payload[g.dtype][:, g.payload_start * lanes : g.payload_end * lanes].view(n, b, g.size))
        values = torch.cat(parts, dim=-1)
        if layout.metadata_count:
            scales, offsets = buffers["scales"], buffers["offsets"]
            if self._identity:
                scales = torch.nn.functional.pad(scales, (0, 1), value=1.0)
                offsets = torch.nn.functional.pad(offsets, (0, 1), value=-0.0)
            values = values.float()
            values.add_(offsets.index_select(2, self._columns).float())
            values.mul_(scales.index_select(2, self._columns).float())
        out[:, :, : layout.feature_count].copy_(values)
        if layout.feature_count < layout.gemm_dim:
            out[:, :, layout.feature_count :].zero_()
        return out
