# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-time packing of two already sharded, unquantized GDN projections."""

import torch
import torch_npu
from torch import nn
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.utils import maybe_trans_nz


class PackedGDNInputProjection(nn.Module):
    """One local GEMM, returning strided QKVZ and BA views without copies.

    Checkpoint loading and TP slicing remain owned by the original linears.
    This derived nonpersistent weight must be refreshed after every weight load,
    before graph capture. It intentionally retains checkpoint parameters for
    reload support; it is not a replacement checkpoint parameter or loader.
    """

    def __init__(self, qkvz_width: int, ba_width: int):
        super().__init__()
        self.qkvz_width = qkvz_width
        self.ba_width = ba_width
        # Preserve the validated resident configuration on a fresh model load.
        self.use_direct_linear = True
        self.force_nd = False
        self.register_buffer("weight", None, persistent=False)

    @torch.no_grad()
    def refresh(self, qkvz: torch.Tensor, ba: torch.Tensor) -> None:
        # Materialize logical ND before concatenating: the checkpoint linears
        # may have independently converted their private storage to FRACTAL_NZ.
        sources = [torch_npu.npu_format_cast(w, 2) for w in (qkvz, ba)]
        packed = torch.cat(sources, dim=0).contiguous()
        packed = torch_npu.npu_format_cast(packed, 2) if self.force_nd else maybe_trans_nz(packed)
        if self.weight is None:
            self.weight = packed
        else:
            if (
                self.weight.shape != packed.shape
                or self.weight.device != packed.device
                or self.weight.dtype != packed.dtype
                or self.weight.stride() != packed.stride()
                or torch_npu.get_npu_format(self.weight) != torch_npu.get_npu_format(packed)
            ):
                raise ValueError("GDN projection reload changed shape, dtype, stride or format; recreate the service")
            # Preserve graph-captured addresses on same-layout reloads.
            self.weight.copy_(packed)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # The custom op delegates to this exact BF16 linear operation.
        # Keep its compile/fake boundary unless the resident tuning control
        # explicitly selects the graph-only / eager direct path.
        if getattr(self, "use_direct_linear", False):
            output = torch.nn.functional.linear(hidden_states, self.weight, None)
        else:
            output = torch.ops.vllm.unquantized_gemm(hidden_states, self.weight, None)
        return output.split((self.qkvz_width, self.ba_width), dim=-1)


def prepare_packed_gdn_projection(layer: nn.Module, *, force_nd: bool = False) -> None:
    """Pack eligible BF16 local shards after both original load hooks finish."""
    if not getattr(layer, "use_packed_gdn", False) or getattr(layer, "gqa_interleaved_layout", False):
        raise ValueError("Fused GDN input projection requires the noninterleaved packed GDN path")
    qkvz, ba = layer.in_proj_qkvz, layer.in_proj_ba
    for projection in (qkvz, ba):
        if not isinstance(projection.quant_method, UnquantizedLinearMethod):
            raise ValueError("Fused GDN input projection requires unquantized linears without LoRA wrappers")
        if projection.bias is not None or getattr(projection, "gather_output", False):
            raise ValueError("Fused GDN input projection requires local bias-free column shards")
    qw, bw = qkvz.weight, ba.weight
    local_qkvz = (2 * layer.key_dim + 2 * layer.value_dim) // layer.tp_size
    local_ba = 2 * (layer.num_v_heads // layer.tp_size)
    if (
        qw.dtype != torch.bfloat16
        or bw.dtype != qw.dtype
        or qw.device != bw.device
        or qw.ndim != 2
        or bw.ndim != 2
        or qw.shape != (local_qkvz, layer.hidden_size)
        or bw.shape != (local_ba, layer.hidden_size)
    ):
        raise ValueError("Unexpected BF16 local GDN shard layout; refusing to combine projections")
    if not hasattr(layer, "packed_input_projection"):
        layer.packed_input_projection = PackedGDNInputProjection(local_qkvz, local_ba)
    layer.packed_input_projection.force_nd = force_nd
    layer.packed_input_projection.refresh(qw, bw)
