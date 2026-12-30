# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[Role] Project Engram rows and inject gated values into residual streams.
[Invariants] Rotated checkpoints compute the gate in the original hidden basis.
[Timeouts & Locks] Wait for this layer on the device before exchanging rows.
[Side-Effect Policy] Each layer owns its staging buffer and completion event.
"""

import torch
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.model_executor.layers.linear import ReplicatedLinear

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.engram_gate import fused_engram_gate
from vllm_ascend.ops.triton.engram_gate_a3 import fused_engram_gate_a3

from .common import engram_gate


@torch.library.custom_op("vllm_ascend::dsv41_hbm_engram_gate", mutates_args=())
def hbm_engram_gate(
    hidden: torch.Tensor, kv: torch.Tensor, weight: torch.Tensor, blocked: torch.Tensor, eps: float
) -> torch.Tensor:
    from tile_kernels.engram import engram_gate_fwd  # type: ignore[import-not-found]

    heads, dim = hidden.shape[1:]
    return engram_gate_fwd(
        hidden,
        kv.unflatten(-1, (heads + 1, dim)),
        weight,
        None,
        eps,
        1e-6,
        save_for_backward=False,
        image_token_mask=blocked,
        inplace=False,
    )[0]


@hbm_engram_gate.register_fake
def _fake_hbm_engram_gate(hidden, kv, weight, blocked, eps):
    return torch.empty_like(hidden)


class AscendEngram(nn.Module):
    """Stage table rows before the decoder and exchange them at first use."""

    def __init__(self, config, quant_config, prefix: str) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.hc_mult = config.hc_mult
        self.eps = config.rms_norm_eps
        self.wkv = ReplicatedLinear(
            (config.engram_max_ngram_size - 1) * config.engram_n_heads * config.engram_head_dim,
            (self.hc_mult + 1) * self.dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wkv",
            return_bias=False,
        )
        self.q_weight = nn.Parameter(torch.empty(self.hc_mult, self.dim, dtype=torch.bfloat16))
        self.k_weight = nn.Parameter(torch.empty(self.hc_mult, self.dim, dtype=torch.bfloat16))

    def init_staging(self, max_tokens: int, device, stream) -> None:
        table = self.embed_tokens
        self.staged_rows = torch.empty(
            max_tokens * table.dp_size, table.part_n_hash_cols, table.dim, dtype=torch.bfloat16, device=device
        )
        self._prefetch_stream = stream
        self._prefetch_done = torch.npu.Event() if stream is not None else None

    def prepare_embeddings(self, hash_ids: torch.Tensor) -> None:
        rows = self.staged_rows[: hash_ids.shape[0]]
        if rows.shape[0] != hash_ids.shape[0]:
            raise ValueError("Engram token count exceeds the staging buffer capacity")
        if self._prefetch_stream is None:
            self.embed_tokens.lookup(hash_ids, rows)
        else:
            self._start_prefetch(hash_ids, rows)

    @eager_break_during_capture
    def _start_prefetch(self, hash_ids: torch.Tensor, rows: torch.Tensor) -> None:
        stream = self._prefetch_stream
        stream.wait_stream(torch.npu.current_stream())
        hash_ids.record_stream(stream)
        with torch.npu.stream(stream):
            self.embed_tokens.lookup(hash_ids, rows, background=True)
            self._prefetch_done.record(stream)

    def embed(self, num_tokens: int, gathered_tokens: int) -> torch.Tensor:
        if self._prefetch_done is not None:
            self.embed_tokens.wait_lookup(self._prefetch_done)
        return self.embed_tokens.gather_rows(self.staged_rows[:gathered_tokens], num_tokens).flatten(1)

    def supports_packed_lookup(self) -> bool:
        from vllm_ascend.quantization.methods import AscendW8A8MXFP8DynamicLinearMethod

        method = self.wkv.quant_method
        if not isinstance(method, AscendW8A8MXFP8DynamicLinearMethod):
            method = getattr(method, "quant_method", None)
        return isinstance(method, AscendW8A8MXFP8DynamicLinearMethod) and method.group_size == 32

    def forward(
        self,
        hidden_states: torch.Tensor,
        rows: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        token_mask: torch.Tensor,
        rotation: torch.Tensor | None,
    ) -> torch.Tensor:
        if isinstance(rows, tuple):
            kv = self.wkv.quant_method.apply(self.wkv, rows, bias=None)
            if hasattr(self, "hbm_gate_weight"):
                return hbm_engram_gate(hidden_states, kv, self.hbm_gate_weight, token_mask, self.eps)
        else:
            kv = self.wkv(rows)
        if hidden_states.device.type == "npu":
            profile = get_current_hardware_profile()
            if rotation is None and profile.supports(HardwareCapability.ENGRAM_UNROTATED_GATE):
                return fused_engram_gate(
                    hidden_states,
                    kv,
                    self.q_weight,
                    self.k_weight,
                    token_mask,
                    self.eps,
                )
            if (
                rotation is not None
                and rotation.ndim == 2
                and hidden_states.stride(-1) == 1
                and kv.stride(-1) == 1
                and profile.supports(HardwareCapability.ENGRAM_ROTATED_GATE)
            ):
                return fused_engram_gate_a3(
                    hidden_states, kv, self.q_weight, self.k_weight, rotation, token_mask, self.eps
                )
        key, value = kv.split([self.hc_mult * self.dim, self.dim], -1)
        return engram_gate(
            hidden_states,
            key.view(hidden_states.shape[0], self.hc_mult, self.dim),
            value,
            self.q_weight.float() * self.k_weight.float(),
            rotation,
            token_mask,
            self.eps,
        )
