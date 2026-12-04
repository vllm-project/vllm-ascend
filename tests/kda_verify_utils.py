# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic KDA inputs and the unfused reference used by the TileLang tests."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class KDAConfig:
    batch: int = 1
    tokens: int = 6
    hidden: int = 4096
    heads: int = 64
    dim: int = 128
    lower_bound: float = -5.0
    eps: float = 1e-5


def make_inputs(c: KDAConfig, device: str = "cpu", seed: int = 7) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    b, tokens, h, d, k = c.batch, c.tokens, c.heads, c.dim, c.hidden

    def rand(shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, device=device) * scale).to(dtype)

    return {
        "x": rand((b, tokens, k), 0.3),
        "w_in": rand((3 * h * d + h + 2 * d, k), k**-0.5),
        "w_f": rand((h * d, d), d**-0.5),
        "w_g": rand((h * d, d), d**-0.5),
        "w_o": rand((k, h * d), (h * d) ** -0.5),
        "conv_w": rand((3, h, d, 4), 0.3),
        "history": rand((b, 3, h, d, 3), 0.2),
        "state": rand((b, h, d, d), 0.02, torch.float32),
        "a_log": rand((h,), 0.2, torch.float32),
        "dt_bias": rand((h, d), 0.2, torch.float32),
        "norm_w": rand((d,), 0.2) + 1,
    }


class NativeKDAReference:
    """Run each native stage independently and retain its output and cache state."""

    def __init__(self, c: KDAConfig, inputs: dict[str, torch.Tensor]):
        # CPU contract tests only use the numerical checks in this module.
        from fla_npu.ops.ascendc import causal_conv1d_update

        from vllm_ascend.ops.triton.kda.kda import rms_norm_gated
        from vllm_ascend.ops.triton.kda.recoverssm import kda_recoverssm_verify

        self.c, self.i = c, inputs
        self.conv, self.verify, self.norm = causal_conv1d_update, kda_recoverssm_verify, rms_norm_gated
        b, tokens, h, d = c.batch, c.tokens, c.heads, c.dim
        self.x = inputs["x"].reshape(b * tokens, c.hidden)
        self.cw = inputs["conv_w"].permute(3, 0, 1, 2).reshape(4, 3 * h * d).contiguous()
        self.cs = torch.zeros((b + 1, 3 + tokens - 1, 3 * h * d), device="npu", dtype=torch.bfloat16)
        self.cs[1:, :3] = inputs["history"].permute(0, 4, 1, 2, 3).reshape(b, 3, 3 * h * d)
        self.cs_base = self.cs.clone()
        self.state = torch.zeros((b + 1, h, d, d), device="npu", dtype=torch.float32)
        self.state[1:] = inputs["state"]
        self.correction = torch.empty((b + 1, h, tokens, d), device="npu", dtype=torch.float32)
        self.kg = torch.empty((b + 1, h, tokens, 2 * d), device="npu", dtype=torch.bfloat16)
        self.starts = torch.arange(b + 1, device="npu", dtype=torch.int32) * tokens
        self.indices = torch.arange(1, b + 1, device="npu", dtype=torch.int32)
        self.accepted = torch.ones((b,), device="npu", dtype=torch.int32)
        self.conv_out = torch.empty((b * tokens, 3 * h * d), device="npu", dtype=torch.bfloat16)
        self.core = torch.empty((1, b * tokens, h, d), device="npu", dtype=torch.bfloat16)
        self.normalized = torch.empty_like(self.core)

    def reset(self) -> None:
        self.cs.copy_(self.cs_base)

    def project(self) -> torch.Tensor:
        return F.linear(self.x, self.i["w_in"])

    def __call__(self) -> torch.Tensor:
        c, i = self.c, self.i
        b, tokens, h, d = c.batch, c.tokens, c.heads, c.dim
        projected = self.project()
        qkv, beta, fa, ga = projected.split([3 * h * d, h, d, d], -1)
        gate = F.linear(fa, i["w_f"]).reshape(1, b * tokens, h, d)
        g2 = F.linear(ga, i["w_g"]).reshape(b * tokens, h, d)
        convolved = self.conv(
            qkv,
            self.cs,
            self.cw,
            bias=None,
            activation="silu",
            conv_state_indices=self.indices,
            num_accepted_tokens=self.accepted,
            query_start_loc=self.starts,
            null_block_id=0,
            out=self.conv_out,
        )
        q, k, v = [t.reshape(1, b * tokens, h, d) for t in convolved.split(h * d, -1)]
        core = self.verify(
            q,
            k,
            v,
            gate,
            beta.unsqueeze(0),
            i["a_log"],
            i["dt_bias"],
            c.lower_bound,
            self.state,
            self.correction,
            self.kg,
            self.starts,
            self.indices,
            tokens,
            out=self.core,
        )
        norm = self.norm(core, g2, i["norm_w"], None, activation="sigmoid", eps=c.eps, out=self.normalized)
        output = F.linear(norm.reshape(b * tokens, h * d), i["w_o"])
        return output


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-20)).item()


def check_bf16_output(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16
    expected_fp32 = expected.float()
    error = (actual.float() - expected_fp32).abs()
    tolerance = (1 + expected_fp32.abs()) * 2**-6
    assert 100 * (error <= tolerance).count_nonzero().item() >= 99 * error.numel(), "BF16 elementwise tolerance"
    assert error.max().item() <= 1, "BF16 maximum absolute error"


def check_errors(errors: dict[str, float]) -> None:
    for name, limit in (
        ("in_proj", 0.003),
        ("gated_norm", 0.012),
        ("o_proj", 0.012),
        ("conv", 0.003),
        ("correction", 0.003),
        ("kg", 0.003),
    ):
        if not errors[name] < limit:
            raise AssertionError(f"{name}: relative error {errors[name]} exceeds tolerance {limit}")
