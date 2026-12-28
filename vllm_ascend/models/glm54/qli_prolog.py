# SPDX-License-Identifier: Apache-2.0
"""Prepare GLM-5.4 QLI projections while retaining the existing cache writer."""

from functools import lru_cache

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.models.glm54.flashinfer import can_capture
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, is_rl_weight_update_enabled


@lru_cache(maxsize=1)
def _load_prolog():
    try:
        from flashinfer.glm_v5 import qli_prolog
        from flashinfer.operators.models.glm_v5.qli_prolog.operator import pack_wq_nz
    except ImportError:
        logger.warning_once("FlashInfer lacks glm_v5.qli_prolog. Using separate indexer projections.")
        return None
    return qli_prolog, pack_wq_nz


def _nd(weight):
    weight = weight.detach()
    if weight.device.type == "npu" and torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_NZ:
        weight = torch_npu.npu_format_cast(weight, 2)
    return weight


def _hadamard_for_split_rope(matrix):
    # The kernel emits [real, imag, tail]. The model applies Hadamard to
    # [real0, imag0, real1, imag1, ..., tail]. Permute rows once at load.
    return torch.cat((matrix[:64:2], matrix[1:64:2], matrix[64:]), dim=0).contiguous()


def make_prolog(owner, config):
    """Only static GLM-5.4 MXFP8 projections can retain packed weights."""
    if (
        owner.qk_rope_head_dim != 64
        or owner.q_lora_rank != 2048
        or owner.is_rope_neox_style
        or config.lora_config is not None
        or is_rl_weight_update_enabled(config)
        or owner.wq_b is None
        or not hasattr(owner.wq_b, "weight_scale")
        or owner.wk_weights_proj is None
        or owner.wk_weights_proj.weight.shape != (160, 6144)
        or owner.wk_weights_proj.weight.dtype != torch.bfloat16
        or owner.wq_b.weight.dtype != torch.float8_e4m3fn
        or owner.wq_b.weight.shape != (2048, 4096)
        or owner.wq_b.weight_scale.shape != (32, 4096, 2)
        or owner.wq_b.weight_scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        or owner.k_norm.bias is None
    ):
        return None
    kernel = _load_prolog()
    if kernel is None:
        return None
    return QliProlog(*kernel, config.scheduler_config.max_num_batched_tokens)


class QliProlog(torch.nn.Module):
    """Use local sequential slots until the model has resolved physical KV addresses."""

    def __init__(self, op, pack, capacity):
        super().__init__()
        self.op = op
        self.pack = pack
        self.capture_safe = can_capture("glm_v5/qli_prolog")
        self.warm_rows: set[int] = set()
        self.capacity = capacity
        self.register_buffer("local_slots", None, persistent=False)

    def prepare(self, owner):
        # Run only after the loader has merged wk with weights_proj, and
        # converted the Q weight and its E8M0 scales to the runtime layout.
        wk = _nd(owner.wk_weights_proj.weight)
        wq = _nd(owner.wq_b.weight)
        scale = owner.wq_b.weight_scale.detach()
        nz, mx = self.pack(wq.t(), scale.transpose(0, 1).contiguous())
        self.register_buffer("wk", wk.t().contiguous(), persistent=False)
        self.register_buffer("wq", nz, persistent=False)
        self.register_buffer("scale", mx, persistent=False)
        self.register_buffer("gamma", owner.k_norm.weight.detach().float().contiguous(), persistent=False)
        self.register_buffer("beta", owner.k_norm.bias.detach().float().contiguous(), persistent=False)
        self.register_buffer("hadamard", _hadamard_for_split_rope(owner.q_hadamard), persistent=False)
        self.eps = getattr(owner.k_norm, "variance_epsilon", getattr(owner.k_norm, "eps", 1e-6))
        self.local_slots = torch.arange(self.capacity, device=wk.device, dtype=torch.int32)

    def forward(self, owner, hidden, q_c, cos, sin):
        rows = hidden.shape[0]
        if not rows or hidden.dtype != torch.bfloat16 or hidden.shape[1] != 6144 or cos is None or sin is None:
            return None
        capturing = torch.npu.is_current_stream_capturing()
        if capturing and rows not in self.warm_rows:
            return None
        if self.local_slots is None:
            self.prepare(owner)
        if isinstance(q_c, tuple):
            q, qs = q_c
            if q.dtype != torch.float8_e4m3fn or qs.numel() != rows * 64:
                return None
        else:
            q, qs = torch_npu.npu_dynamic_mx_quant(q_c, dst_type=torch.float8_e4m3fn)
        # Use dense scratch rows. The backend scatters them once into the
        # model's (possibly page-strided) K and scale views.
        key = torch.empty((rows, 128), dtype=torch.uint8, device=hidden.device)
        scales = torch.empty((rows, 4), dtype=torch.uint8, device=hidden.device)
        slots = self.local_slots[:rows]
        if rows > self.capacity:
            slots = torch.arange(rows, device=hidden.device, dtype=torch.int32)
        query, query_scales, weights = self.op(
            hidden,
            q.view(rows, 2048),
            qs.view(rows, 64),
            self.wk,
            self.wq,
            self.scale,
            self.gamma,
            self.beta,
            sin[:rows].reshape(rows, 64),
            cos[:rows].reshape(rows, 64),
            self.hadamard,
            slots,
            key,
            scales,
            ln_eps=self.eps,
            backend="catlass_dsl",
        )
        logger.info_once("GLM-5.4 FlashInfer CATLASS QLI Prolog (glm_v5.qli_prolog, local MXFP8 rows)")
        if not capturing and self.capture_safe:
            self.warm_rows.add(rows)
        return (
            (query, query_scales, query.shape),
            key.view(torch.float8_e4m3fn),
            scales.view(torch.float8_e8m0fnu).view(rows, 1, 2, 2),
            weights,
        )
