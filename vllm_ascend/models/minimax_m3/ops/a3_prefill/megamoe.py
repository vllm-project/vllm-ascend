# SPDX-License-Identifier: Apache-2.0
"""Static TP4/PP4 prefill for P253 A3. Keep CANN for every other path."""

import logging
from functools import lru_cache

import torch
import torch.distributed as dist

log = logging.getLogger(__name__)
_CHUNK = 4096
_WORKSPACE = 2304 << 20
# A and D plus FP32 scales, 10 MiB header and 1 MiB guard for rank tables.
_MIN_WINDOW = (_CHUNK * 4 * (6144 + 512 + 4 + 6144 * 2)) + (11 << 20)
_ACT = {
    "activation": "swigluoai",
    "activation_clamp": 7.0,
    "activation_params": {"alpha": 1.702, "beta": 1.0},
}


def for_prefill(comm):
    from vllm.config import get_current_vllm_config

    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import (
        get_current_hardware_profile,
        get_hardware_profile,
    )

    cfg = get_current_vllm_config()
    p = cfg.parallel_config
    routed = comm.moe_config
    if (
        cfg.model_config.hf_config.architectures == ["MiniMaxM3SparseForCausalLM"]
        and (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size) == (4, 4, 1)
        # This kernel caches packed weight pointers. Dynamic EPLB moves experts.
        and p.enable_eplb
        and get_ascend_config().eplb_config.mode == "static"
        and cfg.model_config.enforce_eager
        and cfg.kv_transfer_config is None
        and get_ascend_config().megamoe_shared_expert_fusion
        and get_current_hardware_profile() is get_hardware_profile(AscendDeviceType.A3)
        and not comm.token_dispatcher.fault_tolerance_enabled
        and (
            routed.num_experts,
            routed.num_local_experts,
            routed.experts_per_token,
            routed.hidden_dim,
            routed.intermediate_size_per_partition,
        )
        == (132, 33, 4, 6144, 3072)
    ):
        return _worker()
    return None


@lru_cache(maxsize=1)
def _worker():
    from vllm.distributed import get_ep_group

    from vllm_ascend.distributed.parallel_state import get_mc2_group

    ep = get_ep_group()
    mc = get_mc2_group()
    if ep.world_size != 4 or list(ep.ranks) != list(mc.ranks):
        return None
    return _FC3(ep.cpu_group, ep.rank_in_group)


def _weights(w):
    return (
        w.w1,
        w.w2,
        w.w1_scale,
        w.w2_scale,
        w.w1_scale_bias,
        w.w2_scale_bias,
        w.shared_w1,
        w.shared_w2,
        w.shared_w1_scale,
        w.shared_w2_scale,
    )


def _validate(groups, device, nz, w8=False):
    for i, items in enumerate(groups):
        if w8 and i in (4, 5) and items is None:
            continue
        if not isinstance(items, (list, tuple)) or len(items) != (33 if i < 6 else 1):
            return False
        for t in items:
            if t.device != device or t.data_ptr() % 32:
                return False
            if i in (0, 1, 6, 7):
                shape = (
                    6144 if i % 2 == 0 else 3072,
                    3072 if i < 2 and not w8 else 6144,
                )
                if t.dtype != torch.int8 or tuple(t.shape) != shape or int(nz(t)) != 29:
                    return False
            elif (
                t.dtype != (torch.float32 if i in (4, 5) else torch.int64) or t.numel() != 6144 or not t.is_contiguous()
            ):
                return False
    return True


class _FC3:
    def __init__(self, group, rank):
        self.group, self.rank = group, rank
        self.buffer = None
        self.tables = {}

    def _agree(self, ok):
        # One-time Gloo decision per context or static layer. No device fence in the hot loop.
        flag = torch.tensor([int(ok)], dtype=torch.int32, device="cpu")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.group)
        return bool(flag.item())

    def _prepare(self, buf):
        from vllm_ascend.models.minimax_m3.ops.a3_prefill import queue

        ctx = buf.context
        self.buffer = buf
        self.enabled = False
        if not self._agree(
            ctx.dtype == torch.int32
            and ctx.numel() == 6164
            and ctx.is_contiguous()
            and int(buf.combine_comm_mode) == 0
            and buf.dispatch_quant_mode == 2
            and buf.dispatch_quant_out_dtype in (258, torch.int8)
            and getattr(buf, "topo_type", 0) in (0, None)
        ):
            log.warning("A3 prefill disabled for incompatible MC2 context")
            return
        info = torch.full((4,), -1, dtype=torch.int64, device=ctx.device)
        queue.fc3_info([ctx.data_ptr(), info.data_ptr()])
        rank, world, size, tail = info.cpu().tolist()
        if not self._agree(rank == self.rank and world == 4 and tail >= 0 and size - tail >= _MIN_WINDOW):
            log.warning(
                "A3 prefill disabled for incompatible EP geometry rank=%s world=%s available=%s",
                rank,
                world,
                size - tail,
            )
            return
        self.scratch = torch.empty(_WORKSPACE, dtype=torch.uint8, device=ctx.device)
        # Row m stores the W4 dynamic chunk descriptor. W8 uses row 8 (activation period).
        control = torch.zeros((_CHUNK + 1, 16), dtype=torch.int32, device="cpu")
        control[:, 0] = _CHUNK
        control[:, 1] = 1
        control[:, 2] = torch.arange(_CHUNK + 1, device="cpu")
        self.control = control.to(ctx.device)
        self.queue = queue.fc3
        self.fc8 = queue.fc8
        self.stream = torch.npu.current_stream()
        self.enabled = True
        log.warning("A3 prefill ready m4096g1 rank=%s window=%s", rank, size - tail)

    def _register(self, layer, w, act, device, w8):
        import torch_npu

        groups = _weights(w)
        ok = (
            act == _ACT
            and len(getattr(layer, "_static_logical_to_local_slot", None) or {}) == 33
            and _validate(groups, device, torch_npu.get_npu_format, w8)
            and (
                w8
                or (
                    w.w1 is layer.w13_weight_list
                    and w.w2 is layer.w2_weight_list
                    and all(isinstance(groups[i], list) for i in (0, 1, 6, 7))
                )
            )
        )
        if not self._agree(ok):
            log.warning(
                "A3 prefill native fallback layer=%s valid=%s activation=%s",
                layer.layer_name,
                ok,
                act,
            )
            return None
        if not w8:
            from vllm_ascend.models.minimax_m3.ops.a3_prefill.weights import convert

            convert(layer, w)
        tables = [
            torch.tensor([8] + [t.data_ptr() for t in g], dtype=torch.int64, device=device) if g is not None else None
            for g in groups
        ]
        log.warning(
            "A3 prefill bound m4096g1 layer=%s rank=%s format=%s",
            layer.layer_name,
            self.rank,
            "W8-unitv2" if w8 else "W4-nZ",
        )
        # Keep descriptor tensors and the static tensors referenced by those addresses alive.
        return groups, tables, [t.data_ptr() if t is not None else 0 for t in tables]

    def __call__(self, layer, buf, w, act, x, ids, scores, mask, weight_type=285):
        m = x.shape[0]
        w8 = weight_type == 258
        if not ((weight_type == 285 and 0 < m <= _CHUNK) or (w8 and m == _CHUNK)):
            return None
        if self.buffer is None:
            self._prepare(buf)
        if not self.enabled or self.buffer is not buf:
            return None
        stream = torch.npu.current_stream()
        if stream != self.stream:
            stream.wait_stream(self.stream)
            self.stream = stream
        if layer not in self.tables:
            self.tables[layer] = self._register(layer, w, act, x.device, w8)
        plan = self.tables[layer]
        if plan is None:
            return None
        # Shape and dtype are invariant across the four sequence-parallel ranks.
        if (
            x.shape != (m, 6144)
            or x.dtype != torch.bfloat16
            or ids.shape != (m, 4)
            or ids.dtype != torch.int32
            or scores.shape != ids.shape
            or scores.dtype != torch.float32
            or mask.numel() != m
            or mask.dtype != torch.int8
            or not mask.is_contiguous()
            or not (x.device == ids.device == scores.device == mask.device == buf.context.device)
        ):
            return None
        ptr = plan[2]
        ids = ids.contiguous()
        scores = scores.contiguous()
        x = x.contiguous()
        out = torch.empty_like(x)
        counts = torch.empty(33, dtype=torch.int32, device=x.device)
        queue = self.fc8 if w8 else self.queue
        queue(
            [
                buf.context.data_ptr(),
                x.data_ptr(),
                ids.data_ptr(),
                scores.data_ptr(),
                *ptr[:6],
                mask.data_ptr(),
                *ptr[6:],
                out.data_ptr(),
                counts.data_ptr(),
                self.scratch.data_ptr(),
                self.control.data_ptr() + (8 if w8 else m) * 64,
            ]
        )
        return out, counts
