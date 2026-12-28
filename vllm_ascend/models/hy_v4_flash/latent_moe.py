# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional CatCCOS LatentMoE for HY4-Flash decode workers."""

import atexit
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

CAPACITY = 48
TOP_K = 16
WORLD = 8


def supports_batch(max_tokens: int | None) -> bool:
    # Every EP participant must make the same decision, including idle DP ranks.
    return max_tokens is not None and 0 < max_tokens <= CAPACITY


def validate_config(vc, cfg):
    from vllm_ascend.device.device_config import is_950

    from .config import is_decode_consumer

    pc = vc.parallel_config
    if not (
        is_950()
        and is_decode_consumer(vc)
        and pc.enable_expert_parallel
        and pc.data_parallel_size == WORLD
        and pc.data_parallel_size_local == WORLD
        and pc.tensor_parallel_size == pc.pipeline_parallel_size == 1
        and not pc.enable_eplb
        and not pc.enable_elastic_ep
        and pc.expert_placement_strategy == "linear"
        and not pc.eplb_config.num_redundant_experts
    ):
        raise ValueError(
            "CatCCOS LatentMoE requires single-node Ascend 950 decode, DP8/EP8, TP1/PP1, linear placement without EPLB"
        )
    if (
        getattr(vc.quant_config, "quant_description", {}).get("model_quant_type") != "W4A8_MXFP"
        or vc.model_config.dtype != torch.bfloat16
        or vc.model_config.enable_sleep_mode
        or vc.load_config.load_format == "dummy"
        or vc.lora_config is not None
    ):
        raise ValueError("CatCCOS LatentMoE requires static W4A8_MXFP weights, BF16 and no sleep mode or LoRA")
    if not (
        cfg.hidden_size == 3072
        and cfg.routed_expert_hidden_size == cfg.expert_hidden_dim == 1536
        and cfg.num_experts == 512
        and cfg.num_shared_experts == 1
        and cfg.num_experts_per_tok == TOP_K
        and cfg.route_norm
        and cfg.swiglu_limit == 10
        and cfg.sandwich_norm
        and cfg.rms_norm_eps == 1e-5
    ):
        raise ValueError("Unsupported HY4-Flash layout or routing parameters for CatCCOS LatentMoE")


def _shared_weights(proj):
    weight = proj.weight.detach().cpu()
    if weight.dtype not in (torch.uint8, torch.int8, torch.float8_e4m3fn):
        raise ValueError("Expected MXFP8 shared expert weights")
    scale = proj.weight_scale.detach().cpu().view(torch.uint8)
    return weight.view(torch.float8_e4m3fn).unsqueeze(0), scale.reshape(1, weight.shape[0], -1, 2)


@torch.no_grad()
def pack_layer(layout, moe):
    from examples.latent_moe.host.weights import pack_weights

    routed = moe.experts.routed_experts
    if tuple(routed.w13_weight.shape) != (64, 3072, 768) or tuple(routed.w2_weight.shape) != (64, 1536, 768):
        raise ValueError("Expected 64 local HY4-Flash MXFP4 experts")
    shared = moe.shared_experts
    packed = pack_weights(
        layout,
        routed.w13_weight.detach().view(torch.uint8).cpu(),
        routed.w13_weight_scale.detach().view(torch.uint8).cpu().reshape(64, 3072, 24, 2),
        routed.w2_weight.detach().view(torch.uint8).cpu(),
        routed.w2_weight_scale.detach().view(torch.uint8).cpu().reshape(64, 1536, 24, 2),
        _shared_weights(shared.gate_up_proj),
        _shared_weights(shared.down_proj),
        down_weight=moe.routed_expert_down_proj.weight.detach().cpu(),
        up_weight=moe.routed_expert_up_proj.weight.detach().cpu(),
        norm_weight=moe.combine_output_norm.weight.detach().cpu(),
    )
    return {name: value.to("npu") for name, value in packed.named_tensors()}


class LatentMoERuntime:
    """One workspace and compiled kernel per model. Layer arguments own their NPU storage."""

    def __init__(self, group, cache_dir: Path):
        try:
            import shmem
            from catlass import tla
            from examples.common.shmem_utils import check_shmem
            from examples.latent_moe.host import launcher
            from examples.latent_moe.host.hy4_flash import hy4_flash_layout
            from examples.latent_moe.latent_moe import TENSOR_NAMES, latent_moe
        except ImportError as exc:
            raise ImportError(
                "CatCCOS LatentMoE requires the CatCCOS PR 388 source tree, Catlass DSL and SHMEM"
            ) from exc

        rank = dist.get_rank(group)
        if dist.get_world_size(group) != WORLD:
            raise ValueError("CatCCOS LatentMoE requires eight EP ranks")
        device = torch.npu.current_device()
        self.workers = launcher.get_block_num(-1, device)
        self.layout = hy4_flash_layout(CAPACITY, workers=self.workers, world=WORLD)
        self.names = TENSOR_NAMES
        self.create = launcher.create_tla_tensor
        self.rank_arg = tla.Int32(rank)
        self.kernel = latent_moe
        self.cache_dir = cache_dir / f"rank_{rank}"
        self.artifact = None
        self.tensors = {}
        self.spec = launcher.operand_specs(self.layout)
        specs = launcher.workspace_specs(self.layout, self.workers)
        heap = 256 * 1024**2
        if launcher.symmetric_bytes(self.layout, self.workers) >= heap:
            raise ValueError("CatCCOS LatentMoE symmetric workspace exceeds the SHMEM heap")

        # Reuse vLLM's EP CPU group. The standalone launcher manages its own process group.
        ids = [shmem.aclshmem_get_unique_id() if rank == 0 else None]
        dist.broadcast_object_list(ids, src=dist.get_global_rank(group, 0), group=group)
        with ExitStack() as stack:
            check_shmem(shmem.aclshmem_init_using_unique_id(rank, WORLD, heap, ids[0]), "shmem_init")
            stack.callback(shmem.aclshmem_finalize)
            for name, (shape, dtype, _) in specs.items():
                if name in launcher.SYMMETRIC_NAMES:
                    tensor = shmem.aclshmem_create_tensor(shape, dtype=dtype, device_id=device)
                    stack.callback(shmem.aclshmem_free_tensor, tensor)
                else:
                    tensor = torch.empty(shape, dtype=dtype, device="npu")
                self.tensors[name] = tensor
            launcher.initialize_workspace(self.tensors, specs, self.layout, self.workers)
            for name in ("x", "topk_ids", "topk_weights"):
                shape, dtype = self.spec[name]
                self.tensors[name] = torch.empty(shape, dtype=dtype, device="npu")
            self.views = {
                k: self.create(v.view(torch.int32) if k == "packed" else v)
                for k, v in self.tensors.items()
                if k in self.names
            }
            self.dummy = torch.arange(TOP_K, device="npu", dtype=torch.int32)
            self.resources = stack.pop_all()
            atexit.register(self.resources.close)

    def bind(self, moe):
        from examples.latent_moe.host.launcher import SHARED_NAMES, SharedExpertTensors, compile_kernel

        weights = pack_layer(self.layout, moe)
        views = self.views.copy()
        for name, tensor in weights.items():
            if (tuple(tensor.shape), tensor.dtype) != self.spec[name] or not tensor.is_contiguous():
                raise ValueError(f"Invalid packed LatentMoE operand {name}")
            views[name] = self.create(tensor)
        shared = SharedExpertTensors(
            **{
                k: views["shared_" + k] if "shared_" + k in views else self.create(self.tensors["shared_" + k])
                for k in SHARED_NAMES
            }
        )
        args = tuple(views[k] for k in self.names) + (self.rank_arg, self.layout, shared)
        if self.artifact is None:
            self.artifact = compile_kernel(self.kernel, *args, cache_dir=self.cache_dir)
        return LatentMoELayer(self, weights, args)


class LatentMoELayer:
    def __init__(self, runtime, weights, args):
        self.runtime = runtime
        self.weights = weights
        self.args = args

    def forward(self, x, logits, bias, scale):
        probs, ids, _ = torch_npu.npu_moe_gating_top_k(
            logits,
            k=TOP_K,
            k_group=1,
            group_count=1,
            group_select_mode=1,
            renorm=1,
            norm_type=1,
            out_flag=False,
            routed_scaling_factor=scale,
            eps=1e-20,
            bias=bias,
        )
        size = x.shape[0]
        runtime = self.runtime
        tensors = runtime.tensors
        tensors["x"][:size].copy_(x)
        route = tensors["topk_ids"].view(CAPACITY, TOP_K)
        route[:size].copy_(ids)
        tensors["topk_weights"][:size].copy_(probs)
        if size < CAPACITY:
            route[size:].copy_(runtime.dummy.expand(CAPACITY - size, TOP_K))
            tensors["topk_weights"][size:].zero_()
            tensors["x"][size:].zero_()
        runtime.artifact(*self.args, block_num=runtime.workers)
        # The next layer reuses the same output buffer.
        return tensors["output"][:size].clone()
