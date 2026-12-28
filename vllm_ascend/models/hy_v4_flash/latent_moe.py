# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional CatCCOS LatentMoE for HY4-Flash decode workers."""

import atexit
from bisect import bisect_left
from contextlib import ExitStack
from math import prod
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

TOP_K = 16
WORLD = 8


def decode_sizes(vc) -> tuple[int, ...]:
    """Mirror the target graph manager, excluding draft and prefill graphs."""
    from vllm.config import CUDAGraphMode
    from vllm.config.compilation import decode_cudagraph_capture_max_tokens, decode_cudagraph_capture_shapes

    cc = vc.compilation_config
    query = vc.uniform_decode_query_len
    scheduler = vc.scheduler_config
    if cc.cudagraph_mode == CUDAGraphMode.NONE:
        return (min(scheduler.max_num_batched_tokens, scheduler.max_num_seqs * query),)
    if vc.speculative_config and vc.speculative_config.enable_adaptive_verification:
        sizes = set(vc.get_varlen_decode_cudagraph_token_sizes(query))
    else:
        limits = {q: min(n, scheduler.max_num_seqs) for q, n in vc.get_decode_cudagraph_query_lens(query).items()}
        shapes = decode_cudagraph_capture_shapes(
            cc.decode_cudagraph_capture_request_sizes or [], limits, decode_cudagraph_capture_max_tokens(cc)
        )
        sizes = {n * q for n, q in shapes}
    if not sizes:
        raise ValueError("CatCCOS LatentMoE requires at least one decode graph size")
    return tuple(sorted(sizes))


def select_size(sizes: tuple[int, ...], max_tokens: int | None) -> int | None:
    # All EP ranks must select the same kernel and symmetric windows.
    if max_tokens is None or max_tokens <= 0:
        return None
    index = bisect_left(sizes, max_tokens)
    return sizes[index] if index < len(sizes) else None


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
    """Own the SHMEM session and one compiled program per decode size."""

    def __init__(self, group, cache_dir: Path, sizes: tuple[int, ...]):
        try:
            import shmem
            from catccos import _bc_compile
            from catlass import tla
            from examples.common.shmem_utils import check_shmem
            from examples.latent_moe.host import launcher
            from examples.latent_moe.host.hy4_flash import hy4_flash_layout
            from examples.latent_moe.latent_moe import TENSOR_NAMES, latent_moe
            from vllm.utils.system_utils import set_env_var
        except ImportError as exc:
            raise ImportError(
                "CatCCOS LatentMoE requires the CatCCOS PR 388 source tree, Catlass DSL and SHMEM"
            ) from exc

        rank = dist.get_rank(group)
        if dist.get_world_size(group) != WORLD:
            raise ValueError("CatCCOS LatentMoE requires eight EP ranks")
        device = torch.npu.current_device()
        self.workers = launcher.get_block_num(-1, device)
        # CatCCOS resolves SHMEM bitcode in the active Catlass cache. Build
        # it once in the same rank-local directory used for every specialization.
        path = cache_dir / f"ep_{WORLD}_rank_{rank}_workers_{self.workers}"
        with set_env_var("CATLASS_DSL_CACHE_DIR", str(path)):
            _bc_compile.autobuild_on_import()
            _bc_compile.get_bitcode("aiv")
            _bc_compile.get_bitcode("mix_aiv")
        self.sizes = sizes
        layouts = {n: hy4_flash_layout(n, workers=self.workers, world=WORLD) for n in sizes}
        all_specs = {n: launcher.workspace_specs(layout, self.workers) for n, layout in layouts.items()}
        self.programs = {}
        needed = sum(launcher.symmetric_bytes(layout, self.workers) for layout in layouts.values())
        # Reserve space for allocator alignment in addition to the payload.
        heap = max(256 * 1024**2, needed + len(sizes) * len(launcher.SYMMETRIC_NAMES) * 2**21)
        # Reuse vLLM's EP CPU group. The standalone launcher manages its own process group.
        ids = [shmem.aclshmem_get_unique_id() if rank == 0 else None]
        dist.broadcast_object_list(ids, src=dist.get_global_rank(group, 0), group=group)
        with ExitStack() as stack:
            check_shmem(shmem.aclshmem_init_using_unique_id(rank, WORLD, heap, ids[0]), "shmem_init")
            stack.callback(shmem.aclshmem_finalize)
            # HY4 disallows dual batch overlap. Large local intermediates can
            # alias across graphs, but each protocol keeps its own flags and windows.
            scratch = {}
            for name in (
                "data",
                "scales",
                "metadata",
                "gate_up",
                "activation",
                "quant_data",
                "quant_scales",
                "gmm2_output",
            ):
                count = max(prod(spec[name][0]) for spec in all_specs.values())
                scratch[name] = torch.empty(count, dtype=all_specs[sizes[0]][name][1], device="npu")
            for n, layout in layouts.items():
                tensors = {}
                specs = all_specs[n]
                for name, (shape, dtype, _) in specs.items():
                    if name in launcher.SYMMETRIC_NAMES:
                        tensor = shmem.aclshmem_create_tensor(shape, dtype=dtype, device_id=device)
                        stack.callback(shmem.aclshmem_free_tensor, tensor)
                    elif name in scratch:
                        tensor = scratch[name][: prod(shape)].view(shape)
                    else:
                        tensor = torch.empty(shape, dtype=dtype, device="npu")
                    tensors[name] = tensor
                launcher.initialize_workspace(tensors, specs, layout, self.workers)
                self.programs[n] = _Program(layout, tensors, path, tla.Int32(rank), latent_moe, TENSOR_NAMES)
            self.resources = stack.pop_all()
            atexit.register(self.resources.close)

    def bind(self, moe):
        # Weight packing is independent of the batch size. Keep one owning
        # reference per layer for the lifetime of its captured graphs.
        weights = pack_layer(self.programs[self.sizes[0]].layout, moe)
        args = {n: program.bind(weights) for n, program in self.programs.items()}
        return LatentMoELayer(self, weights, args)


class _Program:
    def __init__(self, layout, tensors, cache_dir, rank_arg, kernel, names):
        from examples.latent_moe.host import launcher

        self.layout = layout
        self.tensors = tensors
        self.cache_dir = cache_dir
        self.rank_arg = rank_arg
        self.kernel = kernel
        self.names = names
        self.artifact = None
        self.create = launcher.create_tla_tensor
        self.spec = launcher.operand_specs(layout)
        for name in ("x", "topk_ids", "topk_weights"):
            shape, dtype = self.spec[name]
            tensors[name] = torch.empty(shape, dtype=dtype, device="npu")
        self.views = {
            k: self.create(v.view(torch.int32) if k == "packed" else v) for k, v in tensors.items() if k in names
        }
        self.dummy = torch.arange(TOP_K, device="npu", dtype=torch.int32)

    def bind(self, weights):
        from examples.latent_moe.host.launcher import SHARED_NAMES, SharedExpertTensors, compile_kernel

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
        return args


class LatentMoELayer:
    def __init__(self, runtime, weights, args):
        self.runtime = runtime
        self.weights = weights
        self.args = args

    def forward(self, x, logits, bias, scale, capacity):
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
        program = self.runtime.programs[capacity]
        tensors = program.tensors
        tensors["x"][:size].copy_(x)
        route = tensors["topk_ids"].view(capacity, TOP_K)
        route[:size].copy_(ids)
        tensors["topk_weights"][:size].copy_(probs)
        if size < capacity:
            route[size:].copy_(program.dummy.expand(capacity - size, TOP_K))
            tensors["topk_weights"][size:].zero_()
            tensors["x"][size:].zero_()
        program.artifact(*self.args[capacity], block_num=self.runtime.workers)
        # The next layer reuses the same output buffer.
        return tensors["output"][:size].clone()
