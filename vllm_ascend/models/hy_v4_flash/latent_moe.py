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


def decode_sizes(vc) -> tuple[int, ...]:
    """Mirror the target graph manager, excluding draft and prefill graphs."""
    from vllm.config import CUDAGraphMode
    from vllm.config.compilation import decode_cudagraph_capture_max_tokens, decode_cudagraph_capture_shapes

    cc = vc.compilation_config
    query = vc.uniform_decode_query_len
    scheduler = vc.scheduler_config
    eager_size = min(scheduler.max_num_batched_tokens, scheduler.max_num_seqs * query)
    if cc.cudagraph_mode == CUDAGraphMode.NONE:
        return (eager_size,)
    if vc.speculative_config and vc.speculative_config.enable_adaptive_verification:
        sizes = set(vc.get_varlen_decode_cudagraph_token_sizes(query))
    else:
        limits = {q: min(n, scheduler.max_num_seqs) for q, n in vc.get_decode_cudagraph_query_lens(query).items()}
        shapes = decode_cudagraph_capture_shapes(
            cc.decode_cudagraph_capture_request_sizes or [], limits, decode_cudagraph_capture_max_tokens(cc)
        )
        sizes = {n * q for n, q in shapes}
    return tuple(sorted(sizes)) or (eager_size,)


def _program_sizes(sizes, layout):
    # CatCCOS addresses the worst-case GMM1 gate/up output with signed int32
    # indices. Larger graphs use multiple launches of a legal specialization.
    limit = torch.iinfo(torch.int32).max // (layout.max_output * 2 * layout.intermediate)
    return tuple(sorted({min(n, limit) for n in sizes}))


def validate_config(vc, cfg):
    from vllm_ascend.device.device_config import is_950

    from .config import is_decode_consumer

    pc = vc.parallel_config
    if not (
        is_950()
        and is_decode_consumer(vc)
        and (pc.data_parallel_size == 1 or pc.enable_expert_parallel)
        and pc.data_parallel_size_local == pc.data_parallel_size
        and pc.tensor_parallel_size == pc.pipeline_parallel_size == 1
        and not pc.enable_eplb
        and not pc.enable_elastic_ep
        and pc.expert_placement_strategy == "linear"
        and not pc.eplb_config.num_redundant_experts
    ):
        raise ValueError(
            "CatCCOS LatentMoE requires single-node Ascend 950 decode, TP1/PP1, "
            "expert parallelism for DP > 1 and linear placement without EPLB"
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


def _routed_weights(gmm, weight, scale):
    # Two FP4 values per byte. CatCCOS pairs the E8M0 scales of adjacent MX groups.
    expected = (gmm.experts, gmm.n, gmm.k // 2)
    if tuple(weight.shape) != expected:
        raise ValueError(f"Expected local MXFP4 weight shape {expected}, got {tuple(weight.shape)}")
    scales = scale.detach().view(torch.uint8)
    if scales.shape[:2] != expected[:2] or scales.numel() != gmm.experts * gmm.n * gmm.scale_groups:
        raise ValueError(f"Invalid MXFP4 scales for {gmm.experts} local experts: {tuple(scales.shape)}")
    return weight.detach().view(torch.uint8).cpu(), scales.cpu().reshape(gmm.experts, gmm.n, gmm.scale_groups // 2, 2)


@torch.no_grad()
def pack_layer(layout, moe):
    from examples.latent_moe.host.weights import pack_weights

    routed = moe.experts.routed_experts
    shared = moe.shared_experts
    packed = pack_weights(
        layout,
        *_routed_weights(layout.gmm1, routed.w13_weight, routed.w13_weight_scale),
        *_routed_weights(layout.gmm2, routed.w2_weight, routed.w2_weight_scale),
        _shared_weights(shared.gate_up_proj),
        _shared_weights(shared.down_proj),
        down_weight=moe.routed_expert_down_proj.weight.detach(),
        up_weight=moe.routed_expert_up_proj.weight.detach(),
        norm_weight=moe.combine_output_norm.weight.detach(),
    )
    return {name: value.to("npu") for name, value in packed.named_tensors()}


def install_weights(moe, weights):
    """Transfer each parameter to the storage used by all DSL launch arguments."""
    routed = moe.experts.routed_experts
    shared = moe.shared_experts
    # Keep the parameters registered and update the original leaves in place:
    # the runner and static forward context can both reference those leaves.
    routed.w13_weight.data = weights["weights"]
    routed.w13_weight_scale.data = weights["weight_scales"]
    routed.w2_weight.data = weights["weight2"]
    routed.w2_weight_scale.data = weights["weight_scales2"]
    shared.gate_up_proj.weight.data = weights["shared_weight1"]
    shared.gate_up_proj.weight_scale.data = weights["shared_scale1"]
    shared.down_proj.weight.data = weights["shared_weight2"]
    shared.down_proj.weight_scale.data = weights["shared_scale2"]
    moe.routed_expert_down_proj.weight.data = weights["down_weight"]
    moe.routed_expert_up_proj.weight.data = weights["up_weight"]
    moe.combine_output_norm.weight.data = weights["norm_weight"]
    # vLLM runs quantization post-processing after checkpoint verification.
    # These projections have their final layout already. The router is untouched.
    for module in (
        routed,
        shared.gate_up_proj,
        shared.down_proj,
        moe.routed_expert_down_proj,
        moe.routed_expert_up_proj,
    ):
        module.quant_method = None


def _ep_topology(group, dp_size: int) -> tuple[int, int]:
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    if world != dp_size or not 0 <= rank < world:
        raise ValueError(
            f"CatCCOS LatentMoE requires EP to match DP under TP1, got DP={dp_size}, EP={world}, rank={rank}"
        )
    return world, rank


class LatentMoERuntime:
    """Own the SHMEM session and one compiled program per decode size."""

    def __init__(self, group, cache_dir: Path, sizes: tuple[int, ...], dp_size: int):
        world, rank = _ep_topology(group, dp_size)
        self.rank = rank
        self.group = group
        self.world = world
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

        device = torch.npu.current_device()
        self.workers = launcher.get_block_num(-1, device)
        # The kernel's HY4 layout defines the supported EP sizes and local expert count.
        sizes = _program_sizes(sizes, hy4_flash_layout(1, workers=self.workers, world=world))
        layouts = {n: hy4_flash_layout(n, workers=self.workers, world=world) for n in sizes}
        # CatCCOS resolves SHMEM bitcode in the active Catlass cache. Build
        # it once in the same rank-local directory used for every specialization.
        path = cache_dir / f"ep_{world}_rank_{rank}_workers_{self.workers}"
        with set_env_var("CATLASS_DSL_CACHE_DIR", str(path)):
            _bc_compile.autobuild_on_import()
            _bc_compile.get_bitcode("aiv")
            _bc_compile.get_bitcode("mix_aiv")
        self.sizes = sizes
        all_specs = {n: launcher.workspace_specs(layout, self.workers) for n, layout in layouts.items()}
        self.programs = {}
        needed = sum(launcher.symmetric_bytes(layout, self.workers) for layout in layouts.values())
        # Reserve space for allocator alignment in addition to the payload.
        heap = max(256 * 1024**2, needed + len(sizes) * len(launcher.SYMMETRIC_NAMES) * 2**21)
        # Reuse vLLM's EP CPU group. The standalone launcher manages its own process group.
        ids = [shmem.aclshmem_get_unique_id() if rank == 0 else None]
        if world > 1:
            # Symmetric allocations must have identical shapes and ordering on every rank.
            plans = [None] * world
            dist.all_gather_object(plans, (sizes, self.workers, heap), group=group)
            if any(plan != plans[0] for plan in plans):
                raise ValueError("CatCCOS LatentMoE requires identical workspace plans across EP ranks")
            dist.broadcast_object_list(ids, src=dist.get_global_rank(group, 0), group=group)
        with ExitStack() as stack:
            check_shmem(shmem.aclshmem_init_using_unique_id(rank, world, heap, ids[0]), "shmem_init")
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
        layout = self.programs[self.sizes[0]].layout
        if (moe.ep_size, moe.ep_rank, moe.n_local_physical_experts) != (
            layout.world,
            self.rank,
            layout.experts_per_rank,
        ):
            raise ValueError("HY4-Flash expert mapping does not match the CatCCOS EP group and layout")
        weights = pack_layer(layout, moe)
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

    def forward(self, x, logits, bias, scale, max_tokens):
        runtime = self.runtime
        if max_tokens is None:
            # A direct eager caller may have no forward metadata.
            count = torch.tensor(x.shape[0], device="cpu")
            if runtime.world > 1:
                dist.all_reduce(count, op=dist.ReduceOp.MAX, group=runtime.group)
            max_tokens = int(count)
        if max_tokens < x.shape[0]:
            raise ValueError("LatentMoE received a DP maximum below the local token count")
        if not max_tokens:
            return x
        sizes = runtime.sizes
        if max_tokens <= sizes[-1]:
            return self._launch(x, logits, bias, scale, sizes[bisect_left(sizes, max_tokens)])

        # Drive every rank from the same global row count, even when its
        # local shard is exhausted. Preserve the full-batch gate projection.
        parts = []
        for start in range(0, max_tokens, sizes[-1]):
            end = min(start + sizes[-1], max_tokens)
            capacity = sizes[bisect_left(sizes, end - start)]
            scores = logits[start:end] if logits is not None else None
            parts.append(self._launch(x[start:end], scores, bias, scale, capacity))
        return torch.cat(parts, dim=0)

    def _launch(self, x, logits, bias, scale, capacity):
        size = x.shape[0]
        program = self.runtime.programs[capacity]
        tensors = program.tensors
        route = tensors["topk_ids"].view(capacity, TOP_K)
        # Idle ranks still serve remote experts and must enter the same collective.
        if size:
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
            tensors["x"][:size].copy_(x)
            route[:size].copy_(ids)
            tensors["topk_weights"][:size].copy_(probs)
        if size < capacity:
            route[size:].copy_(program.dummy.expand(capacity - size, TOP_K))
            tensors["topk_weights"][size:].zero_()
            tensors["x"][size:].zero_()
        program.artifact(*self.args[capacity], block_num=self.runtime.workers)
        # The next layer reuses the same output buffer.
        return tensors["output"][:size].clone()
