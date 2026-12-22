# SPDX-License-Identifier: Apache-2.0
"""One isolated native ACL manager per full descriptor / tier / generation."""

import contextlib
import copy
import hashlib
import importlib.metadata
import inspect
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist

from .consensus import ProtocolError, validate_startup

CAPTURE = ContextVar("target_megamoe_capture", default=None)


@torch.inference_mode(False)
def gather(group, data):
    values = [None] * group.world_size
    dist.all_gather_object(values, data, group=group.cpu_group)
    return values


def preflight(runner, cfg):
    from vllm.distributed import get_dp_group, get_ep_group

    from vllm_ascend.third_party.deepgemm import load_deepgemm

    dp, ep = get_dp_group(), get_ep_group()
    try:
        from vllm.v1.worker.gpu import dp_utils, model_runner

        if not all(getattr(module, "BATCH_POLICY_VERSION", None) == 1 for module in (dp_utils, model_runner)):
            raise RuntimeError("apply tools/megamoe_autocore/vllm.patch to the matching vLLM checkout first")
        cfg.check_runner(runner)
        transfer = runner.vllm_config.kv_transfer_config
        dg = load_deepgemm()
        props = torch.npu.get_device_properties(torch.npu.current_device())
        args = ("low_latency", "num_ai_cores")
        if not all(
            a in inspect.signature(dg.fp8_fp4_mega_moe).parameters and a in (dg._C.fp8_fp4_mega_moe.__doc__ or "")
            for a in args
        ):
            raise RuntimeError("missing core parameters in Python or native binding")
        if props.cube_core_num != 28 or "950DT" not in props.name:
            raise RuntimeError("requires 28 available 950DT AIC")
        root = Path(dg.__file__).parent
        headers = sorted((root / "include").rglob("*.hpp")) + sorted((root / "csrc").rglob("*.hpp"))
        if not any(p.name == "mega_moe.hpp" for p in headers):
            raise RuntimeError("missing MegaMoE JIT headers")
        digest = hashlib.sha256()
        for path in headers:
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
        index = Path(runner.model_config.model) / "model.safetensors.index.json"
        manifest = dict(
            config=asdict(cfg),
            model=runner.model_config.model,
            device=props.name,
            shared_prefix=cfg.shared_prefix_benchmark(runner),
            forced_eplb=runner.ascend_config.enable_force_eplb,
            kv_connector=transfer.kv_connector if transfer else None,
            local_decode=bool(transfer and transfer.get_from_extra_config("local_decode_benchmark", False)),
            weight_index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
            versions={pkg: importlib.metadata.version(pkg) for pkg in ("vllm", "torch-npu", "deep-gemm")},
            dp=list(dp.ranks),
            ep=list(ep.ranks),
            jit=digest.hexdigest(),
            torch=torch.__version__,
            extension=hashlib.sha256(Path(dg._C.__file__).read_bytes()).hexdigest(),
            capacity=runner.vllm_config.scheduler_config.max_num_batched_tokens,
        )
    except Exception as exc:
        manifest = dict(error=repr(exc))
    manifests = gather(dp, manifest)
    if any("error" in m for m in manifests):
        raise RuntimeError(f"autocore startup failed: {manifests}")
    validate_startup(dp.ranks, ep.ranks, manifests)
    return dp, manifest


@dataclass
class Capture:
    cores: int
    counters: dict = field(default_factory=dict)

    def kwargs(self, experts, x):
        if (
            tuple(x.shape) != (256, 5120)
            or x.dtype != torch.bfloat16
            or (
                experts.num_experts,
                experts.num_logical_experts,
                experts.topk,
                experts.num_shared_experts,
                experts.intermediate,
                experts.activation_clamp,
            )
            != (416, 384, 6, 1, 2304, 10)
            or experts.use_activation_4bit
            or experts.expert_tokens is None
            or experts.expert_tokens.numel() != 26
        ):
            raise RuntimeError("unexpected target MegaMoE layer or packing")
        self.counters[id(experts)] = experts.expert_tokens
        return dict(low_latency=True, num_ai_cores=self.cores)


class Variants:
    def __init__(self, cfg, group, manifest):
        self.cfg, self.group, self.manifest = cfg, group, manifest
        self.epoch = 1
        self.managers = {}
        self.ledger = []
        self.desc = None
        self.counters = ()
        self.probe = 0
        self.probe_seen = 0
        self.runtime = None

    def prepare(self, manager, capture):
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity

        self.cfg.check_runner(manager.model_runner)
        desc = manager.dispatch(64, 256, 4, 0, max_query_len=4)
        if (
            desc not in manager.graphs
            or desc.cg_mode != CUDAGraphMode.FULL
            or desc.num_tokens != 256
            or desc.num_reqs != 64
            or desc.num_active_loras
            or desc.num_ubatches != 1
            or (desc.uniform_token_count, desc.max_query_len) not in ((4, None), (4, 4), (None, 4))
        ):
            raise RuntimeError(f"missing exact hot FULL descriptor: {desc}")
        if self.managers:
            raise RuntimeError("drain variants before recapture")
        self.desc = desc
        blocks = manager.model_runner.kv_cache_config.num_blocks
        kv_tokens, _ = get_kv_cache_capacity(manager.vllm_config, manager.model_runner.kv_cache_config)
        # Benchmark requests share 130944 tokens and reserve a private suffix
        # plus 4096 decode tokens. Normal traffic needs an independent 128K per request.
        needed_tokens = 130944 + 64 * (128 + 4096) if self.manifest["shared_prefix"] else 64 * 131072
        if min(gather(self.group, kv_tokens)) < needed_tokens:
            raise RuntimeError(f"KV capacity estimate below {needed_tokens} tokens")
        minimum = min(gather(self.group, blocks))
        if minimum < self.cfg.min_kv_blocks:
            raise RuntimeError(f"KV budget floor {self.cfg.min_kv_blocks}, got {minimum}")
        for n in self.cfg.candidates:
            free = torch.npu.mem_get_info()[0]
            need = max([r["delta"] for r in self.ledger] + [128 << 20])
            if min(gather(self.group, free)) < (self.cfg.min_free_mib << 20) + need:
                break
            variant = copy.copy(manager)
            variant._capture_descs = {desc.cg_mode: [desc]}
            variant.graphs = {}
            variant._graphs_captured = False
            variant.hidden_states = variant.intermediate_tensors = None
            variant.aux_hidden_states = []
            variant.recovery_replayed_graphs = None
            variant.pool = torch.npu.graph_pool_handle()
            variant.batch_policy = None
            variant.variants = None
            ctx = Capture(n)
            token = CAPTURE.set(ctx)
            try:
                capture(variant)
            finally:
                CAPTURE.reset(token)
            torch.npu.synchronize()
            after = torch.npu.mem_get_info()[0]
            row = dict(
                cores=n,
                delta=free - after,
                allocated=torch.npu.memory_allocated(),
                reserved=torch.npu.memory_reserved(),
                free=after,
                blocks=minimum,
                local_blocks=blocks,
                kv_tokens=kv_tokens,
                peak_allocated=torch.npu.max_memory_allocated(),
                peak_reserved=torch.npu.max_memory_reserved(),
                layers=len(ctx.counters),
                descriptor=str(desc),
                graph_epoch=self.epoch,
            )
            self.ledger.append(row)
            expected = manager.model_runner.model_config.hf_text_config.num_hidden_layers
            valid = len(ctx.counters) == expected and desc in variant.graphs and after >= self.cfg.min_free_mib << 20
            if not all(gather(self.group, valid)):
                continue
            self.managers[n] = variant
            self.counters = tuple(ctx.counters.values())
        if 20 not in self.managers or (self.cfg.mode == "fixed" and self.cfg.fixed_cores not in self.managers):
            raise RuntimeError(f"autocore graph capacity or target coverage failed: {self.ledger}")
        registry = (str(desc), list(self.managers), len(self.counters), self.epoch, minimum)
        validate_startup(self.manifest["dp"], self.manifest["ep"], gather(self.group, registry))

    @torch.inference_mode()
    def verify(self, runner):
        # Optional launch audit ends before Runtime exists. No steady-state profiling.
        ctx = contextlib.nullcontext()
        if self.cfg.profile_startup:
            import torch_npu

            prof = torch_npu.profiler
            ctx = prof.profile(
                activities=[prof.ProfilerActivity.NPU],
                on_trace_ready=prof.tensorboard_trace_handler(
                    f"{self.cfg.log_dir}-probes/rank{self.group.rank_in_group}"
                ),
                experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1),
            )
        with ctx:
            self._verify_replays(runner)
        if self.cfg.profile_startup:
            dist.barrier(group=self.group.cpu_group)

    def _verify_replays(self, runner):
        order = list(self.managers)
        reference = None
        invalid = set()
        try:
            for n in order + order[-2::-1]:
                self.probe, self.probe_seen = n, 0
                hidden, _ = runner._dummy_run(256, uniform_decode=True, skip_eplb=True)
                torch.npu.synchronize()
                if not all(gather(self.group, self.probe_seen == n and hidden is not None)):
                    raise ProtocolError("startup replay missed the selected graph")
                output = hidden.detach().cpu()
                if reference is None:
                    reference = output.clone()
                ok = bool(torch.isfinite(output).all()) and torch.equal(output, reference)
                if not all(gather(self.group, ok)):
                    invalid.add(n)
                row = next(r for r in self.ledger if r["cores"] == n)
                row.setdefault("startup_probes", []).append(
                    dict(equal_to_20=ok, shape=list(output.shape), dtype=str(output.dtype))
                )
            if 20 in invalid or (self.cfg.mode == "fixed" and self.cfg.fixed_cores in invalid):
                raise ProtocolError(f"startup hidden-state check failed for {invalid}")
            for n in sorted(invalid):
                self.managers.pop(n).release_graphs()
        finally:
            self.probe = 0

    def replay(self, desc, cores):
        if desc != self.desc or cores not in self.managers:
            raise ProtocolError("agreed graph absent at dispatch")
        if self.probe:
            self.probe_seen = cores
        # Keep the native Engram, UpdatableGraph, update_stream and finish_replay path.
        return self.managers[cores].run_fullgraph(desc)

    def invalidate(self):
        torch.npu.synchronize()
        if self.runtime is not None:
            self.runtime.close()
        self.runtime = None
        for manager in self.managers.values():
            manager.release_graphs()
        self.managers.clear()
        self.counters = ()
        self.ledger.clear()
        self.epoch += 1
