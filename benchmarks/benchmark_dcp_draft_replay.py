# SPDX-License-Identifier: Apache-2.0
"""Compare CPU preparation for one MLA DCP draft FULL graph replay across trusted revisions.

    python benchmarks/benchmark_dcp_draft_replay.py --vllm-root ../vllm --output replay.json

Run in the Ascend checkout with both Git histories, NumPy and CPU PyTorch.
Time _multi_step_decode through graph task binding, including the initial
metadata build. Steps exclude draft prefill. Each group has one FIA layer
with identical DCP geometry. Device operations, RoPE, mask creation, graph
execution and stream updates are stubbed. Results are per rank, in us.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import platform
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field, make_dataclass, replace
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

try:
    import psutil
except ImportError:
    psutil = None


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], encoding="utf-8").strip()


def load_runtime(root, revision, upstream, upstream_revision, rank):
    """Compile selected original definitions in separate modules, bypassing native imports."""
    mod = ModuleType("dcp_" + revision)
    sys.modules[mod.__name__] = mod
    group = SimpleNamespace(rank_in_group=rank)
    unused = type("UnusedBuilder", (), {})
    vars(mod).update(
        torch=SimpleNamespace(**(vars(torch) | {"npu": SimpleNamespace(current_stream=lambda: None)})),
        copy=copy,
        contextmanager=contextmanager,
        Enum=Enum,
        ReplayStub=ReplayStub,
        _BUILD_ATTN_METADATA_MODULE=mod,
        logger=SimpleNamespace(info_once=lambda *a: None),
        CUDAGraphMode=SimpleNamespace(FULL=1),
        BatchExecutionDescriptor=make_dataclass(
            "BatchExecutionDescriptor", ["cg_mode", "num_tokens", "num_reqs"], frozen=True
        ),
        AscendInputBuffers=SimpleNamespace,
        prepare_dcp_local_seq_lens=lambda out, *a: out,
        np=np,
        dataclass=dataclass,
        field=field,
        replace=replace,
        get_dcp_group=lambda: group,
        vllm_version_is=lambda version: False,
        uses_turboquant_groups=lambda groups: False,
        AscendDSAMetadataBuilder=unused,
        AscendDSAV41MetadataBuilder=unused,
        QSAMetadataBuilder=unused,
        GDNAttentionMetadataBuilder=unused,
        AscendAttentionState=SimpleNamespace(ChunkedPrefill=1, DecodeOnly=2),
        AscendSFAMetadataBuilder=unused,
    )

    def load(path, *functions, classes=None, bases=None):
        classes, bases = classes or {}, bases or {}
        repo, ref = (upstream, upstream_revision) if path.startswith("vllm/") else (root, revision)
        filename = f"{ref}:{path}"
        nodes = []
        for node in ast.parse(git(repo, "show", filename)).body:
            if isinstance(node, ast.ClassDef) and node.name in classes:
                # Keep the original dataclass fields, properties, and super() calls.
                node.body = [n for n in node.body if not isinstance(n, ast.FunctionDef) or n.name in classes[node.name]]
                if node.name in bases:
                    node.bases = [ast.Name(id=b, ctx=ast.Load()) for b in bases[node.name]]
                nodes.append(node)
            elif (
                isinstance(node, ast.FunctionDef)
                and node.name in functions
                or isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", "") in functions
            ):
                nodes.append(node)
        tree = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
        exec(compile(tree, filename, "exec"), vars(mod))

    load("vllm/v1/attention/backend.py", classes={"CommonAttentionMetadata": ["replace"]})
    load("vllm/v1/attention/backends/utils.py", "get_dcp_local_seq_lens")
    load(
        "vllm/v1/worker/utils.py",
        "groups_with_metadata_builders",
        classes={"AttentionGroup": ["build_metadata", "get_metadata_builder", "_with_kernel_block_table"]},
    )
    mod.is_pd_decode_recompute_scheduler_enabled = lambda config=None: False
    load(
        "vllm_ascend/attention/utils.py",
        "split_decodes_and_prefills",
        classes={"AscendCommonAttentionMetadata": ["pcp_partitioned"]},
    )
    load(
        "vllm_ascend/attention/mla_v1.py",
        "BUILD_METADATA_STEP_PREFILL",
        "BUILD_METADATA_STEP_DECODE",
        classes={
            "AscendMLADecodeMetadata": [],
            "AscendMLAMetadata": ["__post_init__"],
            "AscendMLAMetadataBuilder": [
                "build",
                "set_num_actual_tokens",
                "get_block_table_size",
                "build_decode_metadata",
                "needs_dcp_lens_cache",
            ],
        },
        bases={"AscendMLAMetadataBuilder": []},
    )
    load(
        "vllm_ascend/attention/context_parallel/mla_cp.py",
        classes={
            "MLADCPParamProvider": ["layer_name", "resolve"],
            "AscendMLADCPDecodeMetadata": ["update_dcp_seq_lens_cpu"],
            "AscendMlaDCPMetadataBuilder": ["build_decode_metadata"],
        },
        bases={"AscendMlaDCPMetadataBuilder": ["AscendMLAMetadataBuilder"]},
    )
    load("vllm_ascend/worker/v2/attn_utils.py", "build_attn_metadata", "build_attn_metadata_factory")
    load(
        "vllm_ascend/worker/dcp_utils.py",
        classes={"DCPManager": ["__init__", "prepare_draft_dcp_metadata_inputs", "prepare_dcp_local_seq_lens_cpu"]},
    )
    load("vllm_ascend/attention/context_parallel/common_cp.py", classes={"CPKVScope": []})
    load(
        "vllm_ascend/compilation/updatable_graph.py",
        classes={
            "StepContextSource": ["get"],
            "SharedSource": ["get"],
            "UpdatableGraph": ["resolve_tasks"],
            "GraphUpdateTask": ["bind"],
        },
        bases={"UpdatableGraph": []},
    )
    load(
        "vllm/v1/worker/gpu/spec_decode/speculator.py",
        classes={"DraftModelSpeculator": ["_build_uniform_attn_metadata", "_build_attn_metadata", "max_model_len"]},
        bases={"DraftModelSpeculator": []},
    )
    load(
        "vllm_ascend/worker/v2/spec_decode/draft_metadata.py",
        "active_draft_request_count",
        "draft_metadata_request_count",
    )
    draft = "vllm_ascend/worker/v2/spec_decode/target_dependent_ar/"
    load(
        draft + "speculator.py",
        classes={
            "AscendTargetDependentARSpeculator": [
                "_multi_step_decode",
                "_build_attn_metadata",
                "_get_seq_lens_cpu",
                "_calc_next_seq_lens_cpu",
                "build_draft_attn_metadatas",
                "_init_decode_draft_attn_metadatas",
                "_update_decode_attn_metadata",
                "_has_dcp_fia_decode",
                "build_param_source",
                "build_fia_params",
                "build_fia_params_dcp",
            ]
        },
        bases={"AscendTargetDependentARSpeculator": ["DraftModelSpeculator"]},
    )
    load(
        draft + "aclgraph.py",
        classes={"AutoRegressiveAclGraphManager": ["run_fullgraph", "_updatable_graph_replay"]},
        bases={"AutoRegressiveAclGraphManager": ["ReplayStub"]},
    )
    return mod


class ReplayStub:
    def run_fullgraph(self, desc):
        pass


def make_case(mod, batch, groups, steps, args):
    """Run through the upstream uniform builder, MLA groups and graph task binding."""
    lengths = torch.arange(batch, dtype=torch.int32) * 157 % 8192 + 1
    lengths[-1] = 8191
    spec = mod.AscendTargetDependentARSpeculator()
    spec.num_speculative_steps = steps + 1
    spec.supports_decode_metadata_update = False
    spec.use_dcp = True
    spec.attn_architecture = "MLA"
    spec.dcp_size = args.dcp
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=8192),
        parallel_config=SimpleNamespace(
            cp_kv_cache_interleave_size=args.interleave, decode_context_parallel_size=args.dcp
        ),
    )
    spec.draft_vllm_config = spec.vllm_config
    spec.dcp_manager = mod.DCPManager(args.dcp, args.rank, spec.vllm_config)
    spec.model_state = SimpleNamespace(attn_metadata={})
    spec._sparse_kv_offload_metadata = SimpleNamespace(build_kwargs=lambda *a: None)
    spec.target_input_buffers = SimpleNamespace(seq_lens_cpu=lengths)
    spec.input_batch = SimpleNamespace(
        num_reqs=batch,
        is_prefilling_np=np.zeros(batch, dtype=bool),
        seq_lens_np=lengths.numpy(),
        seq_lens_cpu_upper_bound=lengths,
    )
    spec.arange_np = np.arange(batch + 1, dtype=np.int32)
    spec.draft_is_prefilling = torch.zeros(batch, dtype=torch.bool)
    spec.input_buffers = SimpleNamespace(
        positions=lengths.long(),
        seq_lens=lengths.clone(),
        dcp_local_seq_lens=torch.zeros_like(lengths),
        query_start_loc=torch.from_numpy(spec.arange_np),
        draft_seq_lens_cpus=[torch.zeros_like(lengths) for _ in range(steps)],
    )
    spec.block_tables = SimpleNamespace(
        cp_rank=args.rank,
        cp_interleave=args.interleave,
        input_block_tables=[torch.zeros(batch, 64, dtype=torch.int32)] * groups,
        slot_mappings=torch.zeros((groups, batch), dtype=torch.long),
    )
    spec.kv_cache_config = SimpleNamespace(kv_cache_groups=range(groups), global_kv_cache_groups=())
    spec.draft_attn_layer_names = [str(i) for i in range(groups)]
    spec.attn_groups = []
    for i, name in enumerate(spec.draft_attn_layer_names):
        builder = mod.AscendMlaDCPMetadataBuilder()
        builder.use_pcp = builder.use_mla_rope = False
        builder.nope_zero_rope_cache = builder.flashmla_state = None
        builder.attn_mask_builder = SimpleNamespace(get_splitfuse_attn_mask=lambda: None)
        builder.model_config = SimpleNamespace(get_head_size=lambda: 576)
        builder.metadata_cls = mod.AscendMLAMetadata
        builder.use_dcp = True
        builder.dcp_size, builder.dcp_rank, builder.cp_local_block_size = args.dcp, args.rank, args.interleave
        builder.decode_threshold = builder.reorder_batch_threshold = 1
        builder.vllm_config = spec.vllm_config
        spec.attn_groups.append(
            [
                mod.AttentionGroup(
                    backend=type(builder),
                    layer_names=[name],
                    kv_cache_spec=None,
                    kv_cache_group_id=i,
                    metadata_builders=[builder],
                )
            ]
        )

    desc = mod.BatchExecutionDescriptor(cg_mode=mod.CUDAGraphMode.FULL, num_reqs=batch, num_tokens=batch)
    manager = mod.AutoRegressiveAclGraphManager()
    spec.decode_cudagraph_manager = manager
    manager.speculator = spec
    manager.is_draft_model_prefill = False
    manager.update_stream = SimpleNamespace(wait_stream=lambda stream: None)
    graph = mod.UpdatableGraph()
    providers = [mod.MLADCPParamProvider(name, mod.CPKVScope.FULL, batch) for name in spec.draft_attn_layer_names]
    graph.provider_sizes = dict.fromkeys(providers, steps)
    graph.tasks = [
        mod.GraphUpdateTask(None, {"actual_seq_kvlen": []}, provider, step, None, None)
        for step in range(steps)
        for provider in providers
    ]
    manager.graphs = {desc: graph}

    def run():
        spec._multi_step_decode(batch, False, desc, None)

    # Instrument only the correctness pass, including the initial builder.
    calls = 0
    original = mod.get_dcp_local_seq_lens

    def counted(*a, **kw):
        nonlocal calls
        calls += 1
        return original(*a, **kw)

    def verify(stream, tasks):
        if len(tasks) != steps * groups:
            raise AssertionError("Missing replay tasks")
        for task in tasks:
            expected = []
            for n in lengths.tolist():
                cycles, rem = divmod(min(n + task.provider_index + 1, 8192), args.dcp * args.interleave)
                expected.append(
                    cycles * args.interleave + min(args.interleave, max(0, rem - args.rank * args.interleave))
                )
            if task.kwargs["actual_seq_kvlen"] != expected:
                raise AssertionError(f"Incorrect lengths for step {task.provider_index + 1}")

    graph.update = verify
    mod.get_dcp_local_seq_lens = counted
    try:
        run()
    finally:
        mod.get_dcp_local_seq_lens = original
        graph.update = lambda stream, tasks: None
    if not calls:
        raise AssertionError("The case did not exercise FIA host partitioning")
    return run, calls


def time_block(run, iterations):
    start = time.perf_counter_ns()
    for _ in range(iterations):
        run()
    return (time.perf_counter_ns() - start) / (iterations * 1000)


def benchmark(modules, batch, groups, steps, args):
    (before, old_calls), (after, new_calls) = [make_case(m, batch, groups, steps, args) for m in modules]
    for _ in range(args.warmup):
        before()
        after()
    samples = []
    gc.collect()
    gc.disable()
    try:
        for i in range(args.rounds):
            order = (before, after) if i % 2 == 0 else (after, before)
            pair = [time_block(fn, args.iterations) for fn in order]
            samples.append(pair if i % 2 == 0 else pair[::-1])
    finally:
        gc.enable()
    old, new = zip(*samples)
    delta = [a - b for a, b in samples]
    return dict(
        steps=steps,
        batch=batch,
        groups=groups,
        before_calls=old_calls,
        after_calls=new_calls,
        before_us=statistics.median(old),
        after_us=statistics.median(new),
        saved_us=statistics.median(delta),
        saved_pct=statistics.median(100 * (a - b) / a for a, b in samples),
        p10_saved_us=float(np.percentile(delta, 10)),
        p90_saved_us=float(np.percentile(delta, 90)),
        paired_us=samples,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--vllm-root", type=Path, default=Path("../vllm"))
    parser.add_argument("--baseline", default="334d8bf9485bff158404d77af0ca0adacf053aa6")
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--vllm-ref", default="99330f377dc502ffdfeec5a9912aa884f61cf871")
    parser.add_argument("--batches", type=int, nargs="+", default=[8, 128])
    parser.add_argument("--groups", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--dcp", type=int, default=8)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--cpu", type=int, help="Pin this process to a logical CPU (requires psutil)")
    parser.add_argument("--interleave", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("draft_replay.json"))
    args = parser.parse_args()
    if args.dcp < 2 or not 0 <= args.rank < args.dcp:
        parser.error("DCP must be >= 2 with 0 <= rank < DCP")
    if min(*args.batches, *args.groups, *args.steps, args.interleave, args.warmup, args.rounds, args.iterations) < 1:
        parser.error("sizes and iteration counts must be positive")
    if args.cpu is not None:
        if psutil is None or not hasattr(psutil.Process, "cpu_affinity"):
            parser.error("--cpu requires psutil with CPU affinity support")
        psutil.Process().cpu_affinity([args.cpu])
    torch.set_num_threads(1)
    revisions = [git(args.root, "rev-parse", "--verify", ref + "^{commit}") for ref in (args.baseline, args.candidate)]
    upstream = git(args.vllm_root, "rev-parse", "--verify", args.vllm_ref + "^{commit}")
    modules = [load_runtime(args.root, ref, args.vllm_root, upstream, args.rank) for ref in revisions]
    report = dict(
        settings=vars(args),
        revisions=revisions,
        vllm=upstream,
        cpu=platform.processor(),
        platform=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        scope=__doc__,
        results=[],
    )
    print("steps     batch groups   calls   before_us   after_us   saved_us   saved_%    p10..p90_us")
    for batch in args.batches:
        for groups in args.groups:
            for steps in args.steps:
                row = benchmark(modules, batch, groups, steps, args)
                report["results"].append(row)
                print(
                    "{steps:5}     {batch:5} {groups:5}   {before_calls:2}->{after_calls}   {before_us:9.2f}"
                    "  {after_us:9.2f}  {saved_us:9.2f}  {saved_pct:8.2f}    "
                    "{p10_saved_us:.2f}..{p90_saved_us:.2f}".format(**row),
                    flush=True,
                )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
