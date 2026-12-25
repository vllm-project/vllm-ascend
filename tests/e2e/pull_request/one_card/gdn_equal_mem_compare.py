# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Equal-memory system-level comparison harness for the GDN int8 state pool.

Local NPU measurement harness derived from the equal-input harness
(``4.7-e2e_three_state_equal_input.py``, md5 ``65837b92474c72ac7f101722fe070780``)
via the 6.7 experiment copy (``6.7-e2e_equal_mem.py``,
md5 ``2cdd21d27feee632e1baf26d1c5df5bc``); the declared changes against the
4.7 source are kept verbatim below (D1/D2/D3).

This is a standalone measurement script, NOT a pytest assertion suite: it
boots a full LLM engine on one Ascend NPU card and writes a JSON result file.
It is therefore not collected by pytest and carries no CI time budget entry;
run it manually on an NPU host. All default paths/identifiers reproduce the
6.7 equal-memory experiment environment and are overridable via CLI flags.

Declared changes vs the 4.7 equal-input source (the byte-level copy base):
  D1 +arg ``--num-gpu-blocks-override`` (default None) -> passed through
     ``LLM()`` to EngineArgs (A3 pool-pinning measurement)
  D2 result gains ``num_gpu_blocks_override`` / ``expected_decode_tokens`` /
     ``decode_concurrency`` fields
  D3 header docstring, this provenance note
Behavior-preserving PR adaptation of the 6.7 copy:
  S1 all module-level CLI parsing / env setup / heavy imports moved into
     ``main()``, so importing this file has no side effects;
  S2 model / custom-op vendor path / carrier-worktree paths became CLI
     flags with the same defaults as the 6.7 run (``--worktree`` defaults
     to None and skips the code-state fingerprint section, which targeted
     the local experiment worktree);
  S3 the card-4 device convention (env default + ``npu-smi`` parse) is
     kept as-is for reproduction fidelity.

==== 原头注释（6.7 副本身份说明，保留） ====
6.7 等显存对比 harness：4.7-e2e_three_state_equal_input.py（md5 65837b92）的字节级副本 + 声明改动。
声明改动（仅 3 项，其余逐字节同 4.7）：
  D1 +arg --num-gpu-blocks-override（默认 None）→ LLM() 透传 EngineArgs（A3 池钉测用）
  D2 result 增加 num_gpu_blocks_override / expected_decode_tokens / decode_concurrency 字段
  D3 头部 docstring 本说明
等输入口径（ignore_eos、128 tokens/seq、seed、TTFT/bs1/bsN 三段、0.85 预算）零改动。

4.7 e2e 等输入对比（off vs on 终态）：3.2 harness（=2.3 字节级副本 08bdd841）的唯一改动副本。

与 3.2 口径完全一致（模型/LLM 参数/seed/prompts/metrics/统计口径），唯一差异：
  - sp_greedy 增加 ignore_eos=True（max_tokens=128/序列保持 3.2 不变）——
    3.2 中 off 态 bs32 贪婪轨迹提前 EOS（3359 tokens）vs on 态满 4096，
    吞吐/wall 口径混入轨迹差；本轮两态输出 token 数强制相等：
    bs1 = 128 tokens、bs32 = 32×128 = 4096 tokens（3.2 中 bs1 本就两态 128）。
  - result 增加 equal_input 字段（ignore_eos/max_tokens/期望 token 数）留证。
每组独立全新编译由外层 run 脚本负责（VLLM_DISABLE_COMPILE_CACHE=1 +
清 /root/.cache/vllm/torch_compile_cache）。
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

LOG_LINES = []

DEFAULT_MODEL = "/home/z30066236/models/Qwen3.6-27B-W8A8"
DEFAULT_CUSTOM_OPP_PATH = "/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Equal-memory (same gpu_memory_utilization budget) off/on comparison for the "
        "GDN int8 state pool; equal-input decode protocol (ignore_eos, 128 tokens/seq).",
    )
    parser.add_argument("--state", choices=["off", "on"], required=True)
    parser.add_argument("--fused", action="store_true", help="enable the 2.2 fused decode op (G4)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--num-gpu-blocks-override", type=int, default=None)  # D1: 6.7 A3 池钉测
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="S2: 6.7 default kept")
    parser.add_argument("--custom-opp-path", default=DEFAULT_CUSTOM_OPP_PATH, help="S2: 6.7 default kept")
    parser.add_argument(
        "--worktree",
        default=None,
        help="S2: optional carrier worktree for the code-state fingerprint (6.7 local convention; "
        "default None skips that section)",
    )
    return parser


def npu_smi_mem():
    """Parse card-4 HBM used/total (MiB) from the npu-smi info table."""
    try:
        out = subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)
        lines = out.splitlines()
        for i, ln in enumerate(lines):
            if "| 4 " in ln and "910B3" in ln and i + 1 < len(lines):
                m = re.search(r"(\d+)\s*/\s*(\d+)\s*\|?\s*$", lines[i + 1])
                if m:
                    return {"hbm_used_MiB": int(m.group(1)), "hbm_total_MiB": int(m.group(2))}
        return {"parse_error": out[-200:]}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def make_prompts(ntok, seed):
    import random

    rng = random.Random(seed)
    words = [
        "the",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "lazy",
        "dog",
        "deep",
        "learning",
        "model",
        "runs",
        "fast",
        "on",
        "chip",
        "data",
        "stream",
        "state",
        "cache",
        "token",
    ]
    nwords = int(ntok / 1.3)
    return " ".join(rng.choice(words) for _ in range(nwords))


def _dig(obj, path):
    cur = obj
    for p in path.split("."):
        cur = getattr(cur, p, None)
        if cur is None:
            return None
    return cur


def dump_kv_cache_config(llm):
    """Best-effort runtime dump of KVCacheConfig from the engine core."""
    eng = llm.llm_engine
    client = getattr(eng, "engine_core", None)
    client_type = type(client).__name__ if client is not None else None
    paths = [
        "engine_core.scheduler.kv_cache_manager.kv_cache_config",
        "engine_core.kv_cache_manager.kv_cache_config",
    ]
    kcc = None
    used_path = None
    for p in paths:
        obj = _dig(client, p)
        if obj is not None:
            kcc = obj
            used_path = p
            break
    if kcc is None:
        return {
            "engine_core_client": client_type,
            "status": "unavailable",
            "tried_paths": paths,
        }
    out = {"engine_core_client": client_type, "status": "ok", "path": used_path}
    try:
        out["num_blocks"] = getattr(kcc, "num_blocks", None)
        tensors = getattr(kcc, "kv_cache_tensors", None)
        out["kv_cache_tensors_sizes"] = [getattr(t, "size", None) for t in (tensors or [])]
        groups = []
        for g in getattr(kcc, "kv_cache_groups", None) or []:
            spec = getattr(g, "kv_cache_spec", None)
            if spec is None:
                groups.append({"type": "unknown"})
                continue
            groups.append(
                {
                    "type": type(spec).__name__,
                    "block_size": getattr(spec, "block_size", None),
                    "page_size_bytes": getattr(spec, "page_size_bytes", None),
                    "page_size_padded": getattr(spec, "page_size_padded", None),
                    "unpadded_page_size_bytes": getattr(spec, "unpadded_page_size_bytes", None),
                    "num_kv_heads": getattr(spec, "num_heads", None),
                    "num_states": getattr(spec, "num_states", None),
                    "shapes": [list(map(int, s)) for s in (getattr(spec, "shapes", None) or [])],
                    "dtypes": [str(d) for d in (getattr(spec, "dtypes", None) or [])],
                    "num_layers": len(getattr(g, "layer_names", None) or []),
                }
            )
        out["groups"] = groups
        bpb = out["kv_cache_tensors_sizes"]
        out["bytes_per_block_derived"] = (bpb[0] // out["num_blocks"]) if (bpb and out["num_blocks"]) else None
    except Exception as e:  # noqa: BLE001
        out["dump_error"] = repr(e)
    return out


def main(argv=None):
    args = _build_parser().parse_args(argv)

    os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "4")
    os.environ.setdefault("ASCEND_CUSTOM_OPP_PATH", args.custom_opp_path)

    if args.state == "on":
        os.environ["VLLM_ASCEND_GDN_STATE_QUANT"] = "1"
        os.environ["VLLM_ASCEND_GDN_STATE_BITS"] = "8"
    else:
        os.environ["VLLM_ASCEND_GDN_STATE_QUANT"] = "0"

    if args.fused:
        # Must happen before `import torch_npu` (ACL registry snapshots
        # ASCEND_CUSTOM_OPP_PATH at init; the env vars are inherited by the
        # EngineCore child process).  2.2 N4-proven three-way vendor layout.
        os.environ["VLLM_ASCEND_GDN_FUSED_RECURRENT"] = "1"
        from vllm_ascend.ops.gdn_fused_recurrent import prepare_vendor_env

        prepared = prepare_vendor_env()
        print(f"[fused-env] ASCEND_CUSTOM_OPP_PATH={prepared}")
    else:
        os.environ["VLLM_ASCEND_GDN_FUSED_RECURRENT"] = "0"

    import hashlib

    import torch  # S1: heavy imports live inside main() (no module-level side effects)
    import torch_npu  # noqa: F401 -- imported for its NPU backend registration side effect
    from vllm import LLM, SamplingParams

    def npu_mem_snapshot(tag):
        snap = {
            "tag": tag,
            "npu_allocated_GB": torch.npu.memory_allocated() / 2**30,
            "npu_reserved_GB": torch.npu.memory_reserved() / 2**30,
            "npu_smi_card4": npu_smi_mem(),
        }
        LOG_LINES.append(f"[mem] {tag}: smi={snap['npu_smi_card4']}")
        return snap

    if args.worktree:
        code_state = subprocess.check_output(["git", "-C", args.worktree, "diff", "HEAD"]).decode()
        # include untracked new files (gdn_fused_recurrent.py / triton state_quant.py)
        for untracked in ("vllm_ascend/ops/gdn_fused_recurrent.py", "vllm_ascend/ops/triton/mamba/state_quant.py"):
            p = os.path.join(args.worktree, untracked)
            if os.path.isfile(p):
                with open(p, "rb") as fh:
                    code_state += hashlib.md5(fh.read()).hexdigest()
        code_md5 = hashlib.md5(code_state.encode()).hexdigest()
        print(f"[code-state] worktree_diff_md5={code_md5} (incl. untracked 2.2/1.3 files)")
        LOG_LINES.append(f"[code-state] worktree_diff_md5={code_md5}")
    else:
        code_md5 = None
        LOG_LINES.append("[code-state] skipped (--worktree not given)")

    mem_baseline = npu_mem_snapshot("baseline_before_load")
    t0 = time.time()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        max_num_seqs=args.max_num_seqs,
        max_model_len=16384,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        enforce_eager=False,
        disable_log_stats=False,
        seed=args.seed,
        num_gpu_blocks_override=args.num_gpu_blocks_override,  # D1: 6.7 池钉测（None=自然池）
    )
    load_time = time.time() - t0
    mem_after_load = npu_mem_snapshot("after_load")

    kvcc_dump = dump_kv_cache_config(llm)
    LOG_LINES.append(f"[kvcc] {json.dumps(kvcc_dump, default=str)[:1200]}")

    tok = llm.get_tokenizer()
    p4k = make_prompts(4096, 11)
    p8k = make_prompts(8192, 22)
    n4k = len(tok.encode(p4k))
    n8k = len(tok.encode(p8k))
    LOG_LINES.append(f"[tok] 4K prompt={n4k} tokens, 8K prompt={n8k} tokens")

    # 4.7: ignore_eos 等输入控制（唯一改动）
    sp_greedy = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    # warmup（短请求 + 各长度的 1 次）
    llm.generate(["hello world"], sp_greedy)
    llm.generate([p4k], SamplingParams(temperature=0.0, max_tokens=1))
    llm.generate([p8k], SamplingParams(temperature=0.0, max_tokens=1))
    torch.npu.synchronize()

    # --- prefill TTFT: 4K / 8K, warmup 2 + 5 轮 ---
    ttft = {}
    for name, prompt in (("prefill_4k", p4k), ("prefill_8k", p8k)):
        for _ in range(2):
            llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=1))
        samples = []
        for _ in range(5):
            out = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=1))
            m = out[0].metrics
            samples.append((m.first_token_ts - m.scheduled_ts) * 1e3)
        ttft[name] = {"median_ms": statistics.median(samples), "samples_ms": samples}
        LOG_LINES.append(f"[ttft] {name}: {ttft[name]}")
    mem_after_prefill4k = npu_mem_snapshot("after_prefill_4k_bench")
    mem_after_prefill8k = npu_mem_snapshot("after_prefill_8k_bench")

    # --- decode bs=1: 128 tokens greedy ---
    out1 = llm.generate([p4k], sp_greedy)
    m = out1[0].metrics
    ntok1 = len(out1[0].outputs[0].token_ids)
    decode_itl_bs1_ms = (m.last_token_ts - m.first_token_ts) * 1e3 / max(ntok1 - 1, 1)
    corrupted_bs1 = bool(m.is_corrupted)
    sample_bs1 = out1[0].outputs[0].text[:200]
    LOG_LINES.append(f"[decode bs=1] itl={decode_itl_bs1_ms:.3f}ms ntok={ntok1} corrupted={corrupted_bs1}")
    mem_after_decode = npu_mem_snapshot("after_decode_bs1")

    # --- decode bs=N (max_num_seqs): N 并发 × 128 tokens ---
    prompts_batch = [make_prompts(512, 100 + i) for i in range(args.max_num_seqs)]
    t_start = time.time()
    out_batch = llm.generate(prompts_batch, sp_greedy)
    batch_wall = time.time() - t_start
    batch_tokens = sum(len(o.outputs[0].token_ids) for o in out_batch)
    batch_tput = batch_tokens / batch_wall
    batch_itl = statistics.median(
        [
            (o.metrics.last_token_ts - o.metrics.first_token_ts) * 1e3 / max(len(o.outputs[0].token_ids) - 1, 1)
            for o in out_batch
        ]
    )
    corrupted_batch = any(bool(o.metrics.is_corrupted) for o in out_batch)
    LOG_LINES.append(
        f"[decode bs={args.max_num_seqs}] wall={batch_wall:.2f}s tokens={batch_tokens} "
        f"tput={batch_tput:.1f}tok/s median_itl={batch_itl:.3f}ms corrupted={corrupted_batch}"
    )
    sample_batch = out_batch[0].outputs[0].text[:200]
    mem_after_decode_batch = npu_mem_snapshot(f"after_decode_bs{args.max_num_seqs}")

    # NaN/Inf 检查
    nan_hits = [ln for ln in LOG_LINES if ("nan" in ln.lower() and "naming" not in ln.lower()) or "inf=" in ln.lower()]
    nan_hits.append(f"engine_is_corrupted: bs1={corrupted_bs1} bs{args.max_num_seqs}={corrupted_batch}")

    result = {
        "state": args.state,
        "fused": bool(args.fused),
        "tag": args.tag,
        "equal_input": {
            "ignore_eos": True,
            "max_tokens_per_seq": 128,
            "bs1_expected_tokens": 128,
            "bs32_expected_tokens": 32 * 128,
            "note": "4.7 唯一改动 vs 3.2 harness（08bdd841 字节级副本）：sp_greedy 加 ignore_eos=True；"
            "bs32 tokens 两态强制相等（3.2 off=3359 提前 EOS vs on=4096）",
        },
        "worktree_diff_md5": code_md5,
        "quant_env": {
            k: os.environ.get(k)
            for k in ("VLLM_ASCEND_GDN_STATE_QUANT", "VLLM_ASCEND_GDN_STATE_BITS", "VLLM_ASCEND_GDN_FUSED_RECURRENT")
        },
        "model": args.model,
        "tp": 1,
        "max_num_seqs": args.max_num_seqs,
        "num_gpu_blocks_override": args.num_gpu_blocks_override,  # D2
        "expected_decode_tokens": args.max_num_seqs * 128,  # D2: B 段判定基准
        "decode_concurrency": args.max_num_seqs,  # D2: decode 段并发（键名 decode_bs32 沿用历史口径）
        "load_time_s": load_time,
        "kv_cache_config_dump": kvcc_dump,
        "mem_baseline": mem_baseline,
        "mem_after_load": mem_after_load,
        "mem_after_prefill_4k": mem_after_prefill4k,
        "mem_after_prefill_8k": mem_after_prefill8k,
        "mem_after_decode_bs1": mem_after_decode,
        "mem_after_decode_bs32": mem_after_decode_batch,
        "ttft": ttft,
        "prompt_tokens": {"4k": n4k, "8k": n8k},
        "decode_bs1": {
            "median_itl_ms": decode_itl_bs1_ms,
            "n_tokens": ntok1,
            "is_corrupted": corrupted_bs1,
            "sample": sample_bs1,
        },
        "decode_bs32": {
            "wall_s": batch_wall,
            "tokens": batch_tokens,
            "tput_tok_s": batch_tput,
            "median_itl_ms": batch_itl,
            "is_corrupted": corrupted_batch,
            "sample": sample_batch,
        },
        "nan_inf_log_hits": nan_hits,
        "elapsed_s": time.time() - t0,
        "log": LOG_LINES,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[done] state={args.state} fused={args.fused} out={args.out}")
    summary = json.dumps({k: result[k] for k in ("ttft", "decode_bs1", "decode_bs32")}, ensure_ascii=False, indent=1)
    print(summary[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
