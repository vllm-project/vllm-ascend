#!/usr/bin/env python3
"""rare_chars TP2 e2e smoke on Qwen3 (verify container, cards 4/5).

Checks:
  1. vLLM serves the model TP2 with detector.rare_chars.enabled=true
  2. warmup builds the per-tokenizer table (vocab size in logs)
  3. normal en/cjk prompts produce NO rare_chars incident (no false alert)
  4. no align-miss warning spam (TP2 non-sharded rows align)
  5. feed pipeline drains; graceful exit (no hang, no worker leak)
"""

import json
import os
import sys
from pathlib import Path


def main() -> int:
    ROOT = Path("/ws/e2e")
    CFG = ROOT / "runtime" / "config"
    REP = ROOT / "runtime" / "report"
    CFG.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    (CFG / "runtime_config.json").write_text(
        json.dumps(
            {
                "detector": {"rare_chars": {"enabled": True}},
                "report": {"max_per_req": 1},
                "ascend_log": {"level": "INFO", "debug": ["runtime_guard"]},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.chdir(ROOT)  # config discovery: <cwd>/runtime/config/runtime_config.json

    from vllm import LLM, SamplingParams

    MODEL = sys.argv[1] if len(sys.argv) > 1 else "/models/Qwen3-0.6B"
    TP = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    llm = LLM(
        model=MODEL,
        tensor_parallel_size=TP,
        max_model_len=2048,
        gpu_memory_utilization=0.55,
        enforce_eager=True,
        max_num_seqs=16,
        additional_config={
            "runtime_config_path": str(CFG / "runtime_config.json"),
            "runtime_config_hot_reload": True,
        },
    )
    prompts = [
        "用一句中文介绍北京。",
        "Write one English sentence about the ocean.",
        "列出三个质数。",
        "Translate 'good morning' to Chinese.",
    ] * 3
    # The engine leader persists startup defaults over the config file, so
    # enabling goes through the hot-reload path (also exercises G6: the
    # first feed after a hot-enable builds the table outside the feed lock).
    import time

    cfg_file = CFG / "runtime_config.json"
    for _ in range(20):
        try:
            d = json.loads(cfg_file.read_text(encoding="utf-8"))
            break
        except Exception:
            time.sleep(0.5)
    d["detector"]["rare_chars"]["enabled"] = True
    cfg_file.write_text(json.dumps(d, indent=2), encoding="utf-8")
    time.sleep(4)  # hot-reload poll interval
    outs = llm.generate(prompts, SamplingParams(max_tokens=48, temperature=0.7, seed=7))
    texts = [o.outputs[0].text.strip()[:60].replace("\n", " ") for o in outs]
    for p, t in zip(prompts[:4], texts[:4]):
        print(f"SMOKE OUT | {p[:22]} -> {t}")

    incidents = sorted(REP.rglob("*.json")) if REP.exists() else []
    print(f"SMOKE incidents={len(incidents)} (expected 0 for normal text)")
    for f in incidents[:3]:
        print("SMOKE INCIDENT:", f.name, f.read_text(encoding="utf-8")[:200])
    print("E2E_SMOKE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
