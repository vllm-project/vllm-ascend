---
name: vllm-ascend-additional-config
description: "Configure Ascend-specific vLLM behavior with --additional-config / LLM(additional_config=...). Add typed keys in ascend_config.py, document them, and avoid new VLLM_ASCEND_* environment variables unless bootstrap truly requires them."
---

# vLLM Ascend additional configuration

## Overview

vLLM Ascend exposes Ascend-only knobs through vLLM's additional-config channel — not ad-hoc environment variables. Use this skill when enabling or adding Ascend runtime options.

Docs:

- Additional configuration: <https://docs.vllm.ai/projects/ascend/en/latest/user_guide/configuration/additional_config.html>
- Env vars (legacy / exceptional): <https://docs.vllm.ai/projects/ascend/en/latest/user_guide/configuration/env_vars.html>
- Implementation: `vllm_ascend/ascend_config.py`, `vllm_ascend/envs.py`

## Hard constraints

- **Prefer `--additional-config`.** Env vars are deprecated for new work and will be removed; migrate callers when you touch them.
- New keys must be typed and validated in `vllm_ascend/ascend_config.py` (follow sub-config patterns such as `EplbConfig`, `RlConfig`), not raw dict lookups scattered through the code.
- Document every new key in `docs/source/user_guide/configuration/additional_config.md` (type, default, behavior). Name keys so they generalize beyond one model.
- Do not invent undocumented keys or invent new `VLLM_ASCEND_*` names in call sites. If an env var is unavoidable (needed before vLLM config exists), define it only in `vllm_ascend/envs.py` with docs, default, and sensitivity notes, then reference `from vllm_ascend import envs`.
- Some options are analysis-only or accuracy-affecting (for example `enable_force_eplb`, lossy expert-pool routing). Call those out and never enable them as silent defaults for production.

## How users set config

Online:

```bash
vllm serve Qwen/Qwen3-8B --additional-config='{"enable_flashcomm1":true}'
```

Offline:

```python
from vllm import LLM

llm = LLM(
    model="Qwen/Qwen3-8B",
    additional_config={"enable_flashcomm1": True},
)
```

Nested sub-configs are JSON objects, for example:

```bash
vllm serve <model> --additional-config='{"eplb_config":{"...": "..."}}'
```

```bash
vllm serve <model> --additional-config='{"expert_offload_config":{"enabled":true,"num_device_experts":84}}'
```

## Common keys (see docs for the full table)

| Key | Notes |
| --- | --- |
| `enable_flashcomm1` | Sequence-parallel MoE path; MoE models only |
| `eplb_config` | Ascend EPLB extensions |
| `enable_force_eplb` | Profiling ceiling only — invalidates accuracy |
| `weight_nz_mode` | `0` off, `1` NZ for quantized, `2` also BF16/FP16 when supported |
| `fp8_mode` | `"mxfp8"` (default) vs `"native"` for block-wise FP8 checkpoints |
| `enable_fused_mc2` | `0`/`1`/`2` fused MC2 / MegaMoe selection |
| `ascend_compilation_config` / `xlite_graph_config` | Graph / compilation |
| `ascend_warmup_config` | Startup warmup overlapping weight load |
| `scheduler_config` | Ascend scheduler extensions |
| `rl_config` | One-click RL mode |
| `expert_offload_config` | Single-device MoE expert offload (950; ModelRunner V2) |
| `runtime_config` / `runtime_config_path` | Runtime Guard |
| `refresh` | Refresh global Ascend config (RLHF / tests) |

Always re-read the live table in `additional_config.md` before recommending defaults — values drift by release.

## Adding a new key (contributor path)

1. Confirm no existing key covers the need.
2. Add typed parsing/validation in `vllm_ascend/ascend_config.py`.
3. Wire consumers to the typed config object.
4. Document the key in `additional_config.md`.
5. Add/adjust unit coverage under `tests/ut/` (for example patterns in `tests/ut/test_ascend_config.py`).
6. If user-visible, add a release-note fragment when opening the PR.
7. PR must justify why additional-config (not env) and why the name is general.

## Troubleshooting

- Option ignored: check spelling, JSON quoting in the shell, and whether the feature applies to this model/hardware (many MoE-only or 950-only flags).
- Legacy env still set: prefer migrating to additional-config; dual support is transitional.
- Need bootstrap-time value before config exists: only then consider `vllm_ascend/envs.py`, with a strong written reason.

## Related skills

- First-time run: `vllm-ascend-install-serve`
- Model work: `vllm-ascend-model-adapter`
- PR/lint/tests: `vllm-ascend-contribute`
