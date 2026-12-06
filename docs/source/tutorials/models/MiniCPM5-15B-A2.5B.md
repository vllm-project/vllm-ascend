# MiniCPM5-15B-A2.5B (WIP / Draft)

> **Status: work in progress — not yet runnable on Ascend.**
>
> This page and the matching E2E config are a **draft plan**, tracked in
> [#24787](https://github.com/vllm-project/vllm-ascend/issues/24787). Do not add
> this model to `accuracy.txt` or the nightly groups until the implementation
> and accuracy baseline are validated.

## 1 Introduction

MiniCPM5-15B-A2.5B is the MoE model in OpenBMB's MiniCPM5 series: 15B total
parameters with ~2.5B active per token. Upstream vLLM added support in
[#69127](https://github.com/vllm-project/vllm/pull/69127) (merge commit
`77b42a2`), but the implementation currently lives **only under
`vllm/models/minicpm5_moe/nvidia/`**. vLLM Ascend has no implementation yet.

### Key architecture (`model_type=minicpm5_moe`)

| Item | Value |
| --- | --- |
| architecture | `MiniCPM5MoEForCausalLM` |
| hidden / layers | 2048 / 28 |
| attention | 32 heads, **2 KV heads**, head_dim 128, gated attention |
| RoPE | `rope_theta=5000000`, max positions 524288 (512K) |
| FFN | first layer dense (`first_k_dense_replace=1`), rest MoE |
| MoE | 160 routed experts, top-16, 1 shared expert, `moe_intermediate_size=512`, `routed_scaling_factor=3.66`, `norm_topk_prob=true` |
| dtype | BF16 (~30 GiB weights) |

## 2 Blocking dependency

- The Ascend implementation **requires the vllm-ascend pinned vLLM to include
  upstream #69127** (`MiniCPM5MoEConfig` + `"MiniCPM5MoEForCausalLM"` registry
  entry). The current pin predates the merge.
- Until `.github/vllm-main-verified.commit` moves past `77b42a2`, this model
  cannot be imported or tested in CI.

## 3 Implementation plan (Ascend)

1. **Model layer:** add `vllm_ascend/models/minicpm5_moe/`, ported from the
   upstream `nvidia` implementation but reusing vLLM Ascend's fused MoE,
   attention backend, and RoPE. Reuse generic `QKVParallelLinear`,
   `RowParallelLinear`, `RMSNorm`, `DeepseekV2MLP/DeepseekV2MoE` plumbing where
   possible; only replace the compute kernels.
2. **Registration:** override the upstream mapping in
   `vllm_ascend/models/__init__.py`:
   `ModelRegistry.register_model("MiniCPM5MoEForCausalLM", "vllm_ascend.models.minicpm5_moe:AscendMiniCPM5MoEForCausalLM")`.
3. **E2E / docs:** `tests/e2e/models/configs/MiniCPM5-15B-A2.5B.yaml`, accuracy
   baseline, support-matrix row, mkdocs nav, nightly config, and an
   `SKILL.md` record.

## 4 Deployment constraints (expected)

- **TP=1.** Only 2 KV heads; TP>2 would replicate KV heads. Prefer **DP + EP**
  instead of TP.
- **Expert parallel:** `--enable-expert-parallel` needs
  `HCCL_BUFFSIZE=1024` (default 200 MB is too small).
- **EPLB not supported.**
- 64 GB single card can hold BF16 weights (~30 GiB); 32 GB requires quantization
  or multi-card EP.
- Quantization must use an Ascend-compatible path; CUDA GPTQ checkpoints cannot
  be loaded directly.

## 5 Status checklist

- [ ] vllm-ascend pin ≥ upstream `77b42a2`
- [ ] `vllm_ascend/models/minicpm5_moe/` implementation
- [ ] registry override
- [ ] GSM8K / accuracy baseline
- [ ] E2E config validated, added to `accuracy.txt` + nightly
- [ ] support matrix row, tutorial finalized
- [ ] performance profiling (EP communication, MoE kernels)

For the generic deployment flow, see the
[MiniCPM5 dense tutorial](./MiniCPM5.md) and the
[Supported Models](../../user_guide/support_matrix/supported_models.md) page.
