# DeepSeek-V4.1 Specialized Decode Backend (Ascend 950DT TP8)

Opt-in BS=1 low-latency decode backend for DeepSeek-V4.1-Flash + DSpark on 8x Ascend 950DT.

## Activation

Install a compatible ABI 1.0 `ascend-dsv41-kernels` package providing `verify_runtime_contract`, `dsv41_kernels.resident`, and the AscendC AOT library.

```bash
vllm serve <model> \
  --max-num-seqs 1 --max-model-len 131072 --tensor-parallel-size 8 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
  --additional-config '{"decode_backend":"latency_specialized"}'
```

## Execution Contract

Resident Verify requires a 40-layer target with no hash layers, one request and at most 131072 tokens. Use `auto` for other layouts.

- **Quantization**: defaults to `W4A8_MXFP` (matching native FP8-activation / FP4-expert checkpoints); pass `--hf-overrides '{"quantization_config":{"model_quant_type":"W4A4_MXFP4"}}'` to select `W4A4_MXFP4`.
- **Speculative depth**: supports 5 (`M=6`) or 7 (`M=8`) fixed DSpark proposals with FULL ACLGraph decode and pure TP8.
- **Safety**: defaults `weight_nz_mode=2`; unsupported configurations (EP, EPLB, CP, LoRA, RL reload, fine-grained LM-head TP) fail fast at startup before weight packing. Leave `decode_backend` at `auto` for standard execution.
