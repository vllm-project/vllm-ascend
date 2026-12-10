# Synchronous GDN RecoverSSM execution

Enable recovery with the existing `--use-replayssm` option and speculative
decoding. On Ascend A5, `Qwen4` models (`Qwen3.8-Flash-Next` and
`Qwen4-35B-A3B` / `Qwen4MoeForConditionalGeneration`) opt in exclusively
through `vllm_ascend/models/qwen4_exp/` (`recoverssm_config.py` for
configuration-time admission and `AscendQwen4ExpModel` /
`AscendQwen4ExpModelState` for explicit runtime binding), where
`HardwareCapability.TILELANG_GDN_RECOVERSSM` and tensor geometry select the
native TileLang backend (`vllm_ascend/ops/tilelang/gdn_recoverssm/`).
Non-A5 hardware and non-`Qwen4` models (such as `Qwen3.5` / `Qwen3.6`) do not
instantiate `AscendQwen4ExpModelState` and stay physically isolated on their
existing Triton RecoverSSM path unchanged.

## Operator and model boundaries

The tensor-only operator package uses upstream TileLang's Ascend 950 dialect
(`tilelang.ascend.language`, target `ascend`) with no embedded AscendC source.
Aligned 4-token BF16 verification uses fused Cube+SIMT with caller-supplied
physical AIC/AIV core limits (resolved once on initialized NPU workers so
persistent grids match the active chip without tail-wave stalls); FP32 state,
longer windows, and other valid layouts use TileLang SIMT.

`AscendQwen4ExpModel.process_weights_after_loading()` and
`AscendQwen4ExpModelState.__init__()` explicitly initialize each group's GDN
layers once before KV allocation, while `AscendGDNRecoverSSMMetadataBuilder`
and `gdn_recoverssm_execution.py` remain model-agnostic and read the bound
descriptors without mutating `nn.Module` state. `Qwen4` keeps its three Slab
views, PLE/MTP cache isolation, zero-copy strided QKV / in-place `out` decode
path, and CPU-length capability checks. Mooncake V2 transfers only persistent
convolution and checkpoint views; replay records remain decoder-local.

## Startup capture and memory reservation

On A5 for `Qwen4Exp`, commit graphs follow the target graph policy (speculative
decoding enabled, graph capture enabled, `PP=PCP=DCP=1`). Draft configs, eager
mode, and `cudagraph_mode=NONE` use ordinary synchronous recovery.

Before KV allocation, an isolated one-page profiling pass builds temporary
commit contexts per target GDN group (including full `align` block-table widths
and `warmup_align_metadata`) without initializing KV pools or mutating global
ACLGraph registries, then deducts the measured footprint plus a 150 MiB margin
from the KV budget and releases all temporary state even on failure.
After target/draft warmup, startup captures bounded batch buckets via
`AscendModelState` lifecycle hooks using NULL pages and zero lengths on a
non-default stream ordered with the caller stream. Runtime signature misses fall
back to eager recovery on the same TileLang provider and caller stream without
online capture. Recovery completes in stream order before align-mode boundary
bookkeeping; rebinding or shutdown releases captured graphs.
