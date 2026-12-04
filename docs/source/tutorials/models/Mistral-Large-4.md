# Mistral Large 4

This guide describes model-specific configuration for Mistral Large 4 on Ascend.

## Multi-node prefill/decode disaggregation

Follow the [Mooncake multi-node guide](../features/pd_disaggregation_mooncake_multi_node.md)
to configure communication and set up the proxy.

### ModelSlim W4A4C8 on Ascend 950DT

For a ModelSlim AscendV1 W4A4C8 checkpoint, use one eight-device Ascend 950DT node per engine.
Run the same vLLM and vLLM Ascend revisions and the same checkpoint on both engines.
The vLLM revision must include [Mistral Large 4 support](https://github.com/vllm-project/vllm/pull/64534).

Use the following model arguments on both nodes. Set `kv_connector` to
`MooncakeConnectorV2`, with `kv_role` set to `kv_producer` on prefill and
`kv_consumer` on decode. Set `dp_size: 1` and `tp_size: 8` for both roles in
`kv_connector_extra_config` and enable `use_ascend_direct`.

```bash
--config-format mistral --tokenizer-mode mistral \
--load-format safetensors --quantization ascend \
--hf-overrides '{"quantization_config": null, "text_config": {"quantization_config": null}}' \
--tensor-parallel-size 8 --enable-expert-parallel --language-model-only \
--kv-cache-dtype fp8_ds_mla --no-enable-prefix-caching --enforce-eager
```

Use Model Runner V2 on both engines. Keep prefill and decode context parallelism and
KV parallelism at size 1 for initial validation. The Mistral config format retains
the layer layout from `params.json`. The override clears the original checkpoint's
FP8 metadata so `--quantization ascend` uses the per-layer ModelSlim description.
The `safetensors` load format selects the ModelSlim weight shards.

## Sequence parallelism

Set `additional_config.enable_flashcomm1` to `true` to enable FlashComm1.
See the [sequence parallelism guide](../../user_guide/feature_guide/sequence_parallelism.md)
for general requirements.

For Mistral Large 4, FlashComm1 keeps residual, RMSNorm, router and MoE
activations sharded across TP ranks between attention calls. Attention gathers
the normalized input and reduce-scatters the output projection. Dense layers,
model outputs and DSpARK hidden-state taps retain full token layouts. The
independent `enable_shared_expert_dp` option selects replicated shared-expert
weights; with it disabled, shared experts retain TP weights and use input
all-gather plus output reduce-scatter.

For Mistral Large 4 diagnosis, set `enable_mistral_moe_sp` to `false` in
`additional_config` to run MoE on full token rows while retaining the
FlashComm1 attention and normalization layout. It defaults to `true` and has
no effect when FlashComm1 is off. This allows isolating MoE SP from the other
FlashComm1 changes before comparing accuracy and performance.

## Triton query and key preparation

On Ascend 950 with Triton available, compatible BF16 Mistral decode batches
automatically use fused MLA query preparation. Key RoPE uses fusion only in
FULL decode graphs; eager and PIECEWISE execution retain native key RoPE.
The legacy `VLLM_ASCEND_MISTRAL_MLA_Q_FUSION` and
`VLLM_ASCEND_MISTRAL_MLA_K_ROPE_FUSION` environment variables are no longer
required. Other hardware keeps native MLA query and key preparation.

FP8 Indexer query preparation is selected automatically when SSMax, local
head layout and PCP/DCP compatibility checks pass. It can also apply to
prefill with PCP=1; the MLA query/key fusions require pure decode batches.
These choices follow the hardware profile and introduce no new configuration.

The FlashMLA draft metadata path uses its existing Torch implementation.

The [Triton operator inventory](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/README.md)
links the MLA query, key RoPE and Indexer query operator documents, including
their shapes, references, side effects and test commands.
