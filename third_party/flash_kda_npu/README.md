# FlashKDA for Ling A3 Prefill

This optional provider uses the Ascend NPU implementation from [MoonshotAI FlashKDA PR 37](https://github.com/MoonshotAI/FlashKDA/pull/37) at commit `28c753641f7be7262cd9f23e7a39e0837d7f9778`, under the [MIT License](LICENSE).

The Ling integration uses a 64-token chunk, the causal A3 Gram kernel, and preprocessed FP32 beta. The persistent K2 launch obtains the current stream handle after the Cube stream wait has been queued. This preserves the wait when `torch_npu` task queues and direct ACL kernel launches are used together.

## Install with vLLM Ascend

Use an A3 Linux environment with the CANN toolkit sourced, a C++17 compiler, PyTorch, and `torch_npu` installed. The Ling benchmark used CANN 9.2.1, PyTorch 2.10.0+cpu, and `torch_npu` 2.10.0.post7.

Building vLLM Ascend from the repository root automatically includes the provider for A3 when `COMPILE_CUSTOM_KERNELS=1` and the CANN RTC header and library are present. Both regular and editable installs build the Python extension. CANN RTC compiles the device kernels the first time FlashKDA runs in a device context.

```bash
python -m pip install --no-build-isolation .
```

Ling automatically uses FlashKDA for supported A3 Prefill inputs when a compatible provider is installed. Bounded-gate A3 Prefill uses Triton when the inputs or the installation lack FlashKDA support.

The provider can also be built independently with `python -m pip install --no-build-isolation --no-deps ./third_party/flash_kda_npu`. Ling prefers the bundled provider when present.
