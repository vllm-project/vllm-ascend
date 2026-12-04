# DeepSeek V4.1 output projections on Ascend 950

## WoA/WoB and BF16 LMHead

Build or install vLLM Ascend with the DeepGEMM-Ascend delivery in
[#24151](https://github.com/vllm-project/vllm-ascend/pull/24151). Its A5 native build
pins DeepGEMM-Ascend v0.1.6 and ships the extension and its device JIT headers in
the vLLM Ascend wheel. The A5 image includes these files. To build from source in
the supported A5 Torch, torch-npu and CANN environment:

```bash
python -m pip install '.[deepgemm]'
python tools/deepgemm/verify_install.py
```

Use the same extra for an editable build. For `--no-build-isolation`, install the
dependencies from `tools/deepgemm/requirements-build.txt` first. The DeepGEMM
wheel build needs a C++20 compiler with `<format>` support and elfutils headers.
Use `vllm_ascend.third_party.deep_gemm` from the vLLM Ascend wheel in each worker.
Allow the worker to write to its configured DeepGEMM JIT cache so Wo kernels can
precompile during weight preparation.

Verify the projection APIs in the installed worker environment:

```bash
python - <<'PY'
from vllm_ascend.third_party.deepgemm import load_deepgemm

dg = load_deepgemm()
assert callable(dg.bf16_gemm_nt)
assert callable(dg.experimental.v41f_wv_o_proj)
assert callable(dg._C.get_dry_run) and callable(dg._C.set_dry_run)
PY
```

Select the upstream vLLM linear backend with
`--linear-backend deep_gemm` to use both projections on
an Ascend 950 worker with exactly 32 Cube cores and the bundled runtime.
`VLLM_USE_DEEP_GEMM=0` disables both paths. WoA/WoB requires eligible unsharded
weights and admits 1–256 rows, with 72 MiB of prepared weights per eligible
layer. BF16 LMHead requires a replicated TP1 head and 192 or 256 rows. Other
inputs retain the existing projection. Neither path requires DeepSelect.

## Native FlashMLA FP8 handoff

Select `--attention-backend FLASHMLA_MEGA_ATTN_DSV41` together with
`--linear-backend deep_gemm` to use the packed FP8 handoff. The A5 build in
[#24599](https://github.com/vllm-project/vllm-ascend/pull/24599) packages
`vllm_ascend/_flashmla_C.so` and the pinned DeepInfer TileLang KV sources
in the same vLLM Ascend wheel. The TileLang kernels compile at runtime.
Use the same backend and package versions on prefill and decode workers
when transferring KV.

A source build needs CANN with `bisheng`, AscendC headers, and an importable
`torch_npu`. Run `python tools/flashmla/verify_install.py` in the built
environment to verify the packaged FlashMLA components.
