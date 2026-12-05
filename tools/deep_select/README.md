# Bundled DeepSelect

`vllm-ascend` builds DeepSelect (`deepseek-ai/DeepSelect`, pinned to v1.1.0) as a
vendored Ascend extension on Ascend 950. The package is staged under
`vllm_ascend/third_party/deep_select` and imported only through that absolute
path; the loader refuses a top-level `deep_select` package so two independently
built extensions cannot be mixed in one process.

The runtime entry points are `vllm_ascend.ops.deep_select.is_supported()`,
`topk()` and `get_stride_requirement()`. `topk()` mirrors the supported subset
of the upstream DeepSelect API: fp32/bf16 input, dtype-aware `indices_type`,
`sorted`/`sorted_index`, `end`, output buffers and the OOB fill values. No
model or serving path selects DeepSelect automatically; callers opt in
explicitly.

## API notes

- fp32 input supports `indices_type` int32/int64 and `sorted=True`; bf16 input
  supports only `indices_type=torch.int32`, and `sorted=True` is not supported.
- `sorted=True` requires `return_value=True` and cannot be combined with
  `sorted_index=True`.
- `topk` must be in `[1, min(4096, vocab_size)]`.
- `abort_when_nan_found=False` fills a NaN row with `0x3F3F3F3F` sentinel
  indices; the default `True` aborts the kernel. Ties are not guaranteed to
  match `torch.topk` ordering.
- `return_value=False` returns `(None, indices)`.

## Example

```python
from vllm_ascend.ops.deep_select import topk

# `logits` and `bf16_logits` are 2-D NPU tensors.
values, indices = topk(logits, 64, sorted=True)  # fp32: indices int64
values, indices = topk(bf16_logits, 64)          # bf16: indices int32
```

## Build

The normal editable build fetches and builds DeepSelect automatically:

```bash
COMPILE_CUSTOM_KERNELS=1 SOC_VERSION=ascend950 \
  pip install -e . --no-build-isolation
```

- `DEEP_SELECT_SRC_DIR` (CMake variable or environment variable) builds from a
  local checkout instead of `FetchContent`.
- `tools/deep_select/build.py` copies the source into the CMake build directory
  and applies `0001-portability.patch` there, so the checkout stays clean. The
  patch makes the CANN paths follow `platform.machine()` (x86_64 and aarch64)
  and replaces `std::format` with `<sstream>` for toolchains whose libstdc++
  predates C++20 `<format>` support.
- `ASCEND_NPU_ARCH` defaults to `dav-3510` (Ascend 950) and can be overridden.
- Build with `--no-build-isolation`: DeepSelect's `setup.py` imports `torch`,
  `torch_npu` and `tests.kernelkit` (triton) at build time. Use versions
  matching the runtime environment; there is no separate
  `requirements-build.txt`.

## Verify

```bash
python tools/deep_select/verify_install.py
python tools/deep_select/check_kernel.py --dtype fp32 --dtype bf16
```

`verify_install.py` loads the package through
`vllm_ascend.ops.deep_select.load_deep_select()`, checks the package path, the
compiled extension and the public callables, and exercises
`get_stride_requirement()`. `check_kernel.py` calls the public `topk()` wrapper
and compares the Ascend kernels with `torch.topk` on synthetic data; it reports
the latency ratio and must run on an Ascend 950 device.
