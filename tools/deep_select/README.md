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
- `end`, `output_idx` and `output_idx_offset` must be on the same NPU device
  as the input. A supplied `output_idx` must also have a contiguous last
  dimension and a row stride aligned to the output requirement returned by
  `get_stride_requirement()`.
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
COMPILE_CUSTOM_KERNELS=1 SOC_VERSION=ascend950dt_9582 \
  pip install -e . --no-build-isolation
```

- `SOC_VERSION` must be a concrete CANN SoC (for example the value reported by
  `npu-smi info -t board`). CANN's `host_config.cmake` rejects the `ascend950`
  family alias; use the actual `ascend950dt_*`/`ascend950pr_*` target.
- `DEEP_SELECT_SRC_DIR` (CMake variable or environment variable) builds from a
  local checkout instead of `FetchContent`.
- `tools/deep_select/build.py` builds DeepSelect without the upstream
  `setup.py`: it compiles `csrc/api.cpp` with a host `g++-13+`, compiles the two
  `.asc` kernels with `bisheng` (including `-U__cpp_concepts`), links the
  extension, and stages the `deep_select` package under the CMake build
  directory.
- The host compiler needs GCC 13+ for C++20 `std::format`. The A5 Dockerfiles
  and CI run `tools/deep_select/install_build_deps.sh` (g++-13 on Ubuntu,
  gcc-toolset-14 on openEuler); a custom toolchain can be selected by putting it
  first on `PATH`.
- `ASCEND_NPU_ARCH` defaults to `dav-3510` (Ascend 950) and can be overridden.
- Build with `--no-build-isolation`: the builder imports `torch` and `torch_npu`
  to locate headers and libraries. Use versions matching the runtime
  environment; there is no separate `requirements-build.txt`.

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
