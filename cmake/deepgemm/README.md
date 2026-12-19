# W8A8 MegaMoE on Ascend 950

The A5 build fetches DeepGEMM-Ascend at the revision in `build.cmake` and
applies `w8a8.patch` to a temporary copy. The patch adds routed FP8 weights
and CANN-compatible router weighting after the second expert GEMM.
The private binding registers only the MegaMoE API with a module-local
symmetric buffer. W4A8, FlashMLA and MegaMHC keep using the external wheel.

## Build and verify

For an A5 source build, use the regular vLLM Ascend build prerequisites,
Git, a C++20 compiler with `std::format` (GCC 13+ or the AArch64 CANN HCC
toolchain), and elfutils headers (`libdw-dev` or `elfutils-devel`).
For an offline CMake build set `FETCHCONTENT_SOURCE_DIR_DEEPGEMM` to a
clean checkout of the pinned revision including the `third-party/deep-jit`
and `third-party/magic_enum` submodules.

The normal A5 build stages the operator in
`vllm_ascend/third_party/deep_gemm`. Check the result from the repository
root with the Python interpreter used for the build.

```bash
# Editable install
python3 -I -S cmake/deepgemm/verify_install.py

# Wheel
python3 -I -S cmake/deepgemm/verify_install.py --wheel dist/*.whl
```

A Python-only checkout needs the matching native artifacts. Building the
host extension is separate from device kernel compilation. First use of
a new shape requires the CANN compiler and a writable JIT cache. The
bundled module has its own version in `__init__.py`. Bump that version
when changing the kernel ABI or JIT inputs.

## Run

On 32-Cube Ascend 950 devices, select
`--kernel-config '{"moe_backend":"deep_gemm_mega_moe"}'` for supported
GLM MXFP8 prefill or standalone workers with BF16, TP1 and expert
parallelism. Keep decode consumers on their existing backend.
The default `auto` path does not import the bundled module.

To compare the adapter with CANN on an idle eight-device host, run

```bash
python3 -m torch.distributed.run --standalone --nproc-per-node=8 --module \
  tests.e2e.nightly.single_node.ops.test_deepinfer_megamoe \
  --real-shape --tokens 16 --shared
```

Repeat with `--empty-rank 0` to check collective participation with no
local tokens on rank zero.
