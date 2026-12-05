# Building DeepGEMM on Ascend 950

The standard vLLM Ascend build fetches a pinned DeepGEMM-Ascend revision and
builds it with the dependency's native Torch extension. The resulting wheel
contains `vllm_ascend.third_party.deep_gemm`, including the extension and the
headers needed by the device JIT. The same package is staged in editable builds.
The pin and CMake target live in
[`deepgemm.cmake`](../../cmake/external_projects/deepgemm.cmake).

Install with `pip install '.[flashmla]'` or `pip install -e '.[flashmla]'` from the repository root
in a supported 950 Torch/CANN build environment. For a local checkout, set
`DEEPGEMM_SRC_DIR` to its path and initialize its `third-party/deep-jit` and
`third-party/magic_enum` submodules. `FETCHCONTENT_BASE_DIR` controls the default
download directory.

The A5 Dockerfiles install GCC with C++20 `<format>` support and elfutils headers.
An explicit `CXX` overrides automatic compiler selection for DeepGEMM. The
native setup generates Python stubs using the two parser packages in
`tools/deepgemm/requirements-build.txt`. Isolated A5 native builds request these
automatically. With `--no-build-isolation`, install them first using
`pip install -r tools/deepgemm/requirements-build.txt`.

The v0.1.6 source calls the eight-argument SYRK workspace query. Some CANN
versions expose a ninth `cubeMathType` argument. The native build force-includes
a compatibility header for this dependency to keep both SDK signatures
supported.

The A5 CI csrc cache contains the installed `vllm_ascend/third_party/deep_gemm`
directory. It is built from the pinned sources and keyed to the architecture,
base image and tracked native build inputs. Run
`python tools/deepgemm/verify_install.py` to check the extension and JIT headers
in a built or restored package.

FlashMLA projection kernels are built and verified on the release builder.
See the [FlashMLA build guide](../flashmla/README.md#precompiling-projection-kernels-for-releases).
The loader checks the packaged cache after any existing DeepGEMM cache paths.
The default writable path is `$VLLM_CACHE_ROOT/deep_gemm/ascend`.
