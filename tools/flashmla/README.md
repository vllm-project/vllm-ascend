# Building FlashMLA on Ascend 950

The normal Ascend 950 build fetches the pinned FlashMLA and DeepInfer sources
listed in [flashmla.cmake](../../cmake/external_projects/flashmla.cmake). It uses the
CANN `bisheng` compiler for the AscendC kernels and the CMake C++ compiler for
the host dispatchers. They are linked into `vllm_ascend/_flashmla_C.so`, which
registers `torch.ops.flash_mla.*`.
CMake installs five pinned DeepInfer TileLang KV reader/writer sources under
`vllm_ascend/include/flashmla_kv`. TileLang JIT-compiles those kernels as their
cache layouts are first used. The wheel contains both components and their licenses.

Build with the normal `pip install .` or `pip install -e .` in an Ascend 950
build environment with the CANN toolkit sourced and `torch_npu` available.
Use the existing `MAX_JOBS` setting to limit parallel `bisheng` jobs.
For offline CMake builds, set the standard FetchContent cache variables
`FETCHCONTENT_SOURCE_DIR_FLASHMLA` and `FETCHCONTENT_SOURCE_DIR_DEEPINFER`
to checkouts at the pinned revisions.

Ascend 950 images install TileLang and TileKernels. For a standalone wheel, install
`vllm-ascend[flashmla]` for TileLang, then
`pip install --no-deps tile-kernels==2.1.0` for the KV reader and writer helpers.
The A5 environment pins PyTorch and uses the TileKernels wheel's Python helpers
with that pin. Enable the backend with `--additional-config '{"enable_flashmla_native": true}'`. Use the same attention
backend for prefill and decode when transferring KV between instances.
The optional `flashmla_native_kernel_path` points to a local copy of the pinned
TileLang source directory for development.

Run `python tools/flashmla/verify_install.py --wheel path/to/a5.whl` to check a
wheel's files or `python tools/flashmla/verify_install.py` to check the installed
files and registered operators.
