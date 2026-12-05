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
with that pin. Select the backend with `--attention-backend FLASHMLA_MEGA_ATTN_DSV41`.
Use that setting on both prefill and decode when transferring KV between instances.

## Precompiling projection kernels for releases

On an Ascend 950 builder with the same CANN compiler and device configuration as
the serving pods, source CANN and install the DeepGEMM build prerequisites with
`bash tools/deepgemm/install_build_deps.sh` and
`python -m pip install -r tools/deepgemm/requirements-build.txt`. Install the
`flashmla` extra dependencies and run:

```bash
python setup.py build_ext --precompile-flashmla-projections bdist_wheel
python tools/flashmla/verify_install.py --wheel dist/<wheel>.whl --require-projection-cache
```

The build compiles C2 BF16 score/KV for token rows 1–8192 and the FP8 Q-A/SWA KV
GEMM for the padded Decode rows 32–1024 in steps of 32. It verifies the cache in a
fresh process before packaging. A wheel built without an attached NPU can be
installed into the intended release image and populated on the deployment-class
builder by running `tools/deepgemm/precompile_flashmla.py /path/to/vllm_ascend`.
The same build precompiles the 16 single-tile fused WoA/WoB kernels for 1–256
rows on a 32-Cube Ascend 950. Prefill and decode use these binaries with one
weight layout. Longer inputs are split into chunks of at most 256 rows, with
no runtime Wo compilation. A matching Wo cache is required when selecting
this backend. TileLang and Triton kernels retain their own compilation paths.

At startup the FlashMLA backend checks the cache with compilation disabled.
The input projections fall back to the standard path if their caches are
incomplete or their runtime compiler/device configuration differs. A missing
Wo cache stops model startup. Decode uses the fused
Q-A/SWA KV projection, while C2 uses the fused score/KV projection in both
Prefill and Decode. Inputs beyond the corresponding ranges use the standard
projection.

Run `python tools/flashmla/verify_install.py --wheel path/to/a5.whl` to check a
wheel's files or `python tools/flashmla/verify_install.py` to check the installed
files and registered operators.
