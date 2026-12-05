# Building FlashMLA on Ascend 950

The normal Ascend 950 build fetches the pinned FlashMLA and DeepInfer sources
listed in [flashmla.cmake](../../cmake/external_projects/flashmla.cmake). It uses the
CANN `bisheng` compiler for the AscendC kernels and the CMake C++ compiler for
the host dispatchers. They are linked into `vllm_ascend/_flashmla_C.so`, which
registers `torch.ops.flash_mla.*`.
CMake installs the pinned DeepInfer TileLang KV reader/writer and fused transform sources under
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

The build compiles C2 BF16 score/KV for token rows 1–8192, the FP8 Q-A/SWA KV
GEMM for padded Decode rows 32–1024 in steps of 32, and fused Decode WoA/WoB
for tile sizes 16–256 in steps of 16. It verifies the cache in a
fresh process before packaging. A wheel built without an attached NPU can be
installed into the intended release image and populated on the deployment-class
builder by running `tools/deepgemm/precompile_flashmla.py /path/to/vllm_ascend`.
Precompilation covers the DeepGEMM projections. TileLang and Triton kernels
retain their own compilation paths.

At startup the FlashMLA backend checks input projection caches with
compilation disabled. Decode checks the combined Q-A/SWA KV projection through 1024 rows.
Prefill checks it independently through 16384 rows and uses the same packed
weights with its existing activation quantizer. C2 checks its combined score/KV
projection through 16384 rows for both phases. These projections use the
standard path if their cache is incomplete, the configuration differs, or the
input exceeds the verified range.

Fused WoA/WoB is required only on a PD-disaggregated D worker using
`FLASHMLA_MEGA_ATTN_DSV41` with `scheduler_config.recompute_scheduler_enable`
enabled. On a 32-Cube Ascend 950, startup warmup resolves the 16 Wo tile
sizes and compiles only cache misses before dummy runs and graph capture.
Cache misses require a matching CANN compiler and a writable DeepGEMM cache.
A wheel with a matching precompiled cache can skip this compilation. The
worker keeps one Wo weight layout and slices Decode inputs larger than 256
rows into fused calls that only read the cache. Prefill and other workers
use the standard two-stage WoA/WoB projection.

The native Prefill path gathers page ranges into a batch-wide buffer and calls
FlashMLA once per layer. Within a forward, shared KV consumers can reuse the
gathered long KV for matching cache pages and request geometry. The Decode
path reads packed pages directly and supports the noncausal DSpark SWA window.

Run `python tools/flashmla/verify_install.py --wheel path/to/a5.whl` to check a
wheel's files or `python tools/flashmla/verify_install.py` to check the installed
files and registered operators.
