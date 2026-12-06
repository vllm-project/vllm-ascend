# Building FlashMLA on Ascend 950

The standard vLLM Ascend build on 950 (A5) fetches a pinned FlashMLA revision and compiles
its sparse-attention operators into `vllm_ascend/_flashmla_C.so`: sparse prefill and decode,
the fused norm + RoPE + attention + RoPE + cast kernel, and the `q_b_proj` / `wv_proj`
weight permutes. The library registers `torch.ops.flash_mla::*` through the stable dispatcher
API, and `vllm_ascend.third_party.flashmla` loads it and re-exports the operators with the
upstream `flash_mla` interface, mirroring how vLLM consumes FlashMLA. Dense attention kernels
are CUDA-only and not built; neither are the upstream `flash_mla` Python package, its tests or
its docs. The pin and the CMake target live in
[`flashmla.cmake`](../../cmake/external_projects/flashmla.cmake).

Use the normal `pip install .` or `pip install -e .` from the repository root in a supported
950 build environment: CANN 9.2.0 or later provides the `bisheng` compiler and the AscendC
headers (`ASCEND_HOME_PATH` must point to the CANN root), and `torch_npu` must be importable
while building. For a local checkout, set `FLASH_MLA_SRC_DIR` to its path; no submodule is
needed because the only one (cutlass) serves the CUDA kernels. `FETCHCONTENT_BASE_DIR`
controls the default download directory and `MAX_JOBS` the number of parallel `bisheng` jobs
(default 8, the kernel instantiations are memory hungry).

Run `python tools/flashmla/verify_install.py` to check that the installed library loads and
registers every operator.
