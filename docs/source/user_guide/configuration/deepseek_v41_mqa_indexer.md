# DeepSeek V4.1 MQA indexer on Ascend 950

Select `--sparse-indexer-topk-backend deep_select` on an
Ascend 950 worker with exactly 32 Cube cores. The default `auto` and other
backends retain the existing Ascend indexer. `VLLM_USE_DEEP_GEMM=0` disables
the combined MQA path. The indexer uses the
A5 DeepGEMM-Ascend wheel integration from
[#24151](https://github.com/vllm-project/vllm-ascend/pull/24151) for paged scoring
and DeepSelect for Top-K. C1 also needs three candidate-block kernels from
DeepInfer. FlashMLA is required only when using the separate native attention
backend in [#24599](https://github.com/vllm-project/vllm-ascend/pull/24599).

## Prepare the A5 runtime

Build vLLM Ascend with the `deepgemm` extra in a matching Torch, torch-npu and
CANN environment. The A5 native build installs the DeepGEMM-Ascend extension
and JIT headers together. Use `python tools/deepgemm/verify_install.py` to
check those files in the built environment.

The standard A5 native build also builds the pinned
[DeepSelect Ascend wheel](https://github.com/deepseek-ai/DeepSelect/tree/bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18)
as an intermediate artifact and bundles its Python package and NPU extension
inside vLLM Ascend. A5 installations expose it as
`vllm_ascend.third_party.deep_select`. The build uses the same Torch,
torch-npu, CANN and `bisheng` toolchain as the vLLM Ascend build.
After #24151 is available, `pip install '.[deepgemm]'` or its editable
equivalent builds both native dependencies in a supported A5 environment.

For C1, make the directory containing
`deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py` from
DeepInfer `a679bb86ce36e883a98a97733492b686e5b9a08e` importable as
`candidate_blocks` in the worker environment. The file imports Ascend
TileLang (`tilelang.ascend.language`) and TileKernels (`tile_kernels`). Use
versions compatible with the pinned file and the vLLM Ascend A5 image.
Only the leaf module is needed from DeepInfer.

## Verify the installed environment

Run the following in the worker's Python environment before enabling MQA:

```bash
python - <<'PY'
import torch_npu
from vllm_ascend.third_party import deep_select
import candidate_blocks
from vllm_ascend.third_party.deepgemm import load_deepgemm

dg = load_deepgemm()
for name in (
    "get_paged_mqa_logits_metadata",
    "fp8_fp4_paged_mqa_logits",
    "get_paged_sparse_mqa_logits_metadata",
    "fp8_fp4_paged_sparse_mqa_logits",
):
    assert callable(getattr(dg, name)), name

assert callable(deep_select.topk)
assert all(deep_select.get_stride_requirement())
for name in (
    "candidate_block_max_tl",
    "get_candidate_compact_lens_tl",
    "restore_candidate_indices_inplace_tl",
):
    assert callable(getattr(candidate_blocks, name)), name
PY
```

The import check verifies the expected entry points. On Ascend 950, validate
C2 and both C1 layer roles against reference Top-K indices and valid lengths.
Exercise both eager decode and ACLGraph replay with padding.
