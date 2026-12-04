# DeepSeek V4.1 MQA indexer on Ascend 950

The `enable_deepgemm_mqa_indexer` switch is default-off. The indexer uses the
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

Build the Ascend DeepSelect wheel with the same Torch, torch-npu and CANN
toolchain used by the vLLM Ascend workers. Use a configured CANN toolkit with
`bisheng` and set `ASCEND_HOME_PATH` to its root. The commands pin DeepSelect
to the submodule revision of the [DeepInfer reference checkout](https://github.com/deepseek-ai/DeepInfer/tree/a679bb86ce36e883a98a97733492b686e5b9a08e).

```bash
git clone https://github.com/deepseek-ai/DeepSelect.git
git -C DeepSelect checkout bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18
git -C DeepSelect submodule update --init --recursive
DEEP_SELECT_BUILD_TARGET_PLATFORM=ASCEND \
  python -m pip wheel --no-build-isolation --no-deps -w wheelhouse ./DeepSelect
python -m pip install --no-deps wheelhouse/deep_select-*.whl
```

Install that wheel on each MQA worker. DeepSelect and the C1 candidate file
are provisioned separately from the vLLM Ascend wheel.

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
import deep_select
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
