============================= test session starts ==============================
platform linux -- Python 3.11.10, pytest-8.4.2, pluggy-1.6.0 -- /usr/local/python3.11.10/bin/python
cachedir: .pytest_cache
rootdir: /home/g00872988/vllm-ascend-vq2a8
configfile: pyproject.toml
plugins: xdist-3.6.1, platformdirs-4.12.4, anyio-4.15.1
collecting ... collected 6 items

tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py::test_gs32_real_experts_full_ffn_compare[vq2_to_vq2] VQ2A8_GS32_FULL_FFN_OUTPUT={"layer": 0, "expert": 0, "position": 0, "pair": ["vq2", "vq2"], "rows": 1, "execution": "fused", "finite": true, "nrmse": 0.0, "peak_error_ratio": 0.0, "max_abs_error": 0.0}
VQ2A8_GS32_FULL_FFN_MIDDLE={"layer": 0, "expert": 0, "position": 0, "pair": ["vq2", "vq2"], "rows": 1, "execution": "fused", "scales": {"different": 0, "total": 64, "fraction": 0.0, "reference_sha256": "098873ab8a8c176f7e2a91eb2a1c0b9a6ba7c6a03db1a99d6eb210b264b832a6", "fused_sha256": "098873ab8a8c176f7e2a91eb2a1c0b9a6ba7c6a03db1a99d6eb210b264b832a6", "first_differences": []}}
VQ2A8_GS32_FULL_FFN_OUTPUT={"layer": 0, "expert": 0, "position": 0, "pair": ["vq2", "vq2"], "rows": 128, "execution": "fused", "finite": true, "nrmse": 0.00034834714286465315, "peak_error_ratio": 0.0035460992907801418, "max_abs_error": 1.52587890625e-05}
VQ2A8_GS32_FULL_FFN_MIDDLE={"layer": 0, "expert": 0, "position": 0, "pair": ["vq2", "vq2"], "rows": 128, "execution": "fused", "scales": {"different": 0, "total": 8192, "fraction": 0.0, "reference_sha256": "f072bea5fdc9724150543e5427f06ed29c1d215de6a7c2d3f63f723048e040c4", "fused_sha256": "f072bea5fdc9724150543e5427f06ed29c1d215de6a7c2d3f63f723048e040c4", "first_differences": []}}
VQ2A8_GS32_FULL_FFN_OUTPUT={"layer": 0, "expert": 0, "position": 0, "pair": ["vq2", "vq2"], "rows": 129, "execution": "fused", "finite": true, "nrmse": 0.00040996682116032523, "peak_error_ratio": 0.004291845493562232, "max_abs_error": 1.52587890625e-05}
VQ2A8_GS32_FULL_FFN_MIDDLE={"layer": 0, "expert": 0, "position": 0, "pair": ["vq2", "vq2"], "rows": 129, "execution": "fused", "scales": {"different": 0, "total": 8256, "fraction": 0.0, "reference_sha256": "b204c307b43aac18468a2cbfaf4a130b9bccf53bfb2f808a4a65613fe5ba6071", "fused_sha256": "b204c307b43aac18468a2cbfaf4a130b9bccf53bfb2f808a4a65613fe5ba6071", "first_differences": []}}
PASSED
tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py::test_gs32_real_experts_full_ffn_compare[vq2_to_mxfp4] VQ2A8_GS32_FULL_FFN_OUTPUT={"layer": 0, "expert": 4, "position": 4, "pair": ["vq2", "mxfp4"], "rows": 1, "execution": "fused", "finite": true, "nrmse": 0.0, "peak_error_ratio": 0.0, "max_abs_error": 0.0}
VQ2A8_GS32_FULL_FFN_MIDDLE={"layer": 0, "expert": 4, "position": 4, "pair": ["vq2", "mxfp4"], "rows": 1, "execution": "fused", "scales": {"different": 0, "total": 64, "fraction": 0.0, "reference_sha256": "4c2d3939c8af8a74a8e250c6d9fe41f65693b290cfe99c438719e6e4fc4a37fb", "fused_sha256": "4c2d3939c8af8a74a8e250c6d9fe41f65693b290cfe99c438719e6e4fc4a37fb", "first_differences": []}}
VQ2A8_GS32_FULL_FFN_OUTPUT={"layer": 0, "expert": 4, "position": 4, "pair": ["vq2", "mxfp4"], "rows": 128, "execution": "fused", "finite": true, "nrmse": 0.0005596936838299555, "peak_error_ratio": 0.0040650406504065045, "max_abs_error": 1.52587890625e-05}
VQ2A8_GS32_FULL_FFN_MIDDLE={"layer": 0, "expert": 4, "position": 4, "pair": ["vq2", "mxfp4"], "rows": 128, "execution": "fused", "scales": {"different": 0, "total": 8192, "fraction": 0.0, "reference_sha256": "eb858334cdcacd94283c6ec8f3fed1fa74b63e461232ee733ec4480f07bed680", "fused_sha256": "eb858334cdcacd94283c6ec8f3fed1fa74b63e461232ee733ec4480f07bed680", "first_differences": []}}
VQ2A8_GS32_FULL_FFN_OUTPUT={"layer": 0, "expert": 4, "position": 4, "pair": ["vq2", "mxfp4"], "rows": 129, "execution": "fused", "finite": true, "nrmse": 0.0003524669053297107, "peak_error_ratio": 0.0040650406504065045, "max_abs_error": 1.52587890625e-05}
VQ2A8_GS32_FULL_FFN_MIDDLE={"layer": 0, "expert": 4, "position": 4, "pair": ["vq2", "mxfp4"], "rows": 129, "execution": "fused", "scales": {"different": 0, "total": 8256, "fraction": 0.0, "reference_sha256": "b273ee2018849b09c5db99da8dc9abcdc2ab38dde5313564bd971adcb692df2d", "fused_sha256": "b273ee2018849b09c5db99da8dc9abcdc2ab38dde5313564bd971adcb692df2d", "first_differences": []}}
PASSED
tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py::test_gs32_real_experts_full_ffn_compare[mxfp4_to_mxfp4] VQ2A8_GS32_FULL_FFN_OUTPUT={"layer": 0, "expert": 50, "position": 50, "pair": ["mxfp4", "mxfp4"], "rows": 1, "execution": "fused", "finite": true, "nrmse": 0.0, "peak_error_ratio": 0.0, "max_abs_error": 0.0}
VQ2A8_GS32_FULL_FFN_MIDDLE={"layer": 0, "expert": 50, "position": 50, "pair": ["mxfp4", "mxfp4"], "rows": 1, "execution": "fused", "scales": {"different": 0, "total": 64, "fraction": 0.0, "reference_sha256": "2076009423f381e65f00f058d97a3028bb4965c306816e3e11363cf7a286c19e", "fused_sha256": "2076009423f381e65f00f058d97a3028bb4965c306816e3e11363cf7a286c19e", "first_differences": []}}
VQ2A8_GS32_FULL_FFN_OUTPUT={"layer": 0, "expert": 50, "position": 50, "pair": ["mxfp4", "mxfp4"], "rows": 128, "execution": "fused", "finite": true, "nrmse": 0.0004047367580358635, "peak_error_ratio": 0.004273504273504274, "max_abs_error": 1.52587890625e-05}
VQ2A8_GS32_FULL_FFN_MIDDLE={"layer": 0, "expert": 50, "position": 50, "pair": ["mxfp4", "mxfp4"], "rows": 128, "execution": "fused", "scales": {"different": 0, "total": 8192, "fraction": 0.0, "reference_sha256": "78859c113ebe52db806163dd8d7f1ebaa0b21fd6f84802de8f056d0502992bc8", "fused_sha256": "78859c113ebe52db806163dd8d7f1ebaa0b21fd6f84802de8f056d0502992bc8", "first_differences": []}}
VQ2A8_GS32_FULL_FFN_OUTPUT={"layer": 0, "expert": 50, "position": 50, "pair": ["mxfp4", "mxfp4"], "rows": 129, "execution": "fused", "finite": true, "nrmse": 0.00039653148376566825, "peak_error_ratio": 0.004016064257028112, "max_abs_error": 1.52587890625e-05}
VQ2A8_GS32_FULL_FFN_MIDDLE={"layer": 0, "expert": 50, "position": 50, "pair": ["mxfp4", "mxfp4"], "rows": 129, "execution": "fused", "scales": {"different": 0, "total": 8256, "fraction": 0.0, "reference_sha256": "771cd4a7d5962641f2caf2cc1d9c7e52675273144ddf58e1c80f0386cf58f40b", "fused_sha256": "771cd4a7d5962641f2caf2cc1d9c7e52675273144ddf58e1c80f0386cf58f40b", "first_differences": []}}
PASSED
tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py::test_gs32_full_ffn_mixed_graph_routes_and_buckets[prefix] FAILED[INFO] Model cache cleared


=================================== FAILURES ===================================
__________ test_gs32_full_ffn_mixed_graph_routes_and_buckets[prefix] ___________

request = <FixtureRequest for <Function test_gs32_full_ffn_mixed_graph_routes_and_buckets[prefix]>>
group_type = 0

    @pytest.mark.parametrize("group_type", (0, 1), ids=("prefix", "counts"))
    def test_gs32_full_ffn_mixed_graph_routes_and_buckets(request, group_type):
        paths = selected_paths(request)
        _, _, entries = checkpoint_inventory(paths["model"])
        selected = select_mixed_layer(entries)
        if selected is None:
            pytest.skip("No single real layer contains all W2/W2, W2/W4 and W4/W4 pairs; mixed launch was not tested.")
        runtime = load_runtime(paths, *selected, execution="full_graph")
        eager_runtime = load_runtime(paths, *selected, execution="fused")
        torch, spec = runtime.torch, runtime.spec
        bank = runtime.bank
        generator = torch.Generator(device="cpu").manual_seed(950384)
        originals, captures, scale_buffers = {}, {}, {}
        # Capture with no active routes. Replay must update scheduling on device;
        # no Python branch may freeze an initially inactive precision stage.
        empty = route_counts(torch, runtime.layer, spec, (0, 0, 0), runtime.device, group_type)
        for capacity in GRAPH_CAPACITIES:
            hidden = (torch.randn(capacity, spec.specs["gate_up"].columns, generator=generator) * 0.1).bfloat16()
            originals[capacity] = hidden.to(runtime.device)
            captures[capacity] = CapturedBank(
                runtime, bank, originals[capacity], empty, group_type, validity=bank.validity_buffer
            )
            scale_buffers[capacity] = runtime.launch.scales
        assert len(bank.capture_owners) == len(GRAPH_CAPACITIES)
        assert len({capture.output.data_ptr() for capture in captures.values()}) == len(GRAPH_CAPACITIES)
        submissions = runtime.launch.calls
        assert submissions > 0 and bank.full_ffn_graph_captures == len(GRAPH_CAPACITIES)
        for capacity in (384, 6, 128, 129, 6, 384):
            hidden = originals[capacity]
            cases = (
                (0, 0, 0),
                (capacity, 0, 0),
                (0, capacity, 0),
                (0, 0, capacity),
                (capacity // 3, capacity // 3, capacity - 2 * (capacity // 3)),
                (0, 0, 0),
                (1, 0, 1),
            )
            for counts in cases:
                groups = route_counts(torch, runtime.layer, spec, counts, runtime.device, group_type)
                active = sum(counts)
                inputs = hidden
                if active < capacity:
                    inputs = hidden.clone()
                    inputs[active:] = float("nan")
                    inputs[-1] = float("inf")
                expected, _ = runtime.oracle(inputs, groups, group_type, runtime.limit)
                eager = eager_runtime.bank.apply(inputs, groups, group_type, runtime.limit)[0]
                # Poison retained graph workspaces before every replay. Padding is
                # no longer cleared by the GS32 dispatcher; neither stale input nor
                # intermediate/output bytes may leak through active -> empty -> active.
>               captures[capacity].output.fill_(float("nan"))
E               RuntimeError: Inplace update to inference tensor outside InferenceMode is not allowed.You can make a clone to get a normal tensor before doing inplace update.See https://github.com/pytorch/rfcs/pull/17 for more details.

tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py:204: RuntimeError
=============================== warnings summary ===============================
../../../usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:13
  /usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")

../../../usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:35
  /usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")

../../../usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:49
  /usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")

../../../usr/local/python3.11.10/lib/python3.11/site-packages/torch/jit/_script.py:362: 14 warnings
  /usr/local/python3.11.10/lib/python3.11/site-packages/torch/jit/_script.py:362: DeprecationWarning: `torch.jit.script_method` is deprecated. Please switch to `torch.compile` or `torch.export`.
    warnings.warn(

tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py::test_gs32_real_experts_full_ffn_compare[vq2_to_mxfp4]
  /home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_full_ffn_layout.py:65: UserWarning: Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:437.)
    even_k = (even_rows & 15) | ((odd_rows & 15) << 4)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
- generated xml file: /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_151904-ah9yh13c/full_ffn.xml -
=========================== short test summary info ============================
FAILED tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py::test_gs32_full_ffn_mixed_graph_routes_and_buckets[prefix] - RuntimeError: Inplace update to inference tensor outside InferenceMode is not allowed.You can make a clone to get a normal tensor before doing inplace update.See https://github.com/pytorch/rfcs/pull/17 for more details.
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
================== 1 failed, 3 passed, 18 warnings in 29.05s ===================
STAGE=full_ffn STATUS=failed
STAGE=full_ffn RETURN_CODE=1
STAGE=full_ffn ERROR=pytest exited with return code 1; NPU CI requires at least one passed test, no failures/errors, and no unsupported skipped/xfail tests. See /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_151904-ah9yh13c/full_ffn.log
STAGE=full_ffn LOG_TAIL_BEGIN LOG=/home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_151904-ah9yh13c/full_ffn.log
            originals[capacity] = hidden.to(runtime.device)
            captures[capacity] = CapturedBank(
                runtime, bank, originals[capacity], empty, group_type, validity=bank.validity_buffer
            )
            scale_buffers[capacity] = runtime.launch.scales
        assert len(bank.capture_owners) == len(GRAPH_CAPACITIES)
        assert len({capture.output.data_ptr() for capture in captures.values()}) == len(GRAPH_CAPACITIES)
        submissions = runtime.launch.calls
        assert submissions > 0 and bank.full_ffn_graph_captures == len(GRAPH_CAPACITIES)
        for capacity in (384, 6, 128, 129, 6, 384):
            hidden = originals[capacity]
            cases = (
                (0, 0, 0),
                (capacity, 0, 0),
                (0, capacity, 0),
                (0, 0, capacity),
                (capacity // 3, capacity // 3, capacity - 2 * (capacity // 3)),
                (0, 0, 0),
                (1, 0, 1),
            )
            for counts in cases:
                groups = route_counts(torch, runtime.layer, spec, counts, runtime.device, group_type)
                active = sum(counts)
                inputs = hidden
                if active < capacity:
                    inputs = hidden.clone()
                    inputs[active:] = float("nan")
                    inputs[-1] = float("inf")
                expected, _ = runtime.oracle(inputs, groups, group_type, runtime.limit)
                eager = eager_runtime.bank.apply(inputs, groups, group_type, runtime.limit)[0]
                # Poison retained graph workspaces before every replay. Padding is
                # no longer cleared by the GS32 dispatcher; neither stale input nor
                # intermediate/output bytes may leak through active -> empty -> active.
>               captures[capacity].output.fill_(float("nan"))
E               RuntimeError: Inplace update to inference tensor outside InferenceMode is not allowed.You can make a clone to get a normal tensor before doing inplace update.See https://github.com/pytorch/rfcs/pull/17 for more details.

tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py:204: RuntimeError
=============================== warnings summary ===============================
../../../usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:13
  /usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")

../../../usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:35
  /usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")

../../../usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:49
  /usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
    @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")

../../../usr/local/python3.11.10/lib/python3.11/site-packages/torch/jit/_script.py:362: 14 warnings
  /usr/local/python3.11.10/lib/python3.11/site-packages/torch/jit/_script.py:362: DeprecationWarning: `torch.jit.script_method` is deprecated. Please switch to `torch.compile` or `torch.export`.
    warnings.warn(

tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py::test_gs32_real_experts_full_ffn_compare[vq2_to_mxfp4]
  /home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_full_ffn_layout.py:65: UserWarning: Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:437.)
    even_k = (even_rows & 15) | ((odd_rows & 15) << 4)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
- generated xml file: /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_151904-ah9yh13c/full_ffn.xml -
=========================== short test summary info ============================
FAILED tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py::test_gs32_full_ffn_mixed_graph_routes_and_buckets[prefix] - RuntimeError: Inplace update to inference tensor outside InferenceMode is not allowed.You can make a clone to get a normal tensor before doing inplace update.See https://github.com/pytorch/rfcs/pull/17 for more details.
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
================== 1 failed, 3 passed, 18 warnings in 29.05s ===================
STAGE=full_ffn LOG_TAIL_END
NPU_CI_STATUS=failed SUMMARY=/home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_151904-ah9yh13c/summary.json
