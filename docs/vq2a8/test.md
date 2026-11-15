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

../../../usr/local/python3.11.10/lib/python3.11/site-packages/sklearn/utils/_param_validation.py:14
  /usr/local/python3.11.10/lib/python3.11/site-packages/sklearn/utils/_param_validation.py:14: UserWarning: A NumPy version >=1.22.4 and <2.3.0 is required for this version of SciPy (detected version 2.4.6)
    from scipy.sparse import csr_array, issparse

../../../usr/local/python3.11.10/lib/python3.11/site-packages/torch/jit/_script.py:362: 14 warnings
  /usr/local/python3.11.10/lib/python3.11/site-packages/torch/jit/_script.py:362: DeprecationWarning: `torch.jit.script_method` is deprecated. Please switch to `torch.compile` or `torch.export`.
    warnings.warn(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
- generated xml file: /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_142958-po8gz9h5/device_routes.xml -
======================= 54 passed, 18 warnings in 40.16s =======================
STAGE=device_routes STATUS=passed
STAGE=full_ffn START LOG=/home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_142958-po8gz9h5/full_ffn.log
INFO 11-15 14:31:47 [__init__.py:52] Available plugins for group vllm.platform_plugins:
INFO 11-15 14:31:47 [__init__.py:54] - ascend -> vllm_ascend:register
INFO 11-15 14:31:47 [__init__.py:57] All plugins in this group will be loaded. Set `VLLM_PLUGINS` to control which plugins to load.
INFO 11-15 14:31:47 [__init__.py:272] Platform plugin ascend is activated
INFO 11-15 14:31:47 [platform.py:74] Breakable CUDAGraph on Ascend is opt-in; using VLLM_USE_BREAKABLE_CUDAGRAPH=0.
[2026-11-15 14:31:50] [INFO] get env ASCEND_CUSTOM_OPP_PATH = /usr/local/python3.11.10/lib/python3.11/site-packages/fla_npu/opp/vendors/fla_npu_transformer:/usr/local/python3.11.10/lib/python3.11/site-packages/fla_npu/opp/vendors/fla_npu_transformer/op_api/lib
[2026-11-15 14:31:50] [INFO] get env VLLM_USE_BREAKABLE_CUDAGRAPH = 0
INFO 11-15 14:31:51 [patch_indexer_kv_dtype.py:102] Patched AttentionConfig.indexer_kv_dtype to accept 'int8' (DeepSeek V4 Ascend indexer K cache dtype).
INFO 11-15 14:31:51 [patch_kv_cache_dtype.py:117] Patched CacheConfig.cache_dtype to accept 'int8' and 'mxfp8' (Ascend KV cache dtypes).
WARNING 11-15 14:31:52 [patch_triton.py:332] NPU Triton causal_conv1d_update is unavailable (cannot import name 'causal_conv1d_update_npu' from 'vllm_ascend.ops.triton.mamba.causal_conv1d' (/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/triton/mamba/causal_conv1d.py)); falling back to the PyTorch implementation, which syncs per request and therefore stalls ACL graph capture at decode-FULL.
WARNING 11-15 14:31:52 [indexer_topk.py:29] Failed to import the DeepSelect extension (vllm._deepselect_C): No module named 'vllm._deepselect_C'
[2026-11-15 14:31:53] [INFO] get env ASCEND_OPP_PATH = /usr/local/Ascend/cann-9.2.0/opp
[2026-11-15 14:31:53] [INFO] Patched Eagle3LlamaForCausalLM and Eagle3DeepseekV2ForCausalLM __init__ to use get_total_num_hidden_layers() for target_layer_num.
[2026-11-15 14:31:53] [INFO] get env LANG = C.UTF-8
============================= test session starts ==============================
platform linux -- Python 3.11.10, pytest-8.4.2, pluggy-1.6.0 -- /usr/local/python3.11.10/bin/python
cachedir: .pytest_cache
rootdir: /home/g00872988/vllm-ascend-vq2a8
configfile: pyproject.toml
plugins: xdist-3.6.1, platformdirs-4.12.4, anyio-4.15.1
collecting ... collected 6 items

tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py::test_gs32_real_experts_full_ffn_compare[vq2_to_vq2] [W1115 14:31:59.957788470 ToKernelNpu.cpp:40] Warning: Device do not support double dtype now, dtype cast replace with float. (function operator())
FAILED[INFO] Model cache cleared


=================================== FAILURES ===================================
_____________ test_gs32_real_experts_full_ffn_compare[vq2_to_vq2] ______________

request = <FixtureRequest for <Function test_gs32_real_experts_full_ffn_compare[vq2_to_vq2]>>
pair = ('vq2', 'vq2')

    @pytest.mark.parametrize("pair", FULL_FFN_PAIRS, ids=lambda pair: "_to_".join(pair))
    def test_gs32_real_experts_full_ffn_compare(request, pair):
        paths = selected_paths(request)
        _, _, entries = checkpoint_inventory(paths["model"])
        selected = select_fusion_expert(entries, pair)
        if selected is None:
            pytest.skip(f"No real {pair} expert in this checkpoint; this precision pair was not tested.")
        runtime = load_runtime(paths, selected["layer"], (selected["position"],))
        torch, spec = runtime.torch, runtime.spec
        generator = torch.Generator(device="cpu").manual_seed(95032)
        for rows in (1, 128, 129):
            hidden = (torch.randn(rows, spec.specs["gate_up"].columns, generator=generator) * 0.1).bfloat16()
            hidden = hidden.to(runtime.device)
            groups = route_counts(torch, runtime.layer, spec, (rows,), runtime.device, 1)
            expected, intermediate = runtime.oracle(hidden, groups, 1, runtime.limit)
            calls = runtime.launch.calls
>           actual = runtime.bank.apply(hidden, groups, 1, runtime.limit)[0]
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py:143: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
/usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_contextlib.py:124: in decorate_context
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
vllm_ascend/ops/fused_moe/vq2a8_gs32.py:271: in apply
    return self._apply_full_ffn(hidden_states, group_list, group_list_type, limit, capturing), None
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
vllm_ascend/ops/fused_moe/vq2a8_gs32.py:199: in _apply_full_ffn
    output, middle_scales = self.ops.full_ffn(data, scales, counts, self.full_ffn_bank)
                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py:70: in full_ffn
    output, middle_scales = self.ops.full_ffn(data, scales, counts, bank)
                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
vllm_ascend/ops/fused_moe/vq2a8_gs32.py:78: in full_ffn
    return self.operator(
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = <OpOverloadPacket(op='_C_ascend.mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz')>
args = (tensor([[-128.,   56.,   72.,  ...,  -52., -160., -144.]], device='npu:0',
       dtype=torch.float8_e4m3fn), tensor(...vice='npu:0', dtype=torch.uint8), tensor([221, 225, 106,  ..., 108, 114, 245], device='npu:0', dtype=torch.uint8), ...)
kwargs = {}

    def __call__(self, /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        # overloading __call__ to ensure torch.ops.foo.bar()
        # is still callable from JIT
        # We save the function ptr as the `op` attribute on
        # OpOverloadPacket to access it here.
    
        # Directly calling OverloadPacket goes into C++, which will check
        # the schema and cause an error for torchbind op when inputs consist of FakeScriptObject so we
        # intercept it here and call TorchBindOpverload instead.
        if self._has_torchbind_op_overload and _must_dispatch_in_python(args, kwargs):
            # pyrefly: ignore [bad-argument-type]
            return _call_overload_packet_from_python(self, *args, **kwargs)
>       return self._op(*args, **kwargs)
               ^^^^^^^^^^^^^^^^^^^^^^^^^
E       RuntimeError: call aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz failed, detail:[PID: 51331] 2026-11-15-14:31:59.017.439 Execution_Error(EZ1014): Failed to execute operator aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz_61_MixedW2W4GroupedMatmulSwigluQuantDownWeightNz. Reason: Failed to execute inferShape.
E               Solution: 1.If the inferShape function does not exist, check whether the inferShape function is registered successfully. 2.If the inferShape function fails to be executed, check the implementation logic of the inferShape function.
E       TraceBack (most recent call last):
E               x and down_norm_scale must be two-dimensional[FUNC:InferShape][FILE:mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_infershape.cpp][LINE:36]
E               Failed to execute operator aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz_61_MixedW2W4GroupedMatmulSwigluQuantDownWeightNz. Reason: Failed to execute inferShape.
E               Infer Shape failed.
E               InferShape failed for MixedW2W4GroupedMatmulSwigluQuantDownWeightNz

/usr/local/python3.11.10/lib/python3.11/site-packages/torch/_ops.py:1209: RuntimeError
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

../../../usr/local/python3.11.10/lib/python3.11/site-packages/sklearn/utils/_param_validation.py:14
  /usr/local/python3.11.10/lib/python3.11/site-packages/sklearn/utils/_param_validation.py:14: UserWarning: A NumPy version >=1.22.4 and <2.3.0 is required for this version of SciPy (detected version 2.4.6)
    from scipy.sparse import csr_array, issparse

../../../usr/local/python3.11.10/lib/python3.11/site-packages/torch/jit/_script.py:362: 14 warnings
  /usr/local/python3.11.10/lib/python3.11/site-packages/torch/jit/_script.py:362: DeprecationWarning: `torch.jit.script_method` is deprecated. Please switch to `torch.compile` or `torch.export`.
    warnings.warn(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
- generated xml file: /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_142958-po8gz9h5/full_ffn.xml -
=========================== short test summary info ============================
FAILED tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py::test_gs32_real_experts_full_ffn_compare[vq2_to_vq2] - RuntimeError: call aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz failed, detail:[PID: 51331] 2026-11-15-14:31:59.017.439 Execution_Error(EZ1014): Failed to execute operator aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz_61_MixedW2W4GroupedMatmulSwigluQuantDownWeightNz. Reason: Failed to execute inferShape.
        Solution: 1.If the inferShape function does not exist, check whether the inferShape function is registered successfully. 2.If the inferShape function fails to be executed, check the implementation logic of the inferShape function.
TraceBack (most recent call last):
        x and down_norm_scale must be two-dimensional[FUNC:InferShape][FILE:mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_infershape.cpp][LINE:36]
        Failed to execute operator aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz_61_MixedW2W4GroupedMatmulSwigluQuantDownWeightNz. Reason: Failed to execute inferShape.
        Infer Shape failed.
        InferShape failed for MixedW2W4GroupedMatmulSwigluQuantDownWeightNz
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
======================== 1 failed, 18 warnings in 9.18s ========================
STAGE=full_ffn STATUS=failed
STAGE=full_ffn RETURN_CODE=1
STAGE=full_ffn ERROR=pytest exited with return code 1; NPU CI requires at least one passed test, no failures/errors, and no unsupported skipped/xfail tests. See /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_142958-po8gz9h5/full_ffn.log
STAGE=full_ffn LOG_TAIL_BEGIN LOG=/home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_142958-po8gz9h5/full_ffn.log
    return self.operator(
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = <OpOverloadPacket(op='_C_ascend.mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz')>
args = (tensor([[-128.,   56.,   72.,  ...,  -52., -160., -144.]], device='npu:0',
       dtype=torch.float8_e4m3fn), tensor(...vice='npu:0', dtype=torch.uint8), tensor([221, 225, 106,  ..., 108, 114, 245], device='npu:0', dtype=torch.uint8), ...)
kwargs = {}

    def __call__(self, /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        # overloading __call__ to ensure torch.ops.foo.bar()
        # is still callable from JIT
        # We save the function ptr as the `op` attribute on
        # OpOverloadPacket to access it here.
    
        # Directly calling OverloadPacket goes into C++, which will check
        # the schema and cause an error for torchbind op when inputs consist of FakeScriptObject so we
        # intercept it here and call TorchBindOpverload instead.
        if self._has_torchbind_op_overload and _must_dispatch_in_python(args, kwargs):
            # pyrefly: ignore [bad-argument-type]
            return _call_overload_packet_from_python(self, *args, **kwargs)
>       return self._op(*args, **kwargs)
               ^^^^^^^^^^^^^^^^^^^^^^^^^
E       RuntimeError: call aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz failed, detail:[PID: 51331] 2026-11-15-14:31:59.017.439 Execution_Error(EZ1014): Failed to execute operator aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz_61_MixedW2W4GroupedMatmulSwigluQuantDownWeightNz. Reason: Failed to execute inferShape.
E               Solution: 1.If the inferShape function does not exist, check whether the inferShape function is registered successfully. 2.If the inferShape function fails to be executed, check the implementation logic of the inferShape function.
E       TraceBack (most recent call last):
E               x and down_norm_scale must be two-dimensional[FUNC:InferShape][FILE:mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_infershape.cpp][LINE:36]
E               Failed to execute operator aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz_61_MixedW2W4GroupedMatmulSwigluQuantDownWeightNz. Reason: Failed to execute inferShape.
E               Infer Shape failed.
E               InferShape failed for MixedW2W4GroupedMatmulSwigluQuantDownWeightNz

/usr/local/python3.11.10/lib/python3.11/site-packages/torch/_ops.py:1209: RuntimeError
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

../../../usr/local/python3.11.10/lib/python3.11/site-packages/sklearn/utils/_param_validation.py:14
  /usr/local/python3.11.10/lib/python3.11/site-packages/sklearn/utils/_param_validation.py:14: UserWarning: A NumPy version >=1.22.4 and <2.3.0 is required for this version of SciPy (detected version 2.4.6)
    from scipy.sparse import csr_array, issparse

../../../usr/local/python3.11.10/lib/python3.11/site-packages/torch/jit/_script.py:362: 14 warnings
  /usr/local/python3.11.10/lib/python3.11/site-packages/torch/jit/_script.py:362: DeprecationWarning: `torch.jit.script_method` is deprecated. Please switch to `torch.compile` or `torch.export`.
    warnings.warn(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
- generated xml file: /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_142958-po8gz9h5/full_ffn.xml -
=========================== short test summary info ============================
FAILED tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py::test_gs32_real_experts_full_ffn_compare[vq2_to_vq2] - RuntimeError: call aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz failed, detail:[PID: 51331] 2026-11-15-14:31:59.017.439 Execution_Error(EZ1014): Failed to execute operator aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz_61_MixedW2W4GroupedMatmulSwigluQuantDownWeightNz. Reason: Failed to execute inferShape.
        Solution: 1.If the inferShape function does not exist, check whether the inferShape function is registered successfully. 2.If the inferShape function fails to be executed, check the implementation logic of the inferShape function.
TraceBack (most recent call last):
        x and down_norm_scale must be two-dimensional[FUNC:InferShape][FILE:mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_infershape.cpp][LINE:36]
        Failed to execute operator aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz_61_MixedW2W4GroupedMatmulSwigluQuantDownWeightNz. Reason: Failed to execute inferShape.
        Infer Shape failed.
        InferShape failed for MixedW2W4GroupedMatmulSwigluQuantDownWeightNz
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
======================== 1 failed, 18 warnings in 9.18s ========================
STAGE=full_ffn LOG_TAIL_END
NPU_CI_STATUS=failed SUMMARY=/home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_142958-po8gz9h5/summary.json
