\======================= 13 passed, 17 warnings in 6.51s ========================
STAGE=grouped_operator STATUS=passed
STAGE=ep_routes START LOG=/home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_155217-k3xegkur/ep_routes.log
INFO 11-15 15:56:39 [__init__.py:52] Available plugins for group vllm.platform_plugins:
INFO 11-15 15:56:39 [__init__.py:54] - ascend -> vllm_ascend:register
INFO 11-15 15:56:39 [__init__.py:57] All plugins in this group will be loaded. Set `VLLM_PLUGINS` to control which plugins to load.
INFO 11-15 15:56:39 [__init__.py:272] Platform plugin ascend is activated
INFO 11-15 15:56:39 [platform.py:74] Breakable CUDAGraph on Ascend is opt-in; using VLLM_USE_BREAKABLE_CUDAGRAPH=0.
[2026-11-15 15:56:42] [INFO] get env ASCEND_CUSTOM_OPP_PATH = /usr/local/python3.11.10/lib/python3.11/site-packages/fla_npu/opp/vendors/fla_npu_transformer:/usr/local/python3.11.10/lib/python3.11/site-packages/fla_npu/opp/vendors/fla_npu_transformer/op_api/lib
[2026-11-15 15:56:42] [INFO] get env VLLM_USE_BREAKABLE_CUDAGRAPH = 0
INFO 11-15 15:56:43 [patch_indexer_kv_dtype.py:102] Patched AttentionConfig.indexer_kv_dtype to accept 'int8' (DeepSeek V4 Ascend indexer K cache dtype).
INFO 11-15 15:56:43 [patch_kv_cache_dtype.py:117] Patched CacheConfig.cache_dtype to accept 'int8' and 'mxfp8' (Ascend KV cache dtypes).
WARNING 11-15 15:56:44 [patch_triton.py:332] NPU Triton causal_conv1d_update is unavailable (cannot import name 'causal_conv1d_update_npu' from 'vllm_ascend.ops.triton.mamba.causal_conv1d' (/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/triton/mamba/causal_conv1d.py)); falling back to the PyTorch implementation, which syncs per request and therefore stalls ACL graph capture at decode-FULL.
WARNING 11-15 15:56:44 [indexer_topk.py:29] Failed to import the DeepSelect extension (vllm._deepselect_C): No module named 'vllm._deepselect_C'
[2026-11-15 15:56:45] [INFO] get env ASCEND_OPP_PATH = /usr/local/Ascend/cann-9.2.0/opp
[2026-11-15 15:56:45] [INFO] Patched Eagle3LlamaForCausalLM and Eagle3DeepseekV2ForCausalLM __init__ to use get_total_num_hidden_layers() for target_layer_num.
[2026-11-15 15:56:45] [INFO] get env LANG = C.UTF-8
============================= test session starts ==============================
platform linux -- Python 3.11.10, pytest-8.4.2, pluggy-1.6.0 -- /usr/local/python3.11.10/bin/python
cachedir: .pytest_cache
rootdir: /home/g00872988/vllm-ascend-vq2a8
configfile: pyproject.toml
plugins: xdist-3.6.1, platformdirs-4.12.4, anyio-4.15.1
collecting ... collected 24 items

tests/e2e/nightly/test_vq2a8_gs32_ep_routes.py::test_gs32_ep_routes_padding_graph_dynamic_empty_and_recovery[int32-0-8-2] FAILED[INFO] Model cache cleared


=================================== FAILURES ===================================
__ test_gs32_ep_routes_padding_graph_dynamic_empty_and_recovery[int32-0-8-2] ___

route_runtime = namespace(torch=<module 'torch' from '/usr/local/python3.11.10/lib/python3.11/site-packages/torch/__init__.py'>, devic...identity_metadata=<function prepare_identity_metadata at 0xfffb45f14fe0>, restore=<function restore at 0xfffb45f151c0>)
ep_size = 2, capacity = 8, group_type = 0, dtype_name = 'int32'

    @pytest.mark.parametrize("ep_size", [2, 4, 8])
    @pytest.mark.parametrize("capacity", [8, 256])
    @pytest.mark.parametrize("group_type", [0, 1])
    @pytest.mark.parametrize("dtype_name", ["int32", "int64"])
    def test_gs32_ep_routes_padding_graph_dynamic_empty_and_recovery(
        route_runtime,  # noqa: F811 - imported pytest fixture
        ep_size,
        capacity,
        group_type,
        dtype_name,
    ):
        runtime, torch = route_runtime, route_runtime.torch
        local_experts = 256 // ep_size
        first = 256 - local_experts
        experts = list(reversed(range(first, 256)))
        slots = [-1] * 256
        for slot, expert in enumerate(experts):
            slots[expert] = slot
        hidden = torch.arange(capacity * 64).reshape(capacity, 64).bfloat16()
        expert_ids = torch.tensor(experts, dtype=torch.int64)
        logical_slots = torch.tensor(slots, dtype=torch.int64)
        dtype = getattr(torch, dtype_name)
        partial = torch.zeros(256, dtype=dtype)
        partial[first], partial[-1] = 1, 2
        empty = torch.zeros_like(partial)
        full = torch.zeros_like(partial)
        full[first], full[-1] = min(capacity, 128), max(0, capacity - 128)
        missing = partial.clone()
        missing[0] = 1
        over_group = partial.clone()
        over_group[first] = 129
        over_capacity = full.clone()
        over_capacity[first + 1] = 1
        values = (partial, full, empty, missing, over_group, over_capacity, partial)
    
        def host_group(counts):
            return counts.cumsum(0).to(dtype) if group_type == 0 else counts
    
        tensors = tuple(value.to(runtime.device) for value in (hidden, host_group(partial), expert_ids, logical_slots))
    
        def forward():
            return runtime.metadata(tensors[0], tensors[1], group_type, tensors[2], tensors[3], allow_padding=True)
    
        stream = torch.npu.Stream(device=runtime.device)
        stream.wait_stream(torch.npu.current_stream(runtime.device))
        with torch.npu.stream(stream):
            for _ in range(2):
                forward()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            result = forward()
        stream.synchronize()
        for index, counts in enumerate(values):
            current_hidden = hidden + index
            group = host_group(counts)
            with torch.npu.stream(stream):
                tensors[0].copy_(current_hidden)
                tensors[1].copy_(group)
                graph.replay()
            stream.synchronize()
            physical, source, inverse, valid = route_reference(
                group.tolist(), group_type, experts, slots, capacity, allow_padding=True, max_count=None
            )
>           assert result[3].cpu().tolist() == [valid]
E           assert [0] == [1]
E             
E             At index 0 diff: 0 != 1
E             
E             Full diff:
E               [
E             -     1,
E             ?     ^
E             +     0,
E             ?     ^
E               ]

tests/e2e/nightly/test_vq2a8_gs32_ep_routes.py:81: AssertionError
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

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
- generated xml file: /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_155217-k3xegkur/ep_routes.xml -
=========================== short test summary info ============================
FAILED tests/e2e/nightly/test_vq2a8_gs32_ep_routes.py::test_gs32_ep_routes_padding_graph_dynamic_empty_and_recovery[int32-0-8-2] - assert [0] == [1]
  
  At index 0 diff: 0 != 1
  
  Full diff:
    [
  -     1,
  ?     ^
  +     0,
  ?     ^
    ]
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
======================== 1 failed, 17 warnings in 6.04s ========================
STAGE=ep_routes STATUS=failed
STAGE=ep_routes RETURN_CODE=1
STAGE=ep_routes ERROR=pytest exited with return code 1; NPU CI requires at least one passed test, no failures/errors, and no unsupported skipped/xfail tests. See /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_155217-k3xegkur/ep_routes.log
STAGE=ep_routes LOG_TAIL_BEGIN LOG=/home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_155217-k3xegkur/ep_routes.log
                forward()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            result = forward()
        stream.synchronize()
        for index, counts in enumerate(values):
            current_hidden = hidden + index
            group = host_group(counts)
            with torch.npu.stream(stream):
                tensors[0].copy_(current_hidden)
                tensors[1].copy_(group)
                graph.replay()
            stream.synchronize()
            physical, source, inverse, valid = route_reference(
                group.tolist(), group_type, experts, slots, capacity, allow_padding=True, max_count=None
            )
>           assert result[3].cpu().tolist() == [valid]
E           assert [0] == [1]
E             
E             At index 0 diff: 0 != 1
E             
E             Full diff:
E               [
E             -     1,
E             ?     ^
E             +     0,
E             ?     ^
E               ]

tests/e2e/nightly/test_vq2a8_gs32_ep_routes.py:81: AssertionError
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

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
- generated xml file: /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_155217-k3xegkur/ep_routes.xml -
=========================== short test summary info ============================
FAILED tests/e2e/nightly/test_vq2a8_gs32_ep_routes.py::test_gs32_ep_routes_padding_graph_dynamic_empty_and_recovery[int32-0-8-2] - assert [0] == [1]
  
  At index 0 diff: 0 != 1
  
  Full diff:
    [
  -     1,
  ?     ^
  +     0,
  ?     ^
    ]
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
======================== 1 failed, 17 warnings in 6.04s ========================
STAGE=ep_routes LOG_TAIL_END
NPU_CI_STATUS=failed SUMMARY=/home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_155217-k3xegkur/summary.json
