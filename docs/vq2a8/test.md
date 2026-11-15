============================= test session starts ==============================
platform linux -- Python 3.11.10, pytest-8.4.2, pluggy-1.6.0 -- /usr/local/python3.11.10/bin/python
cachedir: .pytest_cache
rootdir: /home/g00872988/vllm-ascend-vq2a8
configfile: pyproject.toml
plugins: xdist-3.6.1, platformdirs-4.12.4, anyio-4.15.1
collecting ... collected 24 items

tests/e2e/nightly/test_vq2a8_gs32_ep_routes.py::test_gs32_ep_routes_padding_graph_dynamic_empty_and_recovery[int32-0-8-2] VQ2A8_EP_ROUTE_CASE={"context": "ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0", "flags": {"expected": [1], "eager": [0], "graph": [0]}, "restore_metadata": {"expected": [3, 1], "eager": [0, 0], "graph": [0, 0]}, "nonzero_counts": {"expected": [[0, 2], [127, 1]], "eager": [], "graph": []}, "metadata_mismatches": {"eager": 5, "graph": 5}, "capture_owners_stable": true}
FAILED[INFO] Model cache cleared


=================================== FAILURES ===================================
__ test_gs32_ep_routes_padding_graph_dynamic_empty_and_recovery[int32-0-8-2] ___

route_runtime = namespace(torch=<module 'torch' from '/usr/local/python3.11.10/lib/python3.11/site-packages/torch/__init__.py'>, devic...identity_metadata=<function prepare_identity_metadata at 0xfffb34551260>, restore=<function restore at 0xfffb34551440>)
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
        count_129 = partial.clone()
        count_129[first] = 129
        over_capacity = full.clone()
        over_capacity[first + 1] = 1
        cases = (
            ("partial", partial),
            ("full", full),
            ("empty", empty),
            ("missing_expert", missing),
            ("count_129", count_129),
            ("over_capacity", over_capacity),
            ("recovery", partial),
        )
    
        def host_group(counts):
            return counts.cumsum(0).to(dtype) if group_type == 0 else counts
    
        tensors = tuple(value.to(runtime.device) for value in (hidden, host_group(partial), expert_ids, logical_slots))
    
        def forward(retained=None):
            return runtime.metadata(
                tensors[0], tensors[1], group_type, tensors[2], tensors[3], allow_padding=True, retained=retained
            )
    
        stream = torch.npu.Stream(device=runtime.device)
        stream.wait_stream(torch.npu.current_stream(runtime.device))
        with torch.npu.stream(stream):
            for _ in range(2):
                forward()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        capture_scratch = []
        with torch.npu.graph(graph, stream=stream):
            result = forward(retained=capture_scratch)
        stream.synchronize()
        captured_addresses = tuple(tensor.data_ptr() for tensor in (*tensors, *result, *capture_scratch))
        geometry = f"ep_size={ep_size} capacity={capacity} group_type={group_type} dtype={dtype_name}"
        assert len(capture_scratch) == CAPTURE_SCRATCH_TENSORS, (
            f"{geometry} phase=capture expected {CAPTURE_SCRATCH_TENSORS} retained scratch tensors, "
            f"got {len(capture_scratch)}"
        )
        for index, (case, counts) in enumerate(cases):
            context = f"{geometry} case={case} index={index}"
            current_hidden = hidden + index
            group = host_group(counts)
            with torch.npu.stream(stream):
                tensors[0].copy_(current_hidden)
                tensors[1].copy_(group)
                graph.replay()
            stream.synchronize()
            graph_cpu = _snapshot_metadata(result)
            # Always obtain eager diagnostics for the same input before checking the
            # graph result. A replay validity failure must not hide an eager failure.
            eager_scratch = []
            with torch.npu.stream(stream):
                eager_result = forward(retained=eager_scratch)
            stream.synchronize()
            eager_cpu = _snapshot_metadata(eager_result)
            expected_metadata = route_reference(
                group.tolist(), group_type, experts, slots, capacity, allow_padding=True, max_count=None
            )
            _, source, inverse, valid = expected_metadata
            owners_stable = captured_addresses == tuple(
                tensor.data_ptr() for tensor in (*tensors, *result, *capture_scratch)
            )
>           _check_route_case(torch, eager_cpu, graph_cpu, expected_metadata, context=context, owners_stable=owners_stable)

tests/e2e/nightly/test_vq2a8_gs32_ep_routes.py:188: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

torch = <module 'torch' from '/usr/local/python3.11.10/lib/python3.11/site-packages/torch/__init__.py'>
eager_cpu = (tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,...-1, -1, -1, -1, -1, -1, -1]), tensor([-1, -1, -1, -1, -1, -1, -1, -1]), tensor([0], dtype=torch.int32), tensor([0, 0]))
graph_cpu = (tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,...-1, -1, -1, -1, -1, -1, -1]), tensor([-1, -1, -1, -1, -1, -1, -1, -1]), tensor([0], dtype=torch.int32), tensor([0, 0]))
expected = ([2, 0, 0, 0, 0, 0, ...], [1, 2, 0, -1, -1, -1, ...], [2, 0, 1, -1, -1, -1, ...], 1)

    def _check_route_case(torch, eager_cpu, graph_cpu, expected, *, context, owners_stable):
        results = {"eager": eager_cpu, "graph": graph_cpu}
        failures = {
            phase: _check_metadata(torch, result, expected, context=f"{context} phase={phase}")
            for phase, result in results.items()
        }
        counts = {"expected": expected[0], **{phase: result[0].tolist() for phase, result in results.items()}}
        print(
            "VQ2A8_EP_ROUTE_CASE="
            + json.dumps(
                {
                    "context": context,
                    "flags": {
                        "expected": [expected[3]],
                        **{phase: result[3].tolist() for phase, result in results.items()},
                    },
                    "restore_metadata": {
                        "expected": [sum(expected[0]), expected[3]],
                        **{phase: result[4].tolist() for phase, result in results.items()},
                    },
                    "nonzero_counts": {
                        phase: [(slot, count) for slot, count in enumerate(values) if count]
                        for phase, values in counts.items()
                    },
                    "metadata_mismatches": {phase: len(errors) for phase, errors in failures.items()},
                    "capture_owners_stable": owners_stable,
                }
            ),
            flush=True,
        )
        errors = failures["eager"] + failures["graph"]
        if not owners_stable:
            errors.append(f"{context} phase=graph capture input/output/scratch addresses changed")
>       assert not errors, "\n".join(errors)
E       AssertionError: ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=physical_counts actual_shape=(128,) expected_shape=(128,) mismatches=2 first(index,actual,expected)=[(0, 0, 2), (127, 0, 1)]
E         ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=gather actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 1), (1, -1, 2), (2, -1, 0)]
E         ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=inverse actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 2), (1, -1, 0), (2, -1, 1)]
E         ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=flags actual_shape=(1,) expected_shape=(1,) mismatches=1 first(index,actual,expected)=[(0, 0, 1)]
E         ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=restore_metadata actual_shape=(2,) expected_shape=(2,) mismatches=2 first(index,actual,expected)=[(0, 0, 3), (1, 0, 1)]
E         ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=physical_counts actual_shape=(128,) expected_shape=(128,) mismatches=2 first(index,actual,expected)=[(0, 0, 2), (127, 0, 1)]
E         ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=gather actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 1), (1, -1, 2), (2, -1, 0)]
E         ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=inverse actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 2), (1, -1, 0), (2, -1, 1)]
E         ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=flags actual_shape=(1,) expected_shape=(1,) mismatches=1 first(index,actual,expected)=[(0, 0, 1)]
E         ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=restore_metadata actual_shape=(2,) expected_shape=(2,) mismatches=2 first(index,actual,expected)=[(0, 0, 3), (1, 0, 1)]
E       assert not ['ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=physical_counts actual_shape=(128,) expected_shape=(128,) mismatches=2 first(index,actual,expected)=[(0, 0, 2), (127, 0, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=gather actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 1), (1, -1, 2), (2, -1, 0)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=inverse actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 2), (1, -1, 0), (2, -1, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=flags actual_shape=(1,) expected_shape=(1,) mismatches=1 first(index,actual,expected)=[(0, 0, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=restore_metadata actual_shape=(2,) expected_shape=(2,) mismatches=2 first(index,actual,expected)=[(0, 0, 3), (1, 0, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=physical_counts actual_shape=(128,) expected_shape=(128,) mismatches=2 first(index,actual,expected)=[(0, 0, 2), (127, 0, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=gather actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 1), (1, -1, 2), (2, -1, 0)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=inverse actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 2), (1, -1, 0), (2, -1, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=flags actual_shape=(1,) expected_shape=(1,) mismatches=1 first(index,actual,expected)=[(0, 0, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=restore_metadata actual_shape=(2,) expected_shape=(2,) mismatches=2 first(index,actual,expected)=[(0, 0, 3), (1, 0, 1)]']

tests/e2e/nightly/test_vq2a8_gs32_ep_routes.py:91: AssertionError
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
=========================== short test summary info ============================
FAILED tests/e2e/nightly/test_vq2a8_gs32_ep_routes.py::test_gs32_ep_routes_padding_graph_dynamic_empty_and_recovery[int32-0-8-2] - AssertionError: ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=physical_counts actual_shape=(128,) expected_shape=(128,) mismatches=2 first(index,actual,expected)=[(0, 0, 2), (127, 0, 1)]
  ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=gather actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 1), (1, -1, 2), (2, -1, 0)]
  ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=inverse actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 2), (1, -1, 0), (2, -1, 1)]
  ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=flags actual_shape=(1,) expected_shape=(1,) mismatches=1 first(index,actual,expected)=[(0, 0, 1)]
  ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=restore_metadata actual_shape=(2,) expected_shape=(2,) mismatches=2 first(index,actual,expected)=[(0, 0, 3), (1, 0, 1)]
  ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=physical_counts actual_shape=(128,) expected_shape=(128,) mismatches=2 first(index,actual,expected)=[(0, 0, 2), (127, 0, 1)]
  ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=gather actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 1), (1, -1, 2), (2, -1, 0)]
  ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=inverse actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 2), (1, -1, 0), (2, -1, 1)]
  ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=flags actual_shape=(1,) expected_shape=(1,) mismatches=1 first(index,actual,expected)=[(0, 0, 1)]
  ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=restore_metadata actual_shape=(2,) expected_shape=(2,) mismatches=2 first(index,actual,expected)=[(0, 0, 3), (1, 0, 1)]
assert not ['ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=physical_counts actual_shape=(128,) expected_shape=(128,) mismatches=2 first(index,actual,expected)=[(0, 0, 2), (127, 0, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=gather actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 1), (1, -1, 2), (2, -1, 0)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=inverse actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 2), (1, -1, 0), (2, -1, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=flags actual_shape=(1,) expected_shape=(1,) mismatches=1 first(index,actual,expected)=[(0, 0, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=eager field=restore_metadata actual_shape=(2,) expected_shape=(2,) mismatches=2 first(index,actual,expected)=[(0, 0, 3), (1, 0, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=physical_counts actual_shape=(128,) expected_shape=(128,) mismatches=2 first(index,actual,expected)=[(0, 0, 2), (127, 0, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=gather actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 1), (1, -1, 2), (2, -1, 0)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=inverse actual_shape=(8,) expected_shape=(8,) mismatches=3 first(index,actual,expected)=[(0, -1, 2), (1, -1, 0), (2, -1, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=flags actual_shape=(1,) expected_shape=(1,) mismatches=1 first(index,actual,expected)=[(0, 0, 1)]', 'ep_size=2 capacity=8 group_type=0 dtype=int32 case=partial index=0 phase=graph field=restore_metadata actual_shape=(2,) expected_shape=(2,) mismatches=2 first(index,actual,expected)=[(0, 0, 3), (1, 0, 1)]']
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
======================== 1 failed, 17 warnings in 4.85s ========================
[root@controller vllm-ascend-vq2a8]# 