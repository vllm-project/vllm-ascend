=================================== FAILURES ===================================
_________________ test_gs32_full_ffn_full_ep_inventory_profile _________________

request = <FixtureRequest for <Function test_gs32_full_ffn_full_ep_inventory_profile>>
tmp_path = PosixPath('/home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_152750-c6oc6awo/full_ffn-tmp/test_gs32_full_ffn_full_ep_inv0')

    def test_gs32_full_ffn_full_ep_inventory_profile(request, tmp_path):
        """Single-NPU full EP-local inventory; excludes communication and attention."""
        paths = selected_paths(request)
        config, _, entries = checkpoint_inventory(paths["model"])
        placement = select_full_ep_inventory(entries, config["n_routed_experts"], ep_size=PROFILE_EP_SIZE)
        assert placement is not None, "The requested checkpoint must contain a nonempty EP-local inventory."
        runtime = load_runtime(
            paths,
            placement["layer"],
            placement["positions"],
            execution="full_graph",
            placement=placement,
            with_oracle=False,
        )
        torch, bank, spec = runtime.torch, runtime.bank, runtime.spec
        assert spec.expert_ids == placement["local_ids"]
        assert len(bank.full_ffn_expert_ids) == len(placement["global_ids"])
        assert bank.num_experts == placement["num_local_experts"]
        bank.defer_validity = True
        generator = torch.Generator(device="cpu").manual_seed(950640)
        hidden_by_rows, captures, routes_by_rows, expected_by_case = {}, {}, {}, {}
        group_type = 1
        for rows in PROFILE_GRAPH_ROWS:
            hidden_by_rows[rows] = (
                (torch.randn(rows, spec.specs["gate_up"].columns, generator=generator) * 0.1).bfloat16().to(runtime.device)
            )
            patterns = full_inventory_route_patterns(spec, rows)
            routes_by_rows[rows] = [
                (name, counts, route_counts(torch, runtime.layer, spec, counts, runtime.device, group_type))
                for name, counts in patterns
            ]
            empty = routes_by_rows[rows][0][2]
            captures[rows] = CapturedBank(
                runtime, bank, hidden_by_rows[rows], empty, group_type, validity=bank.validity_buffer, measure_capture=True
            )
        torch.npu.synchronize()
        from vllm_ascend.quantization.vq2a8_gs32_runtime import OPERATOR_NAME, OPERATOR_SCHEMA, runtime_artifacts
    
        report = {
            "schema_version": 2,
            "scope": (
                "Single NPU, complete real EP-local FFN inventory; excludes dispatch/collectives, "
                "attention, sampling and end-to-end service latency"
            ),
            "numerical_scope": (
                "Full inventory eager/graph equality; independent official-GMM and intermediate-scale "
                "validation remains in the separate real precision-pair tests"
            ),
            "timing_scope": (
                "NPU events include validity reset and full FFN submission/replay; host intervals include submission "
                "only. Warmup, synchronization, status reads and input copies are outside those intervals. "
                "Capture wall time includes capture finalization and device synchronization."
            ),
            "environment": {
                "python": platform.python_version(),
                "host_arch": platform.machine(),
                "torch": torch.__version__,
                "torch_npu": runtime.torch_npu_version,
                "device": str(runtime.device),
                "device_name": torch.npu.get_device_name(runtime.device),
            },
            "model_path": paths["model"],
            "config_sha256": profile_file_hash(Path(paths["model"]) / "config.json"),
            "index_sha256": profile_file_hash(Path(paths["model"]) / "model.safetensors.index.json"),
            "operator": {"name": OPERATOR_NAME, "schema": OPERATOR_SCHEMA},
            "artifacts": runtime_artifacts(torch),
            "placement": placement,
            "dimensions": {
                "input": spec.specs["gate_up"].columns,
                "middle": spec.specs["down"].columns,
                "output": spec.specs["down"].rows,
            },
            "captures": {str(rows): capture.capture_metrics for rows, capture in captures.items()},
            "resident_weights": tensor_storage_summary(torch, bank.full_ffn_bank["fields"]),
            "retained_capture_storage": tensor_storage_summary(torch, bank.capture_owners),
            "timings": [],
        }
    
        def check_validity():
            assert bool(bank.validity_buffer.cpu()), "The measured full FFN must pass its external owner validity check."
    
        for rows in PROFILE_GRAPH_ROWS:
            for name, counts, groups in routes_by_rows[rows]:
                bank.validity_buffer.zero_()
                eager = bank.apply(hidden_by_rows[rows], groups, group_type, runtime.limit)[0]
                torch.npu.synchronize()
                check_validity()
                expected = eager.cpu().clone()
                expected_by_case[rows, name] = expected
                graph_output = captures[rows].replay_checked(hidden_by_rows[rows], groups)
                torch.testing.assert_close(graph_output, expected, rtol=0, atol=0)
                assert bool(torch.isfinite(expected).all())
                assert not expected[sum(counts) :].count_nonzero()
    
                def eager_submit(hidden=hidden_by_rows[rows], current_groups=groups):
                    bank.validity_buffer.zero_()
                    return bank.apply(hidden, current_groups, group_type, runtime.limit)[0]
    
                def graph_submit(capture=captures[rows]):
                    capture.validity.zero_()
                    capture.graph.replay()
    
                report["timings"].append(
                    {
                        "phase": "decode",
                        "rows": rows,
                        "pattern": name,
                        "counts": counts,
                        "eager": measure_npu_submissions(
                            runtime, eager_submit, check_validity, warmups=TIMING_WARMUPS, repeats=TIMING_REPEATS
                        ),
                        "graph": measure_npu_submissions(
                            runtime, graph_submit, check_validity, warmups=TIMING_WARMUPS, repeats=TIMING_REPEATS
                        ),
                    }
                )
        # Prefill stays eager, as in serving. It is deliberately not captured into
        # an artificial 4096-row graph that the production configuration never uses.
        prefill = (
            (torch.randn(PROFILE_PREFILL_ROWS, spec.specs["gate_up"].columns, generator=generator) * 0.1)
            .bfloat16()
            .to(runtime.device)
        )
        for name, counts in full_inventory_route_patterns(spec, PROFILE_PREFILL_ROWS):
            if name not in ("balanced", "skewed"):
                continue
            groups = route_counts(torch, runtime.layer, spec, counts, runtime.device, group_type)
    
            def prefill_submit(current_groups=groups):
                bank.validity_buffer.zero_()
                return bank.apply(prefill, current_groups, group_type, runtime.limit)[0]
    
            report["timings"].append(
                {
                    "phase": "prefill_eager",
                    "rows": PROFILE_PREFILL_ROWS,
                    "pattern": name,
                    "counts": counts,
                    "eager": measure_npu_submissions(
                        runtime, prefill_submit, check_validity, warmups=TIMING_WARMUPS, repeats=TIMING_REPEATS
                    ),
                }
            )
        # No per-replay CPU result copy or event allocation in this stress loop.
        # Every replay's status is retained on device, so a later success cannot
        # hide an earlier failure. Changing routes alternates both graph buckets.
        history = torch.empty(PROFILE_REPLAY_STEPS, dtype=torch.bool, device=runtime.device)
        owner_count = len(bank.capture_owners)
        storage_before = tensor_storage_summary(torch, bank.capture_owners)
        submissions = runtime.launch.calls
        pointers = {rows: capture.addresses for rows, capture in captures.items()}
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(runtime.device)
        samples = [{"step": 0, **npu_memory_snapshot(torch, runtime.device)}]
        last_cases = {}
        for step in range(PROFILE_REPLAY_STEPS):
            rows = PROFILE_GRAPH_ROWS[step % len(PROFILE_GRAPH_ROWS)]
            patterns = routes_by_rows[rows]
            name, _, groups = patterns[(step // len(PROFILE_GRAPH_ROWS)) % len(patterns)]
            capture = captures[rows]
            capture.groups.copy_(groups)
            capture.validity.zero_()
            capture.graph.replay()
            history[step].copy_(capture.validity)
            last_cases[rows] = name
            if (step + 1) % PROFILE_MEMORY_INTERVAL == 0:
                torch.npu.synchronize()
                samples.append({"step": step + 1, **npu_memory_snapshot(torch, runtime.device)})
        torch.npu.synchronize()
        assert bool(history.cpu().all())
        assert runtime.launch.calls == submissions, "Graph replay must not submit through the Python FFN wrapper."
        assert len(bank.capture_owners) == owner_count
        assert tensor_storage_summary(torch, bank.capture_owners) == storage_before
        for rows, name in last_cases.items():
            capture = captures[rows]
            assert pointers[rows] == (
                capture.hidden.data_ptr(),
                capture.groups.data_ptr(),
                capture.output.data_ptr(),
                capture.validity.data_ptr(),
            )
            torch.testing.assert_close(capture.output.cpu(), expected_by_case[rows, name], rtol=0, atol=0)
        # Reserved memory is allocator cache and is reported, not equated to live
        # tensor ownership. Live allocations should plateau after full warmup.
        allocated_stable = all(sample["allocated_bytes"] == samples[0]["allocated_bytes"] for sample in samples)
        report["replay_stability"] = {
            "steps": PROFILE_REPLAY_STEPS,
            "samples": samples,
            "allocated_stable": allocated_stable,
            "capture_owner_count": owner_count,
            "storage": storage_before,
        }
        report["status"] = "PASS" if allocated_stable else "ALLOCATION_GROWTH"
        destination = tmp_path / "full-ep-ffn-profile.json"
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("VQ2A8_GS32_FULL_EP_PROFILE=" + json.dumps({"report_file": str(destination), **report}), flush=True)
>       assert allocated_stable, f"Repeated graph replay changed live allocation bytes after warmup; inspect {destination}."
E       AssertionError: Repeated graph replay changed live allocation bytes after warmup; inspect /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_152750-c6oc6awo/full_ffn-tmp/test_gs32_full_ffn_full_ep_inv0/full-ep-ffn-profile.json.
E       assert False

tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py:496: AssertionError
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
- generated xml file: /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_152750-c6oc6awo/full_ffn.xml -
=========================== short test summary info ============================
FAILED tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py::test_gs32_full_ffn_full_ep_inventory_profile - AssertionError: Repeated graph replay changed live allocation bytes after warmup; inspect /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_152750-c6oc6awo/full_ffn-tmp/test_gs32_full_ffn_full_ep_inv0/full-ep-ffn-profile.json.
assert False
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
============= 1 failed, 5 passed, 18 warnings in 209.85s (0:03:29) =============
STAGE=full_ffn STATUS=failed
STAGE=full_ffn RETURN_CODE=1
STAGE=full_ffn ERROR=pytest exited with return code 1; NPU CI requires at least one passed test, no failures/errors, and no unsupported skipped/xfail tests. See /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_152750-c6oc6awo/full_ffn.log
STAGE=full_ffn LOG_TAIL_BEGIN LOG=/home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_152750-c6oc6awo/full_ffn.log
            if (step + 1) % PROFILE_MEMORY_INTERVAL == 0:
                torch.npu.synchronize()
                samples.append({"step": step + 1, **npu_memory_snapshot(torch, runtime.device)})
        torch.npu.synchronize()
        assert bool(history.cpu().all())
        assert runtime.launch.calls == submissions, "Graph replay must not submit through the Python FFN wrapper."
        assert len(bank.capture_owners) == owner_count
        assert tensor_storage_summary(torch, bank.capture_owners) == storage_before
        for rows, name in last_cases.items():
            capture = captures[rows]
            assert pointers[rows] == (
                capture.hidden.data_ptr(),
                capture.groups.data_ptr(),
                capture.output.data_ptr(),
                capture.validity.data_ptr(),
            )
            torch.testing.assert_close(capture.output.cpu(), expected_by_case[rows, name], rtol=0, atol=0)
        # Reserved memory is allocator cache and is reported, not equated to live
        # tensor ownership. Live allocations should plateau after full warmup.
        allocated_stable = all(sample["allocated_bytes"] == samples[0]["allocated_bytes"] for sample in samples)
        report["replay_stability"] = {
            "steps": PROFILE_REPLAY_STEPS,
            "samples": samples,
            "allocated_stable": allocated_stable,
            "capture_owner_count": owner_count,
            "storage": storage_before,
        }
        report["status"] = "PASS" if allocated_stable else "ALLOCATION_GROWTH"
        destination = tmp_path / "full-ep-ffn-profile.json"
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("VQ2A8_GS32_FULL_EP_PROFILE=" + json.dumps({"report_file": str(destination), **report}), flush=True)
>       assert allocated_stable, f"Repeated graph replay changed live allocation bytes after warmup; inspect {destination}."
E       AssertionError: Repeated graph replay changed live allocation bytes after warmup; inspect /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_152750-c6oc6awo/full_ffn-tmp/test_gs32_full_ffn_full_ep_inv0/full-ep-ffn-profile.json.
E       assert False

tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py:496: AssertionError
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
- generated xml file: /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_152750-c6oc6awo/full_ffn.xml -
=========================== short test summary info ============================
FAILED tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py::test_gs32_full_ffn_full_ep_inventory_profile - AssertionError: Repeated graph replay changed live allocation bytes after warmup; inspect /home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_152750-c6oc6awo/full_ffn-tmp/test_gs32_full_ffn_full_ep_inv0/full-ep-ffn-profile.json.
assert False
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
============= 1 failed, 5 passed, 18 warnings in 209.85s (0:03:29) =============
STAGE=full_ffn LOG_TAIL_END
NPU_CI_STATUS=failed SUMMARY=/home/g00872988/vllm-ascend-vq2a8/benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_152750-c6oc6awo/summary.json
[root@controller vllm-ascend-vq2a8]# 