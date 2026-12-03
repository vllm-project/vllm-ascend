/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
INFO 11-29 14:41:53 [__init__.py:52] Available plugins for group vllm.platform_plugins:
INFO 11-29 14:41:53 [__init__.py:54] - ascend -> vllm_ascend:register
INFO 11-29 14:41:53 [__init__.py:57] All plugins in this group will be loaded. Set `VLLM_PLUGINS` to control which plugins to load.
INFO 11-29 14:41:53 [__init__.py:272] Platform plugin ascend is activated
INFO 11-29 14:41:53 [platform.py:74] Breakable CUDAGraph on Ascend is opt-in; using VLLM_USE_BREAKABLE_CUDAGRAPH=0.
VQ2A8_RUNTIME={"schema_version": 2, "status": "preflight_passed", "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero", "quantization": "vq2a8", "operator": {"name": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz", "schema": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz(Tensor x, Tensor gate_weight, Tensor gate_aux, Tensor gate_norm, Tensor down_weight, Tensor down_aux, Tensor down_norm, Tensor x_scale, Tensor counts, Tensor gate_bitmap, Tensor down_bitmap, int swiglu_variant) -> (Tensor output, Tensor intermediate_scale)"}, "execution": {"enforce_eager": false, "cudagraph_mode": "FULL_DECODE_ONLY", "capture_sizes": [1, 2, 4, 8, 16, 32, 64]}, "server_revision": "1ff0edf572914adc7ca34fda0d9a83a6717bdde3", "host": "127.0.0.1", "port": 8003, "serving_config": {"async_scheduling": false, "multistream_dsv4_dsa_overlap": false, "max_model_len": 136192, "max_num_seqs": 64, "max_num_batched_tokens": 8192, "enable_chunked_prefill": true, "enable_prefix_caching": false, "enable_log_stats": true, "enable_prompt_tokens_details": true, "enable_auto_tool_choice": false, "block_size": 32, "kv_cache_memory_bytes": null, "gpu_memory_utilization": 0.8, "tensor_parallel_size": 4, "data_parallel_size": 1, "expert_parallel_size": 4}, "artifacts": {"extension": {"path": "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/vllm_ascend_C.cpython-311-aarch64-linux-gnu.so", "sha256": "f58c9a9dc8519986cf3e0c7d80f1f43a465311fcca09368d330f9443469b680b"}, "opp": [], "scope": "registered_operator_and_visible_artifacts"}, "versions": {"vllm": "0.30.0+empty", "vllm-ascend": "0.1.dev6213+ga48688409", "torch": "2.10.0", "torch-npu": "2.10.0.post7", "triton": "3.6.0", "triton-ascend": "3.6.0+dev20261013220622"}, "diagnostics": {"directory": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/gather-ab/20261129_144151_013587/triton/workers", "synchronize": true}, "model_files_sha256": {"config.json": "d164072b0683f4e813e20582c82d7f7d74242bb3f919a7aa82c9ed2300b12105", "model.safetensors.index.json": "e911c058aee986daad999b66ac602b9eebf6267f9ca17b19c14da439095b5368"}, "device_execution_verified": false}
INFO 11-29 14:42:00 [__init__.py:52] Available plugins for group vllm.platform_plugins:
INFO 11-29 14:42:00 [__init__.py:54] - ascend -> vllm_ascend:register
INFO 11-29 14:42:00 [__init__.py:57] All plugins in this group will be loaded. Set `VLLM_PLUGINS` to control which plugins to load.
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
INFO 11-29 14:42:00 [__init__.py:272] Platform plugin ascend is activated
INFO 11-29 14:42:00 [platform.py:74] Breakable CUDAGraph on Ascend is opt-in; using VLLM_USE_BREAKABLE_CUDAGRAPH=0.
INFO 11-29 14:42:07 [patch_indexer_kv_dtype.py:102] Patched AttentionConfig.indexer_kv_dtype to accept 'int8' (DeepSeek V4 Ascend indexer K cache dtype).
INFO 11-29 14:42:07 [patch_kv_cache_dtype.py:117] Patched CacheConfig.cache_dtype to accept 'int8' and 'mxfp8' (Ascend KV cache dtypes).
INFO 11-29 14:42:07 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
INFO 11-29 14:42:07 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
WARNING 11-29 14:42:07 [indexer_topk.py:29] Failed to import the DeepSelect extension (vllm._deepselect_C): No module named 'vllm._deepselect_C'
(APIServer pid=179080) INFO 11-29 14:42:07 [api_utils.py:347] 
(APIServer pid=179080) INFO 11-29 14:42:07 [api_utils.py:347]        █     █     █▄   ▄█
(APIServer pid=179080) INFO 11-29 14:42:07 [api_utils.py:347]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.30.0
(APIServer pid=179080) INFO 11-29 14:42:07 [api_utils.py:347]   █▄█▀ █     █     █     █  model   /mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
(APIServer pid=179080) INFO 11-29 14:42:07 [api_utils.py:347]    ▀▀  ▀▀▀▀▀ ▀▀▀▀▀ ▀     ▀
(APIServer pid=179080) INFO 11-29 14:42:07 [api_utils.py:347] 
(APIServer pid=179080) INFO 11-29 14:42:07 [api_utils.py:286] non-default args: {'model_tag': '/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero', 'enable_prompt_tokens_details': True, 'host': '127.0.0.1', 'port': 8003, 'model': '/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero', 'tokenizer_mode': 'deepseek_v4', 'dtype': 'bfloat16', 'max_model_len': 136192, 'quantization': 'vq2a8', 'served_model_name': ['vq2a8'], 'generation_config': 'vllm', 'load_format': 'safetensors', 'reasoning_parser': 'deepseek_v4', 'distributed_executor_backend': 'mp', 'tensor_parallel_size': 4, 'enable_expert_parallel': True, 'all2all_backend': 'flashinfer_all2allv', 'worker_cls': 'vllm_ascend.worker.v2.diagnostic_worker.DiagnosticNPUWorker', 'block_size': 32, 'gpu_memory_utilization': 0.8, 'enable_prefix_caching': False, 'max_num_batched_tokens': 8192, 'max_num_seqs': 64, 'enable_chunked_prefill': True, 'async_scheduling': False, 'compilation_config': {'mode': <CompilationMode.NONE: 0>, 'debug_dump_path': None, 'cache_dir': '', 'compile_cache_save_format': 'binary', 'backend': 'vllm_ascend.compilation.compiler_interface.AscendCompiler', 'custom_ops': [], 'ir_enable_torch_wrap': None, 'splitting_ops': None, 'compile_mm_encoder': False, 'cudagraph_mm_encoder': False, 'encoder_cudagraph_token_budgets': [], 'encoder_cudagraph_max_vision_items_per_batch': 0, 'encoder_cudagraph_max_frames_per_batch': None, 'compile_sizes': None, 'compile_ranges_endpoints': None, 'inductor_compile_config': {'enable_auto_functionalized_v2': False, 'size_asserts': False, 'alignment_asserts': False, 'scalar_asserts': False, 'combo_kernels': True, 'benchmark_combo_kernel': True}, 'inductor_passes': {}, 'cudagraph_mode': <CUDAGraphMode.FULL_DECODE_ONLY: (2, 0)>, 'cudagraph_num_of_warmups': 1, 'cudagraph_capture_sizes': [1, 2, 4, 8, 16, 32, 64], 'cudagraph_copy_inputs': False, 'cudagraph_specialize_lora': True, 'use_inductor_graph_partition': None, 'pass_config': {}, 'max_cudagraph_capture_size': 64, 'dynamic_shapes_config': {'type': <DynamicShapesType.BACKED: 'backed'>, 'evaluate_guards': False, 'assume_32_bit_indexing': False}, 'local_cache_dir': None, 'fast_moe_cold_start': None, 'static_all_moe_layers': []}, 'additional_config': {'enable_flashcomm1': False, 'mix_placement': False, 'multistream_overlap_shared_expert': False, 'multistream_dsv4_dsa_overlap': False, 'vq2a8_diagnostics': {'directory': '/home/g00872988/vllm-ascend-vq2a8/benchmark-results/gather-ab/20261129_144151_013587/triton/workers', 'synchronize': True}, 'ascend_compilation_config': {'enable_npugraph_ex': False}}}
(APIServer pid=179080) INFO 11-29 14:42:07 [model.py:692] Resolved architecture: DeepseekV4ForCausalLM
(APIServer pid=179080) INFO 11-29 14:42:07 [model.py:2030] Using max model len 136192
(APIServer pid=179080) INFO 11-29 14:42:07 [scheduler.py:288] Chunked prefill is enabled with max_num_batched_tokens=8192.
(APIServer pid=179080) WARNING 11-29 14:42:07 [vllm.py:1570] Inductor compilation was disabled by user settings, optimizations settings that are only active during inductor compilation will be ignored.
(APIServer pid=179080) INFO 11-29 14:42:07 [kernel.py:416] Final IR op priority after setting platform defaults: IrOpPriorityConfig(rms_norm=['native'], fused_add_rms_norm=['native'], gelu_and_mul_sparse=['native'])
(APIServer pid=179080) INFO 11-29 14:42:07 [utils.py:225] No quantization signature detected from model files for "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero". The model will be loaded as float. To force a quantization method, pass "--quantization <method>" explicitly.
(APIServer pid=179080) WARNING 11-29 14:42:07 [platform.py:734] GPU-specific parameter is not supported on Ascend. parameter=disable_cascade_attn, value=True, action: resetting to False.
(APIServer pid=179080) INFO 11-29 14:42:07 [platform.py:948] The timeout interval of the HCCL operator is 1836s. Timeout in seconds for execute_model RPC calls in multiprocessing must be greater than 1836s, Set VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
(APIServer pid=179080) INFO 11-29 14:42:07 [ascend_config.py:332] Dynamic EPLB is False
(APIServer pid=179080) INFO 11-29 14:42:07 [ascend_config.py:333] The number of redundant experts is 0
(APIServer pid=179080) INFO 11-29 14:42:07 [ascend_config.py:773] FlashComm1 is disabled. Using flashinfer_all2allv as the all2all backend.
(APIServer pid=179080) INFO 11-29 14:42:07 [platform.py:1467] Set PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
(APIServer pid=179080) INFO 11-29 14:42:08 [compilation.py:336] Enabled custom fusions: norm_quant, act_quant
INFO 11-29 14:42:11 [__init__.py:52] Available plugins for group vllm.platform_plugins:
INFO 11-29 14:42:11 [__init__.py:54] - ascend -> vllm_ascend:register
INFO 11-29 14:42:11 [__init__.py:57] All plugins in this group will be loaded. Set `VLLM_PLUGINS` to control which plugins to load.
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
INFO 11-29 14:42:11 [__init__.py:272] Platform plugin ascend is activated
INFO 11-29 14:42:11 [platform.py:74] Breakable CUDAGraph on Ascend is opt-in; using VLLM_USE_BREAKABLE_CUDAGRAPH=0.
INFO 11-29 14:42:17 [patch_indexer_kv_dtype.py:102] Patched AttentionConfig.indexer_kv_dtype to accept 'int8' (DeepSeek V4 Ascend indexer K cache dtype).
INFO 11-29 14:42:17 [patch_kv_cache_dtype.py:117] Patched CacheConfig.cache_dtype to accept 'int8' and 'mxfp8' (Ascend KV cache dtypes).
WARNING 11-29 14:42:17 [indexer_topk.py:29] Failed to import the DeepSelect extension (vllm._deepselect_C): No module named 'vllm._deepselect_C'
INFO 11-29 14:42:17 [ascend_config.py:332] Dynamic EPLB is False
INFO 11-29 14:42:17 [ascend_config.py:333] The number of redundant experts is 0
INFO 11-29 14:42:17 [ascend_config.py:773] FlashComm1 is disabled. Using flashinfer_all2allv as the all2all backend.
(EngineCore pid=179430) INFO 11-29 14:42:17 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
(EngineCore pid=179430) INFO 11-29 14:42:17 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
(EngineCore pid=179430) INFO 11-29 14:42:17 [core.py:123] Initializing a V1 LLM engine (v0.30.0) with config: model='/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero', speculative_config=None, tokenizer='/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero', skip_tokenizer_init=False, tokenizer_mode=deepseek_v4, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=136192, download_dir=None, load_format=safetensors, tensor_parallel_size=4, pipeline_parallel_size=1, data_parallel_size=1, decode_context_parallel_size=1, dcp_comm_backend=ag_rs, disable_custom_all_reduce=True, quantization=vq2a8, quantization_config=None, enforce_eager=False, enable_return_routed_experts=False, kv_cache_dtype=auto, device_config=npu, structured_outputs_config=StructuredOutputsConfig(backend='auto', disable_any_whitespace=False, disable_additional_properties=False, reasoning_parser='deepseek_v4', reasoning_parser_plugin='', enable_in_reasoning=False), observability_config=ObservabilityConfig(show_hidden_metrics_for_version=None, otlp_traces_endpoint=None, collect_detailed_traces=None, per_request_spec_decode_metrics='none', kv_cache_metrics=False, kv_cache_metrics_sample=0.01, cudagraph_metrics=False, enable_layerwise_nvtx_tracing=False, enable_mfu_metrics=False, enable_mm_processor_stats=False, enable_logging_iteration_details=False, jit_monitor_mode='warn', jit_monitor_verbose=False), seed=0, served_model_name=vq2a8, enable_prefix_caching=False, enable_chunked_prefill=True, pooler_config=None, compilation_config={'mode': <CompilationMode.NONE: 0>, 'debug_dump_path': None, 'cache_dir': '', 'compile_cache_save_format': 'binary', 'backend': 'vllm_ascend.compilation.compiler_interface.AscendCompiler', 'custom_ops': ['all'], 'ir_enable_torch_wrap': False, 'splitting_ops': [], 'compile_mm_encoder': False, 'cudagraph_mm_encoder': False, 'encoder_cudagraph_token_budgets': [], 'encoder_cudagraph_max_vision_items_per_batch': 0, 'encoder_cudagraph_max_frames_per_batch': None, 'compile_sizes': [], 'compile_ranges_endpoints': [8192], 'inductor_compile_config': {'enable_auto_functionalized_v2': False, 'size_asserts': False, 'alignment_asserts': False, 'scalar_asserts': False, 'combo_kernels': True, 'benchmark_combo_kernel': True}, 'inductor_passes': {}, 'cudagraph_mode': <CUDAGraphMode.FULL_DECODE_ONLY: (2, 0)>, 'cudagraph_num_of_warmups': 1, 'cudagraph_capture_sizes': [1, 2, 4, 8, 16, 32, 64], 'cudagraph_copy_inputs': False, 'cudagraph_specialize_lora': True, 'use_inductor_graph_partition': False, 'pass_config': {'fuse_norm_quant': True, 'fuse_act_quant': True, 'fuse_attn_quant': False, 'enable_sp': False, 'fuse_gemm_comms': False, 'fuse_allreduce_rms': False, 'enable_qk_norm_rope_fusion': False, 'fuse_rope_kvcache_cat_mla': False, 'fuse_act_padding': False, 'fuse_qk_norm_rope_kvcache': False}, 'max_cudagraph_capture_size': 64, 'dynamic_shapes_config': {'type': <DynamicShapesType.BACKED: 'backed'>, 'evaluate_guards': False, 'assume_32_bit_indexing': False}, 'local_cache_dir': None, 'fast_moe_cold_start': True, 'static_all_moe_layers': []}, kernel_config=KernelConfig(ir_op_priority=IrOpPriorityConfig(rms_norm=['native'], fused_add_rms_norm=['native'], gelu_and_mul_sparse=['native']), enable_flashinfer_autotune=True, enable_cutedsl_warmup=True, enable_jit_warmup=True, moe_backend='auto', sparse_indexer_topk_backend='auto', linear_backend='auto', linear_backend_per_quant=None)
(EngineCore pid=179430) INFO 11-29 14:42:17 [multiproc_executor.py:153] DP group leader: node_rank=0, node_rank_within_dp=0, master_addr=127.0.0.1, mq_connect_ip=141.61.49.217 (local), world_size=4, local_world_size=4
INFO 11-29 14:42:20 [__init__.py:52] Available plugins for group vllm.platform_plugins:
INFO 11-29 14:42:20 [__init__.py:54] - ascend -> vllm_ascend:register
INFO 11-29 14:42:20 [__init__.py:57] All plugins in this group will be loaded. Set `VLLM_PLUGINS` to control which plugins to load.
INFO 11-29 14:42:20 [__init__.py:52] Available plugins for group vllm.platform_plugins:
INFO 11-29 14:42:20 [__init__.py:54] - ascend -> vllm_ascend:register
INFO 11-29 14:42:20 [__init__.py:57] All plugins in this group will be loaded. Set `VLLM_PLUGINS` to control which plugins to load.
INFO 11-29 14:42:20 [__init__.py:52] Available plugins for group vllm.platform_plugins:
INFO 11-29 14:42:20 [__init__.py:54] - ascend -> vllm_ascend:register
INFO 11-29 14:42:20 [__init__.py:57] All plugins in this group will be loaded. Set `VLLM_PLUGINS` to control which plugins to load.
INFO 11-29 14:42:20 [__init__.py:52] Available plugins for group vllm.platform_plugins:
INFO 11-29 14:42:20 [__init__.py:54] - ascend -> vllm_ascend:register
INFO 11-29 14:42:20 [__init__.py:57] All plugins in this group will be loaded. Set `VLLM_PLUGINS` to control which plugins to load.
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
INFO 11-29 14:42:20 [__init__.py:272] Platform plugin ascend is activated
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:13: FutureWarning: triton.language.extra.cann.extension.atan2 is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.atan2 instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.atan2")
INFO 11-29 14:42:20 [__init__.py:272] Platform plugin ascend is activated
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:35: FutureWarning: triton.language.extra.cann.extension.isfinited is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.isfinited instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.isfinited")
/usr/local/python3.11.10/lib/python3.11/site-packages/triton/language/extra/cann/extension/math_ops.py:49: FutureWarning: triton.language.extra.cann.extension.finitef is deprecated and will be removed in the next release; use triton.language.extra.cann.libdevice.finitef instead.
  @_deprecated(replacement="triton.language.extra.cann.libdevice.finitef")
INFO 11-29 14:42:20 [__init__.py:272] Platform plugin ascend is activated
INFO 11-29 14:42:20 [__init__.py:272] Platform plugin ascend is activated
INFO 11-29 14:42:20 [platform.py:74] Breakable CUDAGraph on Ascend is opt-in; using VLLM_USE_BREAKABLE_CUDAGRAPH=0.
INFO 11-29 14:42:20 [platform.py:74] Breakable CUDAGraph on Ascend is opt-in; using VLLM_USE_BREAKABLE_CUDAGRAPH=0.
INFO 11-29 14:42:20 [platform.py:74] Breakable CUDAGraph on Ascend is opt-in; using VLLM_USE_BREAKABLE_CUDAGRAPH=0.
INFO 11-29 14:42:20 [platform.py:74] Breakable CUDAGraph on Ascend is opt-in; using VLLM_USE_BREAKABLE_CUDAGRAPH=0.
WARNING 11-29 14:42:26 [indexer_topk.py:29] Failed to import the DeepSelect extension (vllm._deepselect_C): No module named 'vllm._deepselect_C'
WARNING 11-29 14:42:26 [indexer_topk.py:29] Failed to import the DeepSelect extension (vllm._deepselect_C): No module named 'vllm._deepselect_C'
WARNING 11-29 14:42:26 [indexer_topk.py:29] Failed to import the DeepSelect extension (vllm._deepselect_C): No module named 'vllm._deepselect_C'
WARNING 11-29 14:42:26 [indexer_topk.py:29] Failed to import the DeepSelect extension (vllm._deepselect_C): No module named 'vllm._deepselect_C'
INFO 11-29 14:42:26 [patch_indexer_kv_dtype.py:102] Patched AttentionConfig.indexer_kv_dtype to accept 'int8' (DeepSeek V4 Ascend indexer K cache dtype).
INFO 11-29 14:42:26 [patch_kv_cache_dtype.py:117] Patched CacheConfig.cache_dtype to accept 'int8' and 'mxfp8' (Ascend KV cache dtypes).
INFO 11-29 14:42:26 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
INFO 11-29 14:42:26 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
INFO 11-29 14:42:26 [patch_indexer_kv_dtype.py:102] Patched AttentionConfig.indexer_kv_dtype to accept 'int8' (DeepSeek V4 Ascend indexer K cache dtype).
INFO 11-29 14:42:26 [patch_kv_cache_dtype.py:117] Patched CacheConfig.cache_dtype to accept 'int8' and 'mxfp8' (Ascend KV cache dtypes).
INFO 11-29 14:42:26 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
INFO 11-29 14:42:26 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
INFO 11-29 14:42:26 [patch_indexer_kv_dtype.py:102] Patched AttentionConfig.indexer_kv_dtype to accept 'int8' (DeepSeek V4 Ascend indexer K cache dtype).
INFO 11-29 14:42:26 [patch_kv_cache_dtype.py:117] Patched CacheConfig.cache_dtype to accept 'int8' and 'mxfp8' (Ascend KV cache dtypes).
INFO 11-29 14:42:26 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
INFO 11-29 14:42:26 [patch_indexer_kv_dtype.py:102] Patched AttentionConfig.indexer_kv_dtype to accept 'int8' (DeepSeek V4 Ascend indexer K cache dtype).
INFO 11-29 14:42:26 [patch_kv_cache_dtype.py:117] Patched CacheConfig.cache_dtype to accept 'int8' and 'mxfp8' (Ascend KV cache dtypes).
INFO 11-29 14:42:26 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
INFO 11-29 14:42:26 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
INFO 11-29 14:42:26 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
[W1129 14:42:27.275963440 OptionRegister.cpp:95] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
[W1129 14:42:27.351029570 OptionRegister.cpp:95] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
[W1129 14:42:27.437853380 OptionRegister.cpp:95] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
[W1129 14:42:27.472278370 OptionRegister.cpp:95] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
WARNING 11-29 14:42:28 [patch_triton.py:332] NPU Triton causal_conv1d_update is unavailable (cannot import name 'causal_conv1d_update_npu' from 'vllm_ascend.ops.triton.mamba.causal_conv1d' (/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/triton/mamba/causal_conv1d.py)); falling back to the PyTorch implementation, which syncs per request and therefore stalls ACL graph capture at decode-FULL.
WARNING 11-29 14:42:28 [patch_triton.py:332] NPU Triton causal_conv1d_update is unavailable (cannot import name 'causal_conv1d_update_npu' from 'vllm_ascend.ops.triton.mamba.causal_conv1d' (/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/triton/mamba/causal_conv1d.py)); falling back to the PyTorch implementation, which syncs per request and therefore stalls ACL graph capture at decode-FULL.
WARNING 11-29 14:42:28 [patch_triton.py:332] NPU Triton causal_conv1d_update is unavailable (cannot import name 'causal_conv1d_update_npu' from 'vllm_ascend.ops.triton.mamba.causal_conv1d' (/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/triton/mamba/causal_conv1d.py)); falling back to the PyTorch implementation, which syncs per request and therefore stalls ACL graph capture at decode-FULL.
INFO 11-29 14:42:28 [ascend_config.py:332] Dynamic EPLB is False
INFO 11-29 14:42:28 [ascend_config.py:333] The number of redundant experts is 0
INFO 11-29 14:42:28 [ascend_config.py:773] FlashComm1 is disabled. Using flashinfer_all2allv as the all2all backend.
WARNING 11-29 14:42:28 [patch_triton.py:332] NPU Triton causal_conv1d_update is unavailable (cannot import name 'causal_conv1d_update_npu' from 'vllm_ascend.ops.triton.mamba.causal_conv1d' (/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/triton/mamba/causal_conv1d.py)); falling back to the PyTorch implementation, which syncs per request and therefore stalls ACL graph capture at decode-FULL.
INFO 11-29 14:42:28 [ascend_config.py:332] Dynamic EPLB is False
INFO 11-29 14:42:28 [ascend_config.py:333] The number of redundant experts is 0
INFO 11-29 14:42:28 [ascend_config.py:773] FlashComm1 is disabled. Using flashinfer_all2allv as the all2all backend.
INFO 11-29 14:42:28 [ascend_config.py:332] Dynamic EPLB is False
INFO 11-29 14:42:28 [ascend_config.py:333] The number of redundant experts is 0
INFO 11-29 14:42:28 [ascend_config.py:773] FlashComm1 is disabled. Using flashinfer_all2allv as the all2all backend.
INFO 11-29 14:42:28 [ascend_config.py:332] Dynamic EPLB is False
INFO 11-29 14:42:28 [ascend_config.py:333] The number of redundant experts is 0
INFO 11-29 14:42:28 [ascend_config.py:773] FlashComm1 is disabled. Using flashinfer_all2allv as the all2all backend.
(Worker pid=179455) INFO 11-29 14:42:30 [parallel_state.py:1827] world_size=4 rank=0 local_rank=0 distributed_init_method=file:///tmp/vllm_dist_381460d9b7a94631b2f4f2c1b6693e7f backend=hccl
(Worker pid=179458) INFO 11-29 14:42:30 [parallel_state.py:1827] world_size=4 rank=3 local_rank=3 distributed_init_method=file:///tmp/vllm_dist_381460d9b7a94631b2f4f2c1b6693e7f backend=hccl
(Worker pid=179456) INFO 11-29 14:42:30 [parallel_state.py:1827] world_size=4 rank=1 local_rank=1 distributed_init_method=file:///tmp/vllm_dist_381460d9b7a94631b2f4f2c1b6693e7f backend=hccl
(Worker pid=179457) INFO 11-29 14:42:30 [parallel_state.py:1827] world_size=4 rank=2 local_rank=2 distributed_init_method=file:///tmp/vllm_dist_381460d9b7a94631b2f4f2c1b6693e7f backend=hccl
[Gloo] Rank 0 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 1 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 2 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 3 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 0 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 1 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 3 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 2 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 1 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 0 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
(Worker pid=179455) INFO 11-29 14:42:31 [parallel_state.py:2267] rank 0 in world size 4 is assigned as DP rank 0, PP rank 0, PCP rank 0, TP rank 0, ETP rank 0, EP rank 0, EPLB rank N/A
[Gloo] Rank 3 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 2 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 3 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
(Worker pid=179458) WARNING 11-29 14:42:31 [worker.py:511] npu model runner v2 is in developing, some features doesn't work for now.
[Gloo] Rank 1 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 2 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 0 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
(Worker pid=179456) WARNING 11-29 14:42:31 [worker.py:511] npu model runner v2 is in developing, some features doesn't work for now.
(Worker pid=179457) WARNING 11-29 14:42:31 [worker.py:511] npu model runner v2 is in developing, some features doesn't work for now.
(Worker pid=179455) WARNING 11-29 14:42:31 [worker.py:511] npu model runner v2 is in developing, some features doesn't work for now.
(Worker pid=179455) INFO 11-29 14:42:31 [utils.py:171] Wrapping torch.cuda with torch.npu.
(Worker pid=179458) INFO 11-29 14:42:31 [ascend_config.py:332] Dynamic EPLB is False
(Worker pid=179458) INFO 11-29 14:42:31 [ascend_config.py:333] The number of redundant experts is 0
(Worker pid=179456) INFO 11-29 14:42:31 [ascend_config.py:332] Dynamic EPLB is False
(Worker pid=179456) INFO 11-29 14:42:31 [ascend_config.py:333] The number of redundant experts is 0
(Worker pid=179457) INFO 11-29 14:42:31 [ascend_config.py:332] Dynamic EPLB is False
(Worker pid=179457) INFO 11-29 14:42:31 [ascend_config.py:333] The number of redundant experts is 0
(Worker pid=179455) INFO 11-29 14:42:31 [ascend_config.py:332] Dynamic EPLB is False
(Worker pid=179455) INFO 11-29 14:42:31 [ascend_config.py:333] The number of redundant experts is 0
(Worker_TP0_EP0 pid=179455) INFO 11-29 14:42:31 [model_runner.py:396] Loading model from scratch...
(Worker_TP3_EP3 pid=179458) /usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_device.py:109: UserWarning: Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:437.)
(Worker_TP3_EP3 pid=179458)   return func(*args, **kwargs)
(Worker_TP1_EP1 pid=179456) /usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_device.py:109: UserWarning: Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:437.)
(Worker_TP1_EP1 pid=179456)   return func(*args, **kwargs)
(Worker_TP2_EP2 pid=179457) /usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_device.py:109: UserWarning: Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:437.)
(Worker_TP2_EP2 pid=179457)   return func(*args, **kwargs)
(Worker_TP0_EP0 pid=179455) /usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_device.py:109: UserWarning: Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:437.)
(Worker_TP0_EP0 pid=179455)   return func(*args, **kwargs)
(Worker_TP0_EP0 pid=179455) INFO 11-29 14:42:33 [expert_map_manager.py:245] [EP Rank 0/4] Expert parallelism is enabled. Expert placement strategy: linear. Local/global number of experts: 64/256. Experts local to global index map: 0->0, 1->1, 2->2, 3->3, 4->4, 5->5, 6->6, 7->7, 8->8, 9->9, 10->10, 11->11, 12->12, 13->13, 14->14, 15->15, 16->16, 17->17, 18->18, 19->19, 20->20, 21->21, 22->22, 23->23, 24->24, 25->25, 26->26, 27->27, 28->28, 29->29, 30->30, 31->31, 32->32, 33->33, 34->34, 35->35, 36->36, 37->37, 38->38, 39->39, 40->40, 41->41, 42->42, 43->43, 44->44, 45->45, 46->46, 47->47, 48->48, 49->49, 50->50, 51->51, 52->52, 53->53, 54->54, 55->55, 56->56, 57->57, 58->58, 59->59, 60->60, 61->61, 62->62, 63->63.
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944] WorkerProc failed to start.
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944] Traceback (most recent call last):
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 911, in worker_main
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     worker = WorkerProc(*args, **kwargs)
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 680, in __init__
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.worker.load_model()
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 871, in load_model
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.model_runner.load_model()
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/model_runner.py", line 305, in load_model
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     super().load_model(load_dummy_weights, *args, **kwargs)
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/model_runner.py", line 400, in load_model
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.model = model_loader.load_model(
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                  ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/base_loader.py", line 68, in load_model
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     model = self.create_model(
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/base_loader.py", line 46, in create_model
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     model = initialize_model(
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/utils.py", line 59, in initialize_model
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     model = model_class(vllm_config=vllm_config, prefix=prefix)
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1092, in __init__
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.model = self.model_cls(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/compilation/decorators.py", line 385, in __init__
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     old_init(self, *args, **kwargs)
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 849, in __init__
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.start_layer, self.end_layer, self.layers = make_layers(
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                                                     ^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/models/utils.py", line 881, in make_layers
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     + get_offloader().wrap_modules(
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/offloader/base.py", line 119, in wrap_modules
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return list(modules_generator)
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/models/utils.py", line 882, in <genexpr>
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     layer_fn(prefix=f"{prefix}.{idx}") for idx in range(start_layer, end_layer)
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 851, in <lambda>
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     lambda prefix: DeepseekV4DecoderLayer(vllm_config, prefix, topk_indices_buffer=topk_indices_buffer),
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 725, in __init__
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.mlp = DeepseekV4MoE(
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                ^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 369, in __init__
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.experts = FusedMoEFactory(
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                    ^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_fused_moe.py", line 177, in _ascend_FusedMoE
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     runner = _original_FusedMoE(
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]              ^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/layers/fused_moe/layer.py", line 408, in FusedMoEFactory
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     runner = runner_cls(
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]              ^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/fused_moe.py", line 145, in __init__
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     setup_moe_comm_method(
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py", line 79, in setup_moe_comm_method
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     _MoECommMethods[_moe_config_key(MoECommType.MC2, moe_config)] = MC2CommImpl(moe_config)
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                                                                     ^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py", line 112, in __init__
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.token_dispatcher = self._get_token_dispatcher()
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py", line 265, in _get_token_dispatcher
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return TokenDispatcherWithMC2()
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/token_dispatcher.py", line 119, in __init__
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.moe_all_to_all_group_name = backend.get_hccl_comm_name(local_rank)
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944] RuntimeError: create_config:../torch_npu/csrc/distributed/HCCLUtils.cpp:142 HCCL function error: hcclCommInitRootInfoConfig(numRanks, &rootInfo, rank, config, &(comm->hcclComm_)), error code is 19 (call network api fail) 
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944] [ERROR] 2026-11-29-14:42:33 (PID:179457, Device:2, RankID:-1) ERR02200 DIST call hccl api failed.
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944] [PID: 179457] 2026-11-29-14:42:33.995.206 Communication_Error_Initialize_Transport(EI0009): Device 2 transport init error. Reason: The network port is down.
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944]         Solution: Use the following hccn_tool commands to check whether the port link is down. (The scope of i represents the number of NPUs of each node. 8 is used as an example.)
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 1. Check whether the optical module is in position: for i in {0..7}; do hccn_tool -i $i -optical -g; done | grep present.
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 2. Check whether the IP address is configured: for i in {0..7}; do hccn_tool -i $i -ip -g; done.
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 3. Check whether the switch is connected: for i in {0..7}; do hccn_tool -i $i -lldp -g; done.
(Worker_TP2_EP2 pid=179457) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 
(EngineCore pid=179430) INFO 11-29 14:42:34 [multiproc_executor.py:472] [shutdown] Executor: waiting for worker exit count=4
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944] WorkerProc failed to start.
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944] Traceback (most recent call last):
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 911, in worker_main
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     worker = WorkerProc(*args, **kwargs)
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 680, in __init__
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.worker.load_model()
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 871, in load_model
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.model_runner.load_model()
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/model_runner.py", line 305, in load_model
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     super().load_model(load_dummy_weights, *args, **kwargs)
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/model_runner.py", line 400, in load_model
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.model = model_loader.load_model(
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                  ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/base_loader.py", line 68, in load_model
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     model = self.create_model(
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/base_loader.py", line 46, in create_model
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     model = initialize_model(
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/utils.py", line 59, in initialize_model
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     model = model_class(vllm_config=vllm_config, prefix=prefix)
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1092, in __init__
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.model = self.model_cls(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/compilation/decorators.py", line 385, in __init__
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     old_init(self, *args, **kwargs)
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 849, in __init__
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.start_layer, self.end_layer, self.layers = make_layers(
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                                                     ^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/models/utils.py", line 881, in make_layers
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     + get_offloader().wrap_modules(
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/offloader/base.py", line 119, in wrap_modules
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return list(modules_generator)
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/models/utils.py", line 882, in <genexpr>
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     layer_fn(prefix=f"{prefix}.{idx}") for idx in range(start_layer, end_layer)
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 851, in <lambda>
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     lambda prefix: DeepseekV4DecoderLayer(vllm_config, prefix, topk_indices_buffer=topk_indices_buffer),
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 725, in __init__
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.mlp = DeepseekV4MoE(
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                ^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 369, in __init__
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.experts = FusedMoEFactory(
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                    ^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_fused_moe.py", line 177, in _ascend_FusedMoE
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     runner = _original_FusedMoE(
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]              ^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/layers/fused_moe/layer.py", line 408, in FusedMoEFactory
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     runner = runner_cls(
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]              ^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/fused_moe.py", line 145, in __init__
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     setup_moe_comm_method(
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py", line 79, in setup_moe_comm_method
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     _MoECommMethods[_moe_config_key(MoECommType.MC2, moe_config)] = MC2CommImpl(moe_config)
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                                                                     ^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py", line 112, in __init__
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.token_dispatcher = self._get_token_dispatcher()
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py", line 265, in _get_token_dispatcher
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return TokenDispatcherWithMC2()
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/token_dispatcher.py", line 119, in __init__
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.moe_all_to_all_group_name = backend.get_hccl_comm_name(local_rank)
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944] RuntimeError: create_config:../torch_npu/csrc/distributed/HCCLUtils.cpp:142 HCCL function error: hcclCommInitRootInfoConfig(numRanks, &rootInfo, rank, config, &(comm->hcclComm_)), error code is 19 (call network api fail) 
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944] [ERROR] 2026-11-29-14:42:34 (PID:179458, Device:3, RankID:-1) ERR02200 DIST call hccl api failed.
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944] [PID: 179458] 2026-11-29-14:42:34.018.002 Communication_Error_Initialize_Transport(EI0009): Device 3 transport init error. Reason: The network port is down.
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944]         Solution: Use the following hccn_tool commands to check whether the port link is down. (The scope of i represents the number of NPUs of each node. 8 is used as an example.)
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 1. Check whether the optical module is in position: for i in {0..7}; do hccn_tool -i $i -optical -g; done | grep present.
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 2. Check whether the IP address is configured: for i in {0..7}; do hccn_tool -i $i -ip -g; done.
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 3. Check whether the switch is connected: for i in {0..7}; do hccn_tool -i $i -lldp -g; done.
(Worker_TP3_EP3 pid=179458) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944] WorkerProc failed to start.
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944] Traceback (most recent call last):
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 911, in worker_main
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     worker = WorkerProc(*args, **kwargs)
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 680, in __init__
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.worker.load_model()
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 871, in load_model
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.model_runner.load_model()
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/model_runner.py", line 305, in load_model
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     super().load_model(load_dummy_weights, *args, **kwargs)
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/model_runner.py", line 400, in load_model
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.model = model_loader.load_model(
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                  ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/base_loader.py", line 68, in load_model
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     model = self.create_model(
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/base_loader.py", line 46, in create_model
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     model = initialize_model(
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/utils.py", line 59, in initialize_model
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     model = model_class(vllm_config=vllm_config, prefix=prefix)
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1092, in __init__
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.model = self.model_cls(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/compilation/decorators.py", line 385, in __init__
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     old_init(self, *args, **kwargs)
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 849, in __init__
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.start_layer, self.end_layer, self.layers = make_layers(
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                                                     ^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/models/utils.py", line 881, in make_layers
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     + get_offloader().wrap_modules(
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/offloader/base.py", line 119, in wrap_modules
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return list(modules_generator)
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/models/utils.py", line 882, in <genexpr>
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     layer_fn(prefix=f"{prefix}.{idx}") for idx in range(start_layer, end_layer)
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 851, in <lambda>
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     lambda prefix: DeepseekV4DecoderLayer(vllm_config, prefix, topk_indices_buffer=topk_indices_buffer),
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 725, in __init__
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.mlp = DeepseekV4MoE(
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                ^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 369, in __init__
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.experts = FusedMoEFactory(
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                    ^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_fused_moe.py", line 177, in _ascend_FusedMoE
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     runner = _original_FusedMoE(
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]              ^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/layers/fused_moe/layer.py", line 408, in FusedMoEFactory
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     runner = runner_cls(
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]              ^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/fused_moe.py", line 145, in __init__
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     setup_moe_comm_method(
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py", line 79, in setup_moe_comm_method
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     _MoECommMethods[_moe_config_key(MoECommType.MC2, moe_config)] = MC2CommImpl(moe_config)
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                                                                     ^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py", line 112, in __init__
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.token_dispatcher = self._get_token_dispatcher()
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py", line 265, in _get_token_dispatcher
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return TokenDispatcherWithMC2()
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/token_dispatcher.py", line 119, in __init__
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.moe_all_to_all_group_name = backend.get_hccl_comm_name(local_rank)
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944] RuntimeError: create_config:../torch_npu/csrc/distributed/HCCLUtils.cpp:142 HCCL function error: hcclCommInitRootInfoConfig(numRanks, &rootInfo, rank, config, &(comm->hcclComm_)), error code is 19 (call network api fail) 
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944] [ERROR] 2026-11-29-14:42:34 (PID:179456, Device:1, RankID:-1) ERR02200 DIST call hccl api failed.
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944] [PID: 179456] 2026-11-29-14:42:34.007.023 Communication_Error_Initialize_Transport(EI0009): Device 1 transport init error. Reason: The network port is down.
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944]         Solution: Use the following hccn_tool commands to check whether the port link is down. (The scope of i represents the number of NPUs of each node. 8 is used as an example.)
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 1. Check whether the optical module is in position: for i in {0..7}; do hccn_tool -i $i -optical -g; done | grep present.
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 2. Check whether the IP address is configured: for i in {0..7}; do hccn_tool -i $i -ip -g; done.
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 3. Check whether the switch is connected: for i in {0..7}; do hccn_tool -i $i -lldp -g; done.
(Worker_TP1_EP1 pid=179456) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944] WorkerProc failed to start.
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944] Traceback (most recent call last):
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 911, in worker_main
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     worker = WorkerProc(*args, **kwargs)
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 680, in __init__
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.worker.load_model()
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 871, in load_model
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.model_runner.load_model()
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/model_runner.py", line 305, in load_model
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     super().load_model(load_dummy_weights, *args, **kwargs)
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/model_runner.py", line 400, in load_model
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.model = model_loader.load_model(
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                  ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/base_loader.py", line 68, in load_model
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     model = self.create_model(
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/base_loader.py", line 46, in create_model
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     model = initialize_model(
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/utils.py", line 59, in initialize_model
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     model = model_class(vllm_config=vllm_config, prefix=prefix)
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1092, in __init__
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.model = self.model_cls(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/compilation/decorators.py", line 385, in __init__
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     old_init(self, *args, **kwargs)
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 849, in __init__
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.start_layer, self.end_layer, self.layers = make_layers(
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                                                     ^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/models/utils.py", line 881, in make_layers
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     + get_offloader().wrap_modules(
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/offloader/base.py", line 119, in wrap_modules
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return list(modules_generator)
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/models/utils.py", line 882, in <genexpr>
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     layer_fn(prefix=f"{prefix}.{idx}") for idx in range(start_layer, end_layer)
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 851, in <lambda>
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     lambda prefix: DeepseekV4DecoderLayer(vllm_config, prefix, topk_indices_buffer=topk_indices_buffer),
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 725, in __init__
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.mlp = DeepseekV4MoE(
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                ^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 369, in __init__
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.experts = FusedMoEFactory(
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                    ^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_fused_moe.py", line 177, in _ascend_FusedMoE
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     runner = _original_FusedMoE(
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]              ^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/layers/fused_moe/layer.py", line 408, in FusedMoEFactory
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     runner = runner_cls(
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]              ^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/fused_moe.py", line 145, in __init__
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     setup_moe_comm_method(
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py", line 79, in setup_moe_comm_method
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     _MoECommMethods[_moe_config_key(MoECommType.MC2, moe_config)] = MC2CommImpl(moe_config)
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                                                                     ^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py", line 112, in __init__
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.token_dispatcher = self._get_token_dispatcher()
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py", line 265, in _get_token_dispatcher
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     return TokenDispatcherWithMC2()
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/token_dispatcher.py", line 119, in __init__
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]     self.moe_all_to_all_group_name = backend.get_hccl_comm_name(local_rank)
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]                                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944] RuntimeError: create_config:../torch_npu/csrc/distributed/HCCLUtils.cpp:142 HCCL function error: hcclCommInitRootInfoConfig(numRanks, &rootInfo, rank, config, &(comm->hcclComm_)), error code is 19 (call network api fail) 
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944] [ERROR] 2026-11-29-14:42:34 (PID:179455, Device:0, RankID:-1) ERR02200 DIST call hccl api failed.
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944] [PID: 179455] 2026-11-29-14:42:34.011.501 Communication_Error_Initialize_Transport(EI0009): Device 0 transport init error. Reason: The network port is down.
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944]         Solution: Use the following hccn_tool commands to check whether the port link is down. (The scope of i represents the number of NPUs of each node. 8 is used as an example.)
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 1. Check whether the optical module is in position: for i in {0..7}; do hccn_tool -i $i -optical -g; done | grep present.
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 2. Check whether the IP address is configured: for i in {0..7}; do hccn_tool -i $i -ip -g; done.
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 3. Check whether the switch is connected: for i in {0..7}; do hccn_tool -i $i -lldp -g; done.
(Worker_TP0_EP0 pid=179455) ERROR 11-29 14:42:34 [multiproc_executor.py:944] 
(EngineCore pid=179430) INFO 11-29 14:42:39 [multiproc_executor.py:479] [shutdown] Executor: all workers exited gracefully
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366] EngineCore failed to start.
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366] Traceback (most recent call last):
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1328, in run_engine_core
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]     engine_core = EngineCoreProc(*args, engine_index=dp_rank, **kwargs)
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]     return func(*args, **kwargs)
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1085, in __init__
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]     super().__init__(
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_profiling_chunk.py", line 198, in _patched_engine_core_init
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]     original_init(self, *args, **kwargs)
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 134, in __init__
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]     self.model_executor = executor_class(vllm_config)
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]                           ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 116, in __init__
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]     super().__init__(vllm_config)
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]     return func(*args, **kwargs)
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/abstract.py", line 110, in __init__
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]     self._init_executor()
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 214, in _init_executor
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]     self.workers = WorkerProc.wait_for_ready(unready_workers)
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 808, in wait_for_ready
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366]     raise e from None
(EngineCore pid=179430) ERROR 11-29 14:42:39 [core.py:1366] Exception: WorkerProc initialization failed due to an exception in a background process. See stack trace for root cause.
(EngineCore pid=179430) Process EngineCore:
(EngineCore pid=179430) Traceback (most recent call last):
(EngineCore pid=179430)   File "/usr/local/python3.11.10/lib/python3.11/multiprocessing/process.py", line 314, in _bootstrap
(EngineCore pid=179430)     self.run()
(EngineCore pid=179430)   File "/usr/local/python3.11.10/lib/python3.11/multiprocessing/process.py", line 108, in run
(EngineCore pid=179430)     self._target(*self._args, **self._kwargs)
(EngineCore pid=179430)   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_engine_core.py", line 56, in _run_engine_core_patch_func
(EngineCore pid=179430)     return _OriginalRunEngineCore(*args, dp_rank=dp_rank, local_dp_rank=local_dp_rank, **kwargs)
(EngineCore pid=179430)            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=179430)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1370, in run_engine_core
(EngineCore pid=179430)     raise e
(EngineCore pid=179430)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1328, in run_engine_core
(EngineCore pid=179430)     engine_core = EngineCoreProc(*args, engine_index=dp_rank, **kwargs)
(EngineCore pid=179430)                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=179430)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=179430)     return func(*args, **kwargs)
(EngineCore pid=179430)            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=179430)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1085, in __init__
(EngineCore pid=179430)     super().__init__(
(EngineCore pid=179430)   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_profiling_chunk.py", line 198, in _patched_engine_core_init
(EngineCore pid=179430)     original_init(self, *args, **kwargs)
(EngineCore pid=179430)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 134, in __init__
(EngineCore pid=179430)     self.model_executor = executor_class(vllm_config)
(EngineCore pid=179430)                           ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=179430)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 116, in __init__
(EngineCore pid=179430)     super().__init__(vllm_config)
(EngineCore pid=179430)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=179430)     return func(*args, **kwargs)
(EngineCore pid=179430)            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=179430)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/abstract.py", line 110, in __init__
(EngineCore pid=179430)     self._init_executor()
(EngineCore pid=179430)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 214, in _init_executor
(EngineCore pid=179430)     self.workers = WorkerProc.wait_for_ready(unready_workers)
(EngineCore pid=179430)                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=179430)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 808, in wait_for_ready
(EngineCore pid=179430)     raise e from None
(EngineCore pid=179430) Exception: WorkerProc initialization failed due to an exception in a background process. See stack trace for root cause.
(APIServer pid=179080) Traceback (most recent call last):
(APIServer pid=179080)   File "<frozen runpy>", line 198, in _run_module_as_main
(APIServer pid=179080)   File "<frozen runpy>", line 88, in _run_code
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/cli/main.py", line 112, in <module>
(APIServer pid=179080)     main()
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/cli/main.py", line 106, in main
(APIServer pid=179080)     args.dispatch_function(args)
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/cli/serve.py", line 154, in cmd
(APIServer pid=179080)     uvloop.run(run_server(args))
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/uvloop/__init__.py", line 92, in run
(APIServer pid=179080)     return runner.run(wrapper())
(APIServer pid=179080)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/asyncio/runners.py", line 118, in run
(APIServer pid=179080)     return self._loop.run_until_complete(task)
(APIServer pid=179080)            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=179080)   File "uvloop/loop.pyx", line 1515, in uvloop.loop.Loop.run_until_complete
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/uvloop/__init__.py", line 48, in wrapper
(APIServer pid=179080)     return await main
(APIServer pid=179080)            ^^^^^^^^^^
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/launchers/api_server/entry.py", line 176, in run_server
(APIServer pid=179080)     await run_server_worker(listen_address, sock, args, **uvicorn_kwargs)
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/launchers/api_server/entry.py", line 190, in run_server_worker
(APIServer pid=179080)     async with build_async_engine_client(
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/contextlib.py", line 210, in __aenter__
(APIServer pid=179080)     return await anext(self.gen)
(APIServer pid=179080)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/launchers/api_server/entry.py", line 58, in build_async_engine_client
(APIServer pid=179080)     async with build_async_engine_client_from_engine_args(
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/contextlib.py", line 210, in __aenter__
(APIServer pid=179080)     return await anext(self.gen)
(APIServer pid=179080)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/launchers/api_server/entry.py", line 94, in build_async_engine_client_from_engine_args
(APIServer pid=179080)     async_llm = AsyncLLM.from_vllm_config(
(APIServer pid=179080)                 ^^^^^^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/async_llm.py", line 235, in from_vllm_config
(APIServer pid=179080)     return cls(
(APIServer pid=179080)            ^^^^
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/async_llm.py", line 169, in __init__
(APIServer pid=179080)     self.engine_core = EngineCoreClient.make_async_mp_client(
(APIServer pid=179080)                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(APIServer pid=179080)     return func(*args, **kwargs)
(APIServer pid=179080)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core_client.py", line 163, in make_async_mp_client
(APIServer pid=179080)     return AsyncMPClient(
(APIServer pid=179080)            ^^^^^^^^^^^^^^
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(APIServer pid=179080)     return func(*args, **kwargs)
(APIServer pid=179080)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core_client.py", line 1060, in __init__
(APIServer pid=179080)     super().__init__(
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core_client.py", line 656, in __init__
(APIServer pid=179080)     with launch_core_engines(
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/contextlib.py", line 144, in __exit__
(APIServer pid=179080)     next(self.gen)
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/utils.py", line 1240, in launch_core_engines
(APIServer pid=179080)     wait_for_engine_startup(
(APIServer pid=179080)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/utils.py", line 1320, in wait_for_engine_startup
(APIServer pid=179080)     raise RuntimeError(
(APIServer pid=179080) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
(APIServer pid=179080) [ERROR] 2026-11-29-14:42:40 (PID:179080, Device:-1, RankID:-1) ERR99999 UNKNOWN applicaiton exception
/usr/local/python3.11.10/lib/python3.11/multiprocessing/resource_tracker.py:254: UserWarning: resource_tracker: There appear to be 1 leaked shared_memory objects to clean up at shutdown
  warnings.warn('resource_tracker: There appear to be %d '
