to avoid fragmentation.
(Worker_TP1_EP1 pid=89266) ERROR 11-16 00:45:51 [multiproc_executor.py:1055] 
E1116 00:45:52.013879 89267 ../torch_npu/csrc/core/npu/NPUCachingAllocator.cpp:1380] NPU out of memory. Tried to allocate 18.00 MiB (NPU 2; 123.25 GiB total capacity; 112.51 GiB already allocated; 112.51 GiB current active; 80.34 MiB free; 121.01 GiB reserved in total by PyTorch).If reserved memory is >> allocated memory try setting max_split_size_mb to avoid fragmentation.
(Worker_TP2_EP2 pid=89267) 2026-11-16 00:45:52,014 - ERROR - NPUGraph: ERROR — capture failed: OutOfMemoryError: NPU out of memory. Tried to allocate 18.00 MiB (NPU 2; 123.25 GiB total capacity; 112.51 GiB already allocated; 112.51 GiB current active; 80.34 MiB free; 121.01 GiB reserved in total by PyTorch).If reserved memory is >> allocated memory try setting max_split_size_mb to avoid fragmentation., graph_id=281465051734736, stream=<torch_npu.npu.Stream device=npu:2 npu_stream=0x394bac58>, pool=((0, 1),), device=2
(Worker_TP2_EP2 pid=89267) 2026-11-16 00:45:52,014 - WARNING - NPUGRAPH DFX common causes: default stream, CPU ops, multi-device tensors, dynamic control flow on tensor values
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055] WorkerProc hit an exception.
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055] Traceback (most recent call last):
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 1047, in _execute_worker_rpc
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     output = func(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]              ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 916, in compile_or_warm_up_model
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     npugraph_memory_bytes = self.model_runner.capture_model()
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1028, in capture_model
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     self.cudagraph_manager.capture(
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/aclgraph_utils.py", line 283, in capture
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return super().capture(
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 747, in capture
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     super().capture(create_forward_fn, progress_bar_desc)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 475, in capture
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     forward_fn(CUDAGraphMode.NONE)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 736, in forward_fn
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     model_output = model(**model_inputs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                    ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/aclgraph_utils.py", line 345, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     output = self.original_model(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1140, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     hidden_states = self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/compilation/decorators.py", line 509, in __call__
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self.forward(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 971, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     hidden_states, residual = layer(
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                               ^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 787, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     hidden_states = self.self_attn(**attn_kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 681, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self.dsa_attn(positions, hidden_states, llama_4_scaling)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/dsa.py", line 165, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     torch.ops.vllm.dsa_forward(hidden_states, self.need_gather_q_kv, output, self.prefix)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/_ops.py", line 1209, in __call__
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._op(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/dsa.py", line 210, in dsa_forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     self.dsa_attn.impl.forward(self.dsa_attn.layer_name, hidden_states, kv_cache, attn_metadata, output)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py", line 1913, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     o_proj_input[:actual_tokens] = self._forward_attention(
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                                    ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py", line 2339, in _forward_attention
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     q, qr, qr_pertoken_scale = self._mla_prolog_single_stream(
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py", line 2028, in _mla_prolog_single_stream
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     kv = self.cv_wkv.matmul(hs_fp8, hs_mx_scale, bias=None if self.wkv.skip_bias_add else self.wkv.bias)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/cv_linear.py", line 193, in matmul
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return torch_npu.npu_quant_matmul(
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/_ops.py", line 1209, in __call__
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._op(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055] torch.OutOfMemoryError: NPU out of memory. Tried to allocate 18.00 MiB (NPU 0; 123.25 GiB total capacity; 112.31 GiB already allocated; 112.31 GiB current active; 64.30 MiB free; 120.77 GiB reserved in total by PyTorch).If reserved memory is >> allocated memory try setting max_split_size_mb to avoid fragmentation.
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055] Traceback (most recent call last):
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 1047, in _execute_worker_rpc
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     output = func(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]              ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 916, in compile_or_warm_up_model
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     npugraph_memory_bytes = self.model_runner.capture_model()
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1028, in capture_model
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     self.cudagraph_manager.capture(
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/aclgraph_utils.py", line 283, in capture
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return super().capture(
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 747, in capture
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     super().capture(create_forward_fn, progress_bar_desc)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 475, in capture
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     forward_fn(CUDAGraphMode.NONE)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 736, in forward_fn
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     model_output = model(**model_inputs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                    ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/aclgraph_utils.py", line 345, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     output = self.original_model(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1140, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     hidden_states = self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/compilation/decorators.py", line 509, in __call__
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self.forward(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 971, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     hidden_states, residual = layer(
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                               ^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 787, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     hidden_states = self.self_attn(**attn_kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 681, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self.dsa_attn(positions, hidden_states, llama_4_scaling)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/dsa.py", line 165, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     torch.ops.vllm.dsa_forward(hidden_states, self.need_gather_q_kv, output, self.prefix)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/_ops.py", line 1209, in __call__
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._op(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/dsa.py", line 210, in dsa_forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     self.dsa_attn.impl.forward(self.dsa_attn.layer_name, hidden_states, kv_cache, attn_metadata, output)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py", line 1913, in forward
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     o_proj_input[:actual_tokens] = self._forward_attention(
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                                    ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py", line 2339, in _forward_attention
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     q, qr, qr_pertoken_scale = self._mla_prolog_single_stream(
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py", line 2028, in _mla_prolog_single_stream
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     kv = self.cv_wkv.matmul(hs_fp8, hs_mx_scale, bias=None if self.wkv.skip_bias_add else self.wkv.bias)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/cv_linear.py", line 193, in matmul
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return torch_npu.npu_quant_matmul(
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/_ops.py", line 1209, in __call__
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._op(*args, **kwargs)
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055] torch.OutOfMemoryError: NPU out of memory. Tried to allocate 18.00 MiB (NPU 0; 123.25 GiB total capacity; 112.31 GiB already allocated; 112.31 GiB current active; 64.30 MiB free; 120.77 GiB reserved in total by PyTorch).If reserved memory is >> allocated memory try setting max_split_size_mb to avoid fragmentation.
(Worker_TP0_EP0 pid=89265) ERROR 11-16 00:45:52 [multiproc_executor.py:1055] 
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366] EngineCore failed to start.
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366] Traceback (most recent call last):
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1328, in run_engine_core
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     engine_core = EngineCoreProc(*args, engine_index=dp_rank, **kwargs)
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     return func(*args, **kwargs)
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1085, in __init__
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     super().__init__(
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_profiling_chunk.py", line 198, in _patched_engine_core_init
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     original_init(self, *args, **kwargs)
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 145, in __init__
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     kv_cache_config = self._initialize_kv_caches(vllm_config)
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     return func(*args, **kwargs)
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 356, in _initialize_kv_caches
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     self.model_executor.compile_or_warm_up_model()
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/abstract.py", line 126, in compile_or_warm_up_model
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     compilation_times: list[CompilationTimes] = self.collective_rpc(
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]                                                 ^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 448, in collective_rpc
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     return future if non_block else future.result()
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]                                     ^^^^^^^^^^^^^^^
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 99, in result
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     return super().result()
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]            ^^^^^^^^^^^^^^^^
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/concurrent/futures/_base.py", line 449, in result
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     return self.__get_result()
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]            ^^^^^^^^^^^^^^^^^^^
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/concurrent/futures/_base.py", line 401, in __get_result
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     raise self._exception
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 103, in _wait_for_response
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     response = self.aggregate(self.get_response())
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]                               ^^^^^^^^^^^^^^^^^^^
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 437, in get_response
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366]     raise RuntimeError(
(EngineCore pid=89227) ERROR 11-16 00:45:52 [core.py:1366] RuntimeError: Worker failed with error 'NPU out of memory. Tried to allocate 18.00 MiB (NPU 0; 123.25 GiB total capacity; 112.31 GiB already allocated; 112.31 GiB current active; 64.30 MiB free; 120.77 GiB reserved in total by PyTorch).If reserved memory is >> allocated memory try setting max_split_size_mb to avoid fragmentation.', please check the stack trace above for the root cause
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055] WorkerProc hit an exception.
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055] Traceback (most recent call last):
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 1047, in _execute_worker_rpc
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     output = func(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]              ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 916, in compile_or_warm_up_model
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     npugraph_memory_bytes = self.model_runner.capture_model()
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return func(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1028, in capture_model
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     self.cudagraph_manager.capture(
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/aclgraph_utils.py", line 283, in capture
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return super().capture(
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 747, in capture
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     super().capture(create_forward_fn, progress_bar_desc)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return func(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 475, in capture
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     forward_fn(CUDAGraphMode.NONE)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 736, in forward_fn
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     model_output = model(**model_inputs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                    ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/aclgraph_utils.py", line 345, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     output = self.original_model(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1140, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     hidden_states = self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/compilation/decorators.py", line 509, in __call__
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self.forward(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 971, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     hidden_states, residual = layer(
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                               ^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 787, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     hidden_states = self.self_attn(**attn_kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 681, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self.dsa_attn(positions, hidden_states, llama_4_scaling)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/dsa.py", line 165, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     torch.ops.vllm.dsa_forward(hidden_states, self.need_gather_q_kv, output, self.prefix)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/_ops.py", line 1209, in __call__
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._op(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/dsa.py", line 210, in dsa_forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     self.dsa_attn.impl.forward(self.dsa_attn.layer_name, hidden_states, kv_cache, attn_metadata, output)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py", line 1913, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     o_proj_input[:actual_tokens] = self._forward_attention(
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                                    ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py", line 2339, in _forward_attention
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     q, qr, qr_pertoken_scale = self._mla_prolog_single_stream(
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py", line 2028, in _mla_prolog_single_stream
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     kv = self.cv_wkv.matmul(hs_fp8, hs_mx_scale, bias=None if self.wkv.skip_bias_add else self.wkv.bias)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/cv_linear.py", line 193, in matmul
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return torch_npu.npu_quant_matmul(
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/_ops.py", line 1209, in __call__
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._op(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055] torch.OutOfMemoryError: NPU out of memory. Tried to allocate 18.00 MiB (NPU 2; 123.25 GiB total capacity; 112.51 GiB already allocated; 112.51 GiB current active; 80.34 MiB free; 121.01 GiB reserved in total by PyTorch).If reserved memory is >> allocated memory try setting max_split_size_mb to avoid fragmentation.
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055] Traceback (most recent call last):
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 1047, in _execute_worker_rpc
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     output = func(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]              ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 916, in compile_or_warm_up_model
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     npugraph_memory_bytes = self.model_runner.capture_model()
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return func(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/model_runner.py", line 1028, in capture_model
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     self.cudagraph_manager.capture(
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/aclgraph_utils.py", line 283, in capture
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return super().capture(
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 747, in capture
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     super().capture(create_forward_fn, progress_bar_desc)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return func(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 475, in capture
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     forward_fn(CUDAGraphMode.NONE)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/cudagraph_utils.py", line 736, in forward_fn
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     model_output = model(**model_inputs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                    ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/aclgraph_utils.py", line 345, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     output = self.original_model(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1140, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     hidden_states = self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/compilation/decorators.py", line 509, in __call__
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self.forward(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 971, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     hidden_states, residual = layer(
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                               ^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 787, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     hidden_states = self.self_attn(**attn_kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 681, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self.dsa_attn(positions, hidden_states, llama_4_scaling)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._call_impl(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return forward_call(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/dsa.py", line 165, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     torch.ops.vllm.dsa_forward(hidden_states, self.need_gather_q_kv, output, self.prefix)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/_ops.py", line 1209, in __call__
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._op(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/dsa.py", line 210, in dsa_forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     self.dsa_attn.impl.forward(self.dsa_attn.layer_name, hidden_states, kv_cache, attn_metadata, output)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py", line 1913, in forward
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     o_proj_input[:actual_tokens] = self._forward_attention(
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                                    ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py", line 2339, in _forward_attention
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     q, qr, qr_pertoken_scale = self._mla_prolog_single_stream(
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]                                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py", line 2028, in _mla_prolog_single_stream
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     kv = self.cv_wkv.matmul(hs_fp8, hs_mx_scale, bias=None if self.wkv.skip_bias_add else self.wkv.bias)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ops/cv_linear.py", line 193, in matmul
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return torch_npu.npu_quant_matmul(
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/_ops.py", line 1209, in __call__
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]     return self._op(*args, **kwargs)
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055] torch.OutOfMemoryError: NPU out of memory. Tried to allocate 18.00 MiB (NPU 2; 123.25 GiB total capacity; 112.51 GiB already allocated; 112.51 GiB current active; 80.34 MiB free; 121.01 GiB reserved in total by PyTorch).If reserved memory is >> allocated memory try setting max_split_size_mb to avoid fragmentation.
(Worker_TP2_EP2 pid=89267) ERROR 11-16 00:45:52 [multiproc_executor.py:1055] 
