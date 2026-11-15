{
  "status": "finished",
  "scope": "full",
  "label": "noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r20-o131072",
  "model": "vq2a8",
  "client_revision": "b635cd5634a6177169a175ece5cd9f781fb763d2",
  "server_revision": "f718cf92ebf0ad6ea6bb303efe17bf50cb65eaff",
  "evalscope_version": "1.12.0",
  "generation_config": {
    "temperature": 1.0,
    "max_tokens": 131072,
    "seed": 0,
    "timeout": 7200,
    "stream": false,
    "extra_body": {
      "ignore_eos": false,
      "chat_template_kwargs": {
        "thinking": false,
        "reasoning_effort": "none"
      }
    },
    "top_p": 1.0,
    "reasoning_effort": "none"
  },
  "thinking_mode": "no_thinking",
  "repeats": 8,
  "datasets": {
    "gpqa_diamond": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261115_223615-3hqteru3/reports/vq2a8/gpqa_diamond.json",
      "score": 0.7443,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 1584,
      "execution_summary": {
        "requested": 1584,
        "succeeded": 1584,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 1584,
            "succeeded": 1584,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261115_223615-3hqteru3/predictions/vq2a8/gpqa_diamond_default.jsonl",
      "records": 1584,
      "expected_records": 1584,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 1584
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 1584,
        "unknown_records": 0,
        "total": 714049
      },
      "invalid": false
    }
  },
  "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
  "model_path_source": {
    "kind": "service_models_snapshot",
    "file": "models.json",
    "scope": "Selected model entry"
  },
  "service_model": {
    "id": "vq2a8",
    "object": "model",
    "created": 1794753375,
    "owned_by": "vllm",
    "root": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "parent": null,
    "max_model_len": 262144,
    "permission": [
      {
        "id": "modelperm-a20a5c2bee318bf4",
        "object": "model_permission",
        "created": 1794753375,
        "allow_create_engine": false,
        "allow_sampling": true,
        "allow_logprobs": true,
        "allow_search_indices": false,
        "allow_view": true,
        "allow_fine_tuning": false,
        "organization": "*",
        "group": null,
        "is_blocking": false
      }
    ]
  },
  "server_revision_source": "server_startup_record",
  "server_runtime": {
    "schema_version": 2,
    "status": "preflight_passed",
    "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "quantization": "vq2a8",
    "operator": {
      "name": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz",
      "schema": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz(Tensor x, Tensor gate_weight, Tensor gate_aux, Tensor gate_norm, Tensor down_weight, Tensor down_aux, Tensor down_norm, Tensor x_scale, Tensor counts, Tensor gate_bitmap, Tensor down_bitmap, int swiglu_variant) -> (Tensor output, Tensor intermediate_scale)"
    },
    "execution": {
      "enforce_eager": false,
      "cudagraph_mode": "FULL_DECODE_ONLY",
      "capture_sizes": [
        1,
        2,
        4,
        8,
        16,
        32,
        64
      ]
    },
    "server_revision": "f718cf92ebf0ad6ea6bb303efe17bf50cb65eaff",
    "host": "127.0.0.1",
    "port": 8003,
    "serving_config": {
      "multistream_dsv4_dsa_overlap": false,
      "max_model_len": 262144,
      "max_num_seqs": 64,
      "max_num_batched_tokens": 8192,
      "enable_chunked_prefill": true,
      "enable_prefix_caching": false,
      "enable_log_stats": false,
      "enable_prompt_tokens_details": false,
      "enable_auto_tool_choice": true,
      "block_size": 128,
      "kv_cache_memory_bytes": null,
      "gpu_memory_utilization": 0.9,
      "tensor_parallel_size": 4,
      "data_parallel_size": 1,
      "expert_parallel_size": 4
    },
    "artifacts": {
      "extension": {
        "path": "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/vllm_ascend_C.cpython-311-aarch64-linux-gnu.so",
        "sha256": "f58c9a9dc8519986cf3e0c7d80f1f43a465311fcca09368d330f9443469b680b"
      },
      "opp": [],
      "scope": "registered_operator_and_visible_artifacts"
    },
    "versions": {
      "vllm": "0.30.0+empty",
      "vllm-ascend": "0.1.dev5957+g335ba184c",
      "torch": "2.10.0",
      "torch-npu": "2.10.0.post7"
    },
    "model_files_sha256": {
      "config.json": "d164072b0683f4e813e20582c82d7f7d74242bb3f919a7aa82c9ed2300b12105",
      "model.safetensors.index.json": "e911c058aee986daad999b66ac602b9eebf6267f9ca17b19c14da439095b5368"
    },
    "device_execution_verified": false
  },
  "server_runtime_source": {
    "kind": "server_startup_record",
    "file": "service-runtime.json",
    "sha256": "666fd882ba6ab46c4496cf451793d9567565297c2a1d204f1cdec11a65cd29b3",
    "models_snapshot": "models.json",
    "match": "requested and benchmark model_id == service id; root == startup model_path",
    "scope": "Startup configuration and artifact identity; not live HTTP proof of kernel execution."
  },
  "tau_bench": null
}
{
  "status": "finished",
  "scope": "full",
  "label": "noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r20-o131072",
  "model": "vq2a8",
  "client_revision": "b635cd5634a6177169a175ece5cd9f781fb763d2",
  "server_revision": "f718cf92ebf0ad6ea6bb303efe17bf50cb65eaff",
  "evalscope_version": "1.12.0",
  "generation_config": {
    "temperature": 1.0,
    "max_tokens": 131072,
    "seed": 0,
    "timeout": 7200,
    "stream": false,
    "extra_body": {
      "ignore_eos": false,
      "chat_template_kwargs": {
        "thinking": false,
        "reasoning_effort": "none"
      }
    },
    "top_p": 1.0,
    "reasoning_effort": "none"
  },
  "thinking_mode": "no_thinking",
  "repeats": 20,
  "datasets": {
    "gpqa_diamond": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261115_233022-v34olom7/reports/vq2a8/gpqa_diamond.json",
      "score": 0.7402,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 3960,
      "execution_summary": {
        "requested": 3960,
        "succeeded": 3960,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 3960,
            "succeeded": 3960,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261115_233022-v34olom7/predictions/vq2a8/gpqa_diamond_default.jsonl",
      "records": 3960,
      "expected_records": 3960,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 3960
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 3960,
        "unknown_records": 0,
        "total": 1890067
      },
      "invalid": false
    },
    "aime25": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261115_233022-v34olom7/reports/vq2a8/aime25.json",
      "score": 0.53,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 600,
      "execution_summary": {
        "requested": 600,
        "succeeded": 600,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 600,
            "succeeded": 600,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261115_233022-v34olom7/predictions/vq2a8/aime25_default.jsonl",
      "records": 600,
      "expected_records": 600,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 600
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 600,
        "unknown_records": 0,
        "total": 1833135
      },
      "invalid": false
    }
  },
  "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
  "model_path_source": {
    "kind": "service_models_snapshot",
    "file": "models.json",
    "scope": "Selected model entry"
  },
  "service_model": {
    "id": "vq2a8",
    "object": "model",
    "created": 1794756622,
    "owned_by": "vllm",
    "root": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "parent": null,
    "max_model_len": 262144,
    "permission": [
      {
        "id": "modelperm-b309e9d2d6268fe3",
        "object": "model_permission",
        "created": 1794756622,
        "allow_create_engine": false,
        "allow_sampling": true,
        "allow_logprobs": true,
        "allow_search_indices": false,
        "allow_view": true,
        "allow_fine_tuning": false,
        "organization": "*",
        "group": null,
        "is_blocking": false
      }
    ]
  },
  "server_revision_source": "server_startup_record",
  "server_runtime": {
    "schema_version": 2,
    "status": "preflight_passed",
    "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "quantization": "vq2a8",
    "operator": {
      "name": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz",
      "schema": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz(Tensor x, Tensor gate_weight, Tensor gate_aux, Tensor gate_norm, Tensor down_weight, Tensor down_aux, Tensor down_norm, Tensor x_scale, Tensor counts, Tensor gate_bitmap, Tensor down_bitmap, int swiglu_variant) -> (Tensor output, Tensor intermediate_scale)"
    },
    "execution": {
      "enforce_eager": false,
      "cudagraph_mode": "FULL_DECODE_ONLY",
      "capture_sizes": [
        1,
        2,
        4,
        8,
        16,
        32,
        64
      ]
    },
    "server_revision": "f718cf92ebf0ad6ea6bb303efe17bf50cb65eaff",
    "host": "127.0.0.1",
    "port": 8003,
    "serving_config": {
      "multistream_dsv4_dsa_overlap": false,
      "max_model_len": 262144,
      "max_num_seqs": 64,
      "max_num_batched_tokens": 8192,
      "enable_chunked_prefill": true,
      "enable_prefix_caching": false,
      "enable_log_stats": false,
      "enable_prompt_tokens_details": false,
      "enable_auto_tool_choice": true,
      "block_size": 128,
      "kv_cache_memory_bytes": null,
      "gpu_memory_utilization": 0.9,
      "tensor_parallel_size": 4,
      "data_parallel_size": 1,
      "expert_parallel_size": 4
    },
    "artifacts": {
      "extension": {
        "path": "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/vllm_ascend_C.cpython-311-aarch64-linux-gnu.so",
        "sha256": "f58c9a9dc8519986cf3e0c7d80f1f43a465311fcca09368d330f9443469b680b"
      },
      "opp": [],
      "scope": "registered_operator_and_visible_artifacts"
    },
    "versions": {
      "vllm": "0.30.0+empty",
      "vllm-ascend": "0.1.dev5957+g335ba184c",
      "torch": "2.10.0",
      "torch-npu": "2.10.0.post7"
    },
    "model_files_sha256": {
      "config.json": "d164072b0683f4e813e20582c82d7f7d74242bb3f919a7aa82c9ed2300b12105",
      "model.safetensors.index.json": "e911c058aee986daad999b66ac602b9eebf6267f9ca17b19c14da439095b5368"
    },
    "device_execution_verified": false
  },
  "server_runtime_source": {
    "kind": "server_startup_record",
    "file": "service-runtime.json",
    "sha256": "666fd882ba6ab46c4496cf451793d9567565297c2a1d204f1cdec11a65cd29b3",
    "models_snapshot": "models.json",
    "match": "requested and benchmark model_id == service id; root == startup model_path",
    "scope": "Startup configuration and artifact identity; not live HTTP proof of kernel execution."
  },
  "tau_bench": null
}
{
  "status": "finished",
  "scope": "full",
  "label": "noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r20-o131072",
  "model": "vq2a8",
  "client_revision": "0628f4d5153edcb5b971c479c52576662ef453ee",
  "server_revision": "0628f4d5153edcb5b971c479c52576662ef453ee",
  "evalscope_version": "1.12.0",
  "generation_config": {
    "temperature": 1.0,
    "max_tokens": 131072,
    "seed": 0,
    "timeout": 7200,
    "stream": false,
    "extra_body": {
      "ignore_eos": false,
      "chat_template_kwargs": {
        "thinking": false,
        "reasoning_effort": "none"
      }
    },
    "top_p": 1.0,
    "reasoning_effort": "none"
  },
  "thinking_mode": "no_thinking",
  "repeats": 10,
  "datasets": {
    "aime25": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_002547-ld1gzu9r/reports/vq2a8/aime25.json",
      "score": 0.5333,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 300,
      "execution_summary": {
        "requested": 300,
        "succeeded": 300,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 300,
            "succeeded": 300,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_002547-ld1gzu9r/predictions/vq2a8/aime25_default.jsonl",
      "records": 300,
      "expected_records": 300,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 300
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 300,
        "unknown_records": 0,
        "total": 965151
      },
      "invalid": false
    }
  },
  "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
  "model_path_source": {
    "kind": "service_models_snapshot",
    "file": "models.json",
    "scope": "Selected model entry"
  },
  "service_model": {
    "id": "vq2a8",
    "object": "model",
    "created": 1794759947,
    "owned_by": "vllm",
    "root": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "parent": null,
    "max_model_len": 262144,
    "permission": [
      {
        "id": "modelperm-86ab9b10e37db6b2",
        "object": "model_permission",
        "created": 1794759947,
        "allow_create_engine": false,
        "allow_sampling": true,
        "allow_logprobs": true,
        "allow_search_indices": false,
        "allow_view": true,
        "allow_fine_tuning": false,
        "organization": "*",
        "group": null,
        "is_blocking": false
      }
    ]
  },
  "server_revision_source": "server_startup_record",
  "server_runtime": {
    "schema_version": 2,
    "status": "preflight_passed",
    "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "quantization": "vq2a8",
    "operator": {
      "name": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz",
      "schema": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz(Tensor x, Tensor gate_weight, Tensor gate_aux, Tensor gate_norm, Tensor down_weight, Tensor down_aux, Tensor down_norm, Tensor x_scale, Tensor counts, Tensor gate_bitmap, Tensor down_bitmap, int swiglu_variant) -> (Tensor output, Tensor intermediate_scale)"
    },
    "execution": {
      "enforce_eager": false,
      "cudagraph_mode": "FULL_DECODE_ONLY",
      "capture_sizes": [
        1,
        2,
        4,
        8,
        16,
        32,
        64
      ]
    },
    "server_revision": "0628f4d5153edcb5b971c479c52576662ef453ee",
    "host": "127.0.0.1",
    "port": 8003,
    "serving_config": {
      "multistream_dsv4_dsa_overlap": false,
      "max_model_len": 262144,
      "max_num_seqs": 64,
      "max_num_batched_tokens": 8192,
      "enable_chunked_prefill": true,
      "enable_prefix_caching": false,
      "enable_log_stats": false,
      "enable_prompt_tokens_details": false,
      "enable_auto_tool_choice": true,
      "block_size": 128,
      "kv_cache_memory_bytes": null,
      "gpu_memory_utilization": 0.9,
      "tensor_parallel_size": 4,
      "data_parallel_size": 1,
      "expert_parallel_size": 4
    },
    "artifacts": {
      "extension": {
        "path": "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/vllm_ascend_C.cpython-311-aarch64-linux-gnu.so",
        "sha256": "f58c9a9dc8519986cf3e0c7d80f1f43a465311fcca09368d330f9443469b680b"
      },
      "opp": [],
      "scope": "registered_operator_and_visible_artifacts"
    },
    "versions": {
      "vllm": "0.30.0+empty",
      "vllm-ascend": "0.1.dev5957+g335ba184c",
      "torch": "2.10.0",
      "torch-npu": "2.10.0.post7"
    },
    "model_files_sha256": {
      "config.json": "d164072b0683f4e813e20582c82d7f7d74242bb3f919a7aa82c9ed2300b12105",
      "model.safetensors.index.json": "e911c058aee986daad999b66ac602b9eebf6267f9ca17b19c14da439095b5368"
    },
    "device_execution_verified": false
  },
  "server_runtime_source": {
    "kind": "server_startup_record",
    "file": "service-runtime.json",
    "sha256": "b4b8fe829f3d07e69bda64b2c19b9dc89f1d5d601d9fb2a382154c9f375b76ea",
    "models_snapshot": "models.json",
    "match": "requested and benchmark model_id == service id; root == startup model_path",
    "scope": "Startup configuration and artifact identity; not live HTTP proof of kernel execution."
  },
  "tau_bench": null
}
{
  "status": "finished",
  "scope": "full",
  "label": "noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r10-o131072",
  "model": "vq2a8",
  "client_revision": "d7a6537cbd77f2a576382121600b145a410dac17",
  "server_revision": "d7a6537cbd77f2a576382121600b145a410dac17",
  "evalscope_version": "1.12.0",
  "generation_config": {
    "temperature": 1.0,
    "max_tokens": 131072,
    "seed": 0,
    "timeout": 7200,
    "stream": false,
    "extra_body": {
      "ignore_eos": false,
      "chat_template_kwargs": {
        "thinking": false,
        "reasoning_effort": "none"
      }
    },
    "top_p": 1.0,
    "reasoning_effort": "none"
  },
  "thinking_mode": "no_thinking",
  "repeats": 10,
  "datasets": {
    "gpqa_diamond": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_005227-m2dwt2z5/reports/vq2a8/gpqa_diamond.json",
      "score": 0.752,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 1980,
      "execution_summary": {
        "requested": 1980,
        "succeeded": 1980,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 1980,
            "succeeded": 1980,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_005227-m2dwt2z5/predictions/vq2a8/gpqa_diamond_default.jsonl",
      "records": 1980,
      "expected_records": 1980,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 1980
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 1980,
        "unknown_records": 0,
        "total": 880975
      },
      "invalid": false
    },
    "aime25": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_005227-m2dwt2z5/reports/vq2a8/aime25.json",
      "score": 0.43,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 300,
      "execution_summary": {
        "requested": 300,
        "succeeded": 300,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 300,
            "succeeded": 300,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_005227-m2dwt2z5/predictions/vq2a8/aime25_default.jsonl",
      "records": 300,
      "expected_records": 300,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 300
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 300,
        "unknown_records": 0,
        "total": 944777
      },
      "invalid": false
    }
  },
  "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
  "model_path_source": {
    "kind": "service_models_snapshot",
    "file": "models.json",
    "scope": "Selected model entry"
  },
  "service_model": {
    "id": "vq2a8",
    "object": "model",
    "created": 1794761547,
    "owned_by": "vllm",
    "root": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "parent": null,
    "max_model_len": 262144,
    "permission": [
      {
        "id": "modelperm-a3548b96e9ee3be9",
        "object": "model_permission",
        "created": 1794761547,
        "allow_create_engine": false,
        "allow_sampling": true,
        "allow_logprobs": true,
        "allow_search_indices": false,
        "allow_view": true,
        "allow_fine_tuning": false,
        "organization": "*",
        "group": null,
        "is_blocking": false
      }
    ]
  },
  "server_revision_source": "server_startup_record",
  "server_runtime": {
    "schema_version": 2,
    "status": "preflight_passed",
    "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "quantization": "vq2a8",
    "operator": {
      "name": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz",
      "schema": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz(Tensor x, Tensor gate_weight, Tensor gate_aux, Tensor gate_norm, Tensor down_weight, Tensor down_aux, Tensor down_norm, Tensor x_scale, Tensor counts, Tensor gate_bitmap, Tensor down_bitmap, int swiglu_variant) -> (Tensor output, Tensor intermediate_scale)"
    },
    "execution": {
      "enforce_eager": false,
      "cudagraph_mode": "FULL_DECODE_ONLY",
      "capture_sizes": [
        1,
        2,
        4,
        8,
        16,
        32,
        64
      ]
    },
    "server_revision": "d7a6537cbd77f2a576382121600b145a410dac17",
    "host": "127.0.0.1",
    "port": 8003,
    "serving_config": {
      "multistream_dsv4_dsa_overlap": false,
      "max_model_len": 262144,
      "max_num_seqs": 64,
      "max_num_batched_tokens": 8192,
      "enable_chunked_prefill": true,
      "enable_prefix_caching": false,
      "enable_log_stats": false,
      "enable_prompt_tokens_details": false,
      "enable_auto_tool_choice": true,
      "block_size": 128,
      "kv_cache_memory_bytes": null,
      "gpu_memory_utilization": 0.9,
      "tensor_parallel_size": 4,
      "data_parallel_size": 1,
      "expert_parallel_size": 4
    },
    "artifacts": {
      "extension": {
        "path": "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/vllm_ascend_C.cpython-311-aarch64-linux-gnu.so",
        "sha256": "f58c9a9dc8519986cf3e0c7d80f1f43a465311fcca09368d330f9443469b680b"
      },
      "opp": [],
      "scope": "registered_operator_and_visible_artifacts"
    },
    "versions": {
      "vllm": "0.30.0+empty",
      "vllm-ascend": "0.1.dev5957+g335ba184c",
      "torch": "2.10.0",
      "torch-npu": "2.10.0.post7"
    },
    "model_files_sha256": {
      "config.json": "d164072b0683f4e813e20582c82d7f7d74242bb3f919a7aa82c9ed2300b12105",
      "model.safetensors.index.json": "e911c058aee986daad999b66ac602b9eebf6267f9ca17b19c14da439095b5368"
    },
    "device_execution_verified": false
  },
  "server_runtime_source": {
    "kind": "server_startup_record",
    "file": "service-runtime.json",
    "sha256": "ad4690affafd305144486c12d92f91d2ad2747e471255d4d6c359ebf1a5ec8a5",
    "models_snapshot": "models.json",
    "match": "requested and benchmark model_id == service id; root == startup model_path",
    "scope": "Startup configuration and artifact identity; not live HTTP proof of kernel execution."
  },
  "tau_bench": null
}
{
  "status": "finished",
  "scope": "full",
  "label": "noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r10-o131072",
  "model": "vq2a8",
  "client_revision": "c0ff05102a93f43b5dacbfceb3444af7dd63c4f4",
  "server_revision": "c0ff05102a93f43b5dacbfceb3444af7dd63c4f4",
  "evalscope_version": "1.12.0",
  "generation_config": {
    "temperature": 1.0,
    "max_tokens": 131072,
    "seed": 0,
    "timeout": 7200,
    "stream": false,
    "extra_body": {
      "ignore_eos": false,
      "chat_template_kwargs": {
        "thinking": false,
        "reasoning_effort": "none"
      }
    },
    "top_p": 1.0,
    "reasoning_effort": "none"
  },
  "thinking_mode": "no_thinking",
  "repeats": 10,
  "datasets": {
    "gpqa_diamond": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_024050-9nyvj4be/reports/vq2a8/gpqa_diamond.json",
      "score": 0.7293,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 1980,
      "execution_summary": {
        "requested": 1980,
        "succeeded": 1980,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 1980,
            "succeeded": 1980,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_024050-9nyvj4be/predictions/vq2a8/gpqa_diamond_default.jsonl",
      "records": 1980,
      "expected_records": 1980,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 1980
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 1980,
        "unknown_records": 0,
        "total": 889702
      },
      "invalid": false
    }
  },
  "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
  "model_path_source": {
    "kind": "service_models_snapshot",
    "file": "models.json",
    "scope": "Selected model entry"
  },
  "service_model": {
    "id": "vq2a8",
    "object": "model",
    "created": 1794768050,
    "owned_by": "vllm",
    "root": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "parent": null,
    "max_model_len": 262144,
    "permission": [
      {
        "id": "modelperm-a6fdb113899efac3",
        "object": "model_permission",
        "created": 1794768050,
        "allow_create_engine": false,
        "allow_sampling": true,
        "allow_logprobs": true,
        "allow_search_indices": false,
        "allow_view": true,
        "allow_fine_tuning": false,
        "organization": "*",
        "group": null,
        "is_blocking": false
      }
    ]
  },
  "server_revision_source": "server_startup_record",
  "server_runtime": {
    "schema_version": 2,
    "status": "preflight_passed",
    "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "quantization": "vq2a8",
    "operator": {
      "name": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz",
      "schema": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz(Tensor x, Tensor gate_weight, Tensor gate_aux, Tensor gate_norm, Tensor down_weight, Tensor down_aux, Tensor down_norm, Tensor x_scale, Tensor counts, Tensor gate_bitmap, Tensor down_bitmap, int swiglu_variant) -> (Tensor output, Tensor intermediate_scale)"
    },
    "execution": {
      "enforce_eager": false,
      "cudagraph_mode": "FULL_DECODE_ONLY",
      "capture_sizes": [
        1,
        2,
        4,
        8,
        16,
        32,
        64
      ]
    },
    "server_revision": "c0ff05102a93f43b5dacbfceb3444af7dd63c4f4",
    "host": "127.0.0.1",
    "port": 8003,
    "serving_config": {
      "multistream_dsv4_dsa_overlap": false,
      "max_model_len": 262144,
      "max_num_seqs": 64,
      "max_num_batched_tokens": 8192,
      "enable_chunked_prefill": true,
      "enable_prefix_caching": false,
      "enable_log_stats": false,
      "enable_prompt_tokens_details": false,
      "enable_auto_tool_choice": true,
      "block_size": 128,
      "kv_cache_memory_bytes": null,
      "gpu_memory_utilization": 0.9,
      "tensor_parallel_size": 4,
      "data_parallel_size": 1,
      "expert_parallel_size": 4
    },
    "artifacts": {
      "extension": {
        "path": "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/vllm_ascend_C.cpython-311-aarch64-linux-gnu.so",
        "sha256": "f58c9a9dc8519986cf3e0c7d80f1f43a465311fcca09368d330f9443469b680b"
      },
      "opp": [],
      "scope": "registered_operator_and_visible_artifacts"
    },
    "versions": {
      "vllm": "0.30.0+empty",
      "vllm-ascend": "0.1.dev5957+g335ba184c",
      "torch": "2.10.0",
      "torch-npu": "2.10.0.post7"
    },
    "model_files_sha256": {
      "config.json": "d164072b0683f4e813e20582c82d7f7d74242bb3f919a7aa82c9ed2300b12105",
      "model.safetensors.index.json": "e911c058aee986daad999b66ac602b9eebf6267f9ca17b19c14da439095b5368"
    },
    "device_execution_verified": false
  },
  "server_runtime_source": {
    "kind": "server_startup_record",
    "file": "service-runtime.json",
    "sha256": "5b42a8e3a57554cc29e66bc1a14467ac40ebcd5355746e19eda0ec6c140357f7",
    "models_snapshot": "models.json",
    "match": "requested and benchmark model_id == service id; root == startup model_path",
    "scope": "Startup configuration and artifact identity; not live HTTP proof of kernel execution."
  },
  "tau_bench": null
}
{
  "status": "finished",
  "scope": "full",
  "label": "noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r10-o131072",
  "model": "vq2a8",
  "client_revision": "c0ff05102a93f43b5dacbfceb3444af7dd63c4f4",
  "server_revision": "c0ff05102a93f43b5dacbfceb3444af7dd63c4f4",
  "evalscope_version": "1.12.0",
  "generation_config": {
    "temperature": 1.0,
    "max_tokens": 131072,
    "seed": 0,
    "timeout": 7200,
    "stream": false,
    "extra_body": {
      "ignore_eos": false,
      "chat_template_kwargs": {
        "thinking": false,
        "reasoning_effort": "none"
      }
    },
    "top_p": 1.0,
    "reasoning_effort": "none"
  },
  "thinking_mode": "no_thinking",
  "repeats": 10,
  "datasets": {
    "gpqa_diamond": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_024448-93yub4yz/reports/vq2a8/gpqa_diamond.json",
      "score": 0.7111,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 1980,
      "execution_summary": {
        "requested": 1980,
        "succeeded": 1980,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 1980,
            "succeeded": 1980,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_024448-93yub4yz/predictions/vq2a8/gpqa_diamond_default.jsonl",
      "records": 1980,
      "expected_records": 1980,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 1980
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 1980,
        "unknown_records": 0,
        "total": 893744
      },
      "invalid": false
    }
  },
  "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
  "model_path_source": {
    "kind": "service_models_snapshot",
    "file": "models.json",
    "scope": "Selected model entry"
  },
  "service_model": {
    "id": "vq2a8",
    "object": "model",
    "created": 1794768288,
    "owned_by": "vllm",
    "root": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "parent": null,
    "max_model_len": 262144,
    "permission": [
      {
        "id": "modelperm-98aae370981b39b0",
        "object": "model_permission",
        "created": 1794768288,
        "allow_create_engine": false,
        "allow_sampling": true,
        "allow_logprobs": true,
        "allow_search_indices": false,
        "allow_view": true,
        "allow_fine_tuning": false,
        "organization": "*",
        "group": null,
        "is_blocking": false
      }
    ]
  },
  "server_revision_source": "server_startup_record",
  "server_runtime": {
    "schema_version": 2,
    "status": "preflight_passed",
    "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "quantization": "vq2a8",
    "operator": {
      "name": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz",
      "schema": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz(Tensor x, Tensor gate_weight, Tensor gate_aux, Tensor gate_norm, Tensor down_weight, Tensor down_aux, Tensor down_norm, Tensor x_scale, Tensor counts, Tensor gate_bitmap, Tensor down_bitmap, int swiglu_variant) -> (Tensor output, Tensor intermediate_scale)"
    },
    "execution": {
      "enforce_eager": false,
      "cudagraph_mode": "FULL_DECODE_ONLY",
      "capture_sizes": [
        1,
        2,
        4,
        8,
        16,
        32,
        64
      ]
    },
    "server_revision": "c0ff05102a93f43b5dacbfceb3444af7dd63c4f4",
    "host": "127.0.0.1",
    "port": 8002,
    "serving_config": {
      "multistream_dsv4_dsa_overlap": false,
      "max_model_len": 262144,
      "max_num_seqs": 64,
      "max_num_batched_tokens": 8192,
      "enable_chunked_prefill": true,
      "enable_prefix_caching": false,
      "enable_log_stats": false,
      "enable_prompt_tokens_details": false,
      "enable_auto_tool_choice": true,
      "block_size": 128,
      "kv_cache_memory_bytes": null,
      "gpu_memory_utilization": 0.9,
      "tensor_parallel_size": 4,
      "data_parallel_size": 1,
      "expert_parallel_size": 4
    },
    "artifacts": {
      "extension": {
        "path": "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/vllm_ascend_C.cpython-311-aarch64-linux-gnu.so",
        "sha256": "f58c9a9dc8519986cf3e0c7d80f1f43a465311fcca09368d330f9443469b680b"
      },
      "opp": [],
      "scope": "registered_operator_and_visible_artifacts"
    },
    "versions": {
      "vllm": "0.30.0+empty",
      "vllm-ascend": "0.1.dev5957+g335ba184c",
      "torch": "2.10.0",
      "torch-npu": "2.10.0.post7"
    },
    "model_files_sha256": {
      "config.json": "d164072b0683f4e813e20582c82d7f7d74242bb3f919a7aa82c9ed2300b12105",
      "model.safetensors.index.json": "e911c058aee986daad999b66ac602b9eebf6267f9ca17b19c14da439095b5368"
    },
    "device_execution_verified": false
  },
  "server_runtime_source": {
    "kind": "server_startup_record",
    "file": "service-runtime.json",
    "sha256": "5e75030a1dd3a4c54dd73d64dea852a6a07608816bd14434e0ad2f11d6060f3a",
    "models_snapshot": "models.json",
    "match": "requested and benchmark model_id == service id; root == startup model_path",
    "scope": "Startup configuration and artifact identity; not live HTTP proof of kernel execution."
  },
  "tau_bench": null
}
{
  "status": "finished",
  "scope": "full",
  "label": "noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r10-o131072",
  "model": "vq2a8",
  "client_revision": "c0ff05102a93f43b5dacbfceb3444af7dd63c4f4",
  "server_revision": "c0ff05102a93f43b5dacbfceb3444af7dd63c4f4",
  "evalscope_version": "1.12.0",
  "generation_config": {
    "temperature": 1.0,
    "max_tokens": 131072,
    "seed": 0,
    "timeout": 7200,
    "stream": false,
    "extra_body": {
      "ignore_eos": false,
      "chat_template_kwargs": {
        "thinking": false,
        "reasoning_effort": "none"
      }
    },
    "top_p": 1.0,
    "reasoning_effort": "none"
  },
  "thinking_mode": "no_thinking",
  "repeats": 10,
  "datasets": {
    "aime25": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_025729-ubi74yvj/reports/vq2a8/aime25.json",
      "score": 0.5033,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 300,
      "execution_summary": {
        "requested": 300,
        "succeeded": 300,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 300,
            "succeeded": 300,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_025729-ubi74yvj/predictions/vq2a8/aime25_default.jsonl",
      "records": 300,
      "expected_records": 300,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 300
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 300,
        "unknown_records": 0,
        "total": 918075
      },
      "invalid": false
    }
  },
  "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
  "model_path_source": {
    "kind": "service_models_snapshot",
    "file": "models.json",
    "scope": "Selected model entry"
  },
  "service_model": {
    "id": "vq2a8",
    "object": "model",
    "created": 1794769049,
    "owned_by": "vllm",
    "root": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "parent": null,
    "max_model_len": 262144,
    "permission": [
      {
        "id": "modelperm-8fee1ac9447dd0b9",
        "object": "model_permission",
        "created": 1794769049,
        "allow_create_engine": false,
        "allow_sampling": true,
        "allow_logprobs": true,
        "allow_search_indices": false,
        "allow_view": true,
        "allow_fine_tuning": false,
        "organization": "*",
        "group": null,
        "is_blocking": false
      }
    ]
  },
  "server_revision_source": "server_startup_record",
  "server_runtime": {
    "schema_version": 2,
    "status": "preflight_passed",
    "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "quantization": "vq2a8",
    "operator": {
      "name": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz",
      "schema": "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz(Tensor x, Tensor gate_weight, Tensor gate_aux, Tensor gate_norm, Tensor down_weight, Tensor down_aux, Tensor down_norm, Tensor x_scale, Tensor counts, Tensor gate_bitmap, Tensor down_bitmap, int swiglu_variant) -> (Tensor output, Tensor intermediate_scale)"
    },
    "execution": {
      "enforce_eager": false,
      "cudagraph_mode": "FULL_DECODE_ONLY",
      "capture_sizes": [
        1,
        2,
        4,
        8,
        16,
        32,
        64
      ]
    },
    "server_revision": "c0ff05102a93f43b5dacbfceb3444af7dd63c4f4",
    "host": "127.0.0.1",
    "port": 8003,
    "serving_config": {
      "multistream_dsv4_dsa_overlap": false,
      "max_model_len": 262144,
      "max_num_seqs": 64,
      "max_num_batched_tokens": 8192,
      "enable_chunked_prefill": true,
      "enable_prefix_caching": false,
      "enable_log_stats": false,
      "enable_prompt_tokens_details": false,
      "enable_auto_tool_choice": true,
      "block_size": 128,
      "kv_cache_memory_bytes": null,
      "gpu_memory_utilization": 0.9,
      "tensor_parallel_size": 4,
      "data_parallel_size": 1,
      "expert_parallel_size": 4
    },
    "artifacts": {
      "extension": {
        "path": "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/vllm_ascend_C.cpython-311-aarch64-linux-gnu.so",
        "sha256": "f58c9a9dc8519986cf3e0c7d80f1f43a465311fcca09368d330f9443469b680b"
      },
      "opp": [],
      "scope": "registered_operator_and_visible_artifacts"
    },
    "versions": {
      "vllm": "0.30.0+empty",
      "vllm-ascend": "0.1.dev5957+g335ba184c",
      "torch": "2.10.0",
      "torch-npu": "2.10.0.post7"
    },
    "model_files_sha256": {
      "config.json": "d164072b0683f4e813e20582c82d7f7d74242bb3f919a7aa82c9ed2300b12105",
      "model.safetensors.index.json": "e911c058aee986daad999b66ac602b9eebf6267f9ca17b19c14da439095b5368"
    },
    "device_execution_verified": false
  },
  "server_runtime_source": {
    "kind": "server_startup_record",
    "file": "service-runtime.json",
    "sha256": "5b42a8e3a57554cc29e66bc1a14467ac40ebcd5355746e19eda0ec6c140357f7",
    "models_snapshot": "models.json",
    "match": "requested and benchmark model_id == service id; root == startup model_path",
    "scope": "Startup configuration and artifact identity; not live HTTP proof of kernel execution."
  },
  "tau_bench": null
}
{
  "status": "finished",
  "scope": "full",
  "label": "official-0731-mrv2-tp4-dp1-ep4-b64-c64-compile0-no-thinking-t1-r10-o131072",
  "model": "baseline",
  "client_revision": "c0ff05102a93f43b5dacbfceb3444af7dd63c4f4",
  "server_revision": null,
  "evalscope_version": "1.12.0",
  "generation_config": {
    "temperature": 1.0,
    "max_tokens": 131072,
    "seed": 0,
    "timeout": 7200,
    "stream": false,
    "extra_body": {
      "ignore_eos": false,
      "chat_template_kwargs": {
        "thinking": false,
        "reasoning_effort": "none"
      }
    },
    "top_p": 1.0,
    "reasoning_effort": "none"
  },
  "thinking_mode": "no_thinking",
  "repeats": 10,
  "datasets": {
    "gpqa_diamond": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_015126-7f4dxd03/reports/baseline/gpqa_diamond.json",
      "score": 0.7399,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 1980,
      "execution_summary": {
        "requested": 1980,
        "succeeded": 1980,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 1980,
            "succeeded": 1980,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_015126-7f4dxd03/predictions/baseline/gpqa_diamond_default.jsonl",
      "records": 1980,
      "expected_records": 1980,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 1980
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 1980,
        "unknown_records": 0,
        "total": 788368
      },
      "invalid": false
    },
    "aime25": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_015126-7f4dxd03/reports/baseline/aime25.json",
      "score": 0.4467,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 300,
      "execution_summary": {
        "requested": 300,
        "succeeded": 300,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 300,
            "succeeded": 300,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_015126-7f4dxd03/predictions/baseline/aime25_default.jsonl",
      "records": 300,
      "expected_records": 300,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 300
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 300,
        "unknown_records": 0,
        "total": 883174
      },
      "invalid": false
    }
  },
  "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731",
  "model_path_source": {
    "kind": "service_models_snapshot",
    "file": "models.json",
    "scope": "Selected model entry"
  },
  "service_model": {
    "id": "baseline",
    "object": "model",
    "created": 1794765086,
    "owned_by": "vllm",
    "root": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731",
    "parent": null,
    "max_model_len": 262144,
    "permission": [
      {
        "id": "modelperm-a3b398393696f6ba",
        "object": "model_permission",
        "created": 1794765086,
        "allow_create_engine": false,
        "allow_sampling": true,
        "allow_logprobs": true,
        "allow_search_indices": false,
        "allow_view": true,
        "allow_fine_tuning": false,
        "organization": "*",
        "group": null,
        "is_blocking": false
      }
    ]
  },
  "server_revision_source": null,
  "server_runtime": null,
  "server_runtime_source": null,
  "tau_bench": null
}
{
  "status": "finished",
  "scope": "full",
  "label": "official-0731-mrv2-tp4-dp1-ep4-b64-c64-compile0-no-thinking-t1-r10-o131072",
  "model": "baseline",
  "client_revision": "c0ff05102a93f43b5dacbfceb3444af7dd63c4f4",
  "server_revision": null,
  "evalscope_version": "1.12.0",
  "generation_config": {
    "temperature": 1.0,
    "max_tokens": 131072,
    "seed": 0,
    "timeout": 7200,
    "stream": false,
    "extra_body": {
      "ignore_eos": false,
      "chat_template_kwargs": {
        "thinking": false,
        "reasoning_effort": "none"
      }
    },
    "top_p": 1.0,
    "reasoning_effort": "none"
  },
  "thinking_mode": "no_thinking",
  "repeats": 10,
  "datasets": {
    "aime25": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_015722-wpl8uoe7/reports/baseline/aime25.json",
      "score": 0.57,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 300,
      "execution_summary": {
        "requested": 300,
        "succeeded": 300,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 300,
            "succeeded": 300,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_015722-wpl8uoe7/predictions/baseline/aime25_default.jsonl",
      "records": 300,
      "expected_records": 300,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 300
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 300,
        "unknown_records": 0,
        "total": 748579
      },
      "invalid": false
    }
  },
  "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731",
  "model_path_source": {
    "kind": "service_models_snapshot",
    "file": "models.json",
    "scope": "Selected model entry"
  },
  "service_model": {
    "id": "baseline",
    "object": "model",
    "created": 1794765442,
    "owned_by": "vllm",
    "root": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731",
    "parent": null,
    "max_model_len": 262144,
    "permission": [
      {
        "id": "modelperm-b54af57434c268b7",
        "object": "model_permission",
        "created": 1794765442,
        "allow_create_engine": false,
        "allow_sampling": true,
        "allow_logprobs": true,
        "allow_search_indices": false,
        "allow_view": true,
        "allow_fine_tuning": false,
        "organization": "*",
        "group": null,
        "is_blocking": false
      }
    ]
  },
  "server_revision_source": null,
  "server_runtime": null,
  "server_runtime_source": null,
  "tau_bench": null
}
{
  "status": "finished",
  "scope": "full",
  "label": "official-0731-mrv2-tp4-dp1-ep4-b64-c64-compile0-no-thinking-t1-r10-o131072",
  "model": "baseline",
  "client_revision": "c0ff05102a93f43b5dacbfceb3444af7dd63c4f4",
  "server_revision": null,
  "evalscope_version": "1.12.0",
  "generation_config": {
    "temperature": 1.0,
    "max_tokens": 131072,
    "seed": 0,
    "timeout": 7200,
    "stream": false,
    "extra_body": {
      "ignore_eos": false,
      "chat_template_kwargs": {
        "thinking": false,
        "reasoning_effort": "none"
      }
    },
    "top_p": 1.0,
    "reasoning_effort": "none"
  },
  "thinking_mode": "no_thinking",
  "repeats": 10,
  "datasets": {
    "gpqa_diamond": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_021718-wxywgsbp/reports/baseline/gpqa_diamond.json",
      "score": 0.7475,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 1980,
      "execution_summary": {
        "requested": 1980,
        "succeeded": 1980,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 1980,
            "succeeded": 1980,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_021718-wxywgsbp/predictions/baseline/gpqa_diamond_default.jsonl",
      "records": 1980,
      "expected_records": 1980,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 1980
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 1980,
        "unknown_records": 0,
        "total": 795483
      },
      "invalid": false
    },
    "aime25": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_021718-wxywgsbp/reports/baseline/aime25.json",
      "score": 0.52,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 300,
      "execution_summary": {
        "requested": 300,
        "succeeded": 300,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 300,
            "succeeded": 300,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_021718-wxywgsbp/predictions/baseline/aime25_default.jsonl",
      "records": 300,
      "expected_records": 300,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 300
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 300,
        "unknown_records": 0,
        "total": 738335
      },
      "invalid": false
    }
  },
  "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731",
  "model_path_source": {
    "kind": "service_models_snapshot",
    "file": "models.json",
    "scope": "Selected model entry"
  },
  "service_model": {
    "id": "baseline",
    "object": "model",
    "created": 1794766638,
    "owned_by": "vllm",
    "root": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731",
    "parent": null,
    "max_model_len": 262144,
    "permission": [
      {
        "id": "modelperm-9e843406760b0503",
        "object": "model_permission",
        "created": 1794766638,
        "allow_create_engine": false,
        "allow_sampling": true,
        "allow_logprobs": true,
        "allow_search_indices": false,
        "allow_view": true,
        "allow_fine_tuning": false,
        "organization": "*",
        "group": null,
        "is_blocking": false
      }
    ]
  },
  "server_revision_source": null,
  "server_runtime": null,
  "server_runtime_source": null,
  "tau_bench": null
}
{
  "status": "finished",
  "scope": "full",
  "label": "official-0731-mrv2-tp4-dp1-ep4-b64-c64-compile0-no-thinking-t1-r10-o131072",
  "model": "baseline",
  "client_revision": "c0ff05102a93f43b5dacbfceb3444af7dd63c4f4",
  "server_revision": null,
  "evalscope_version": "1.12.0",
  "generation_config": {
    "temperature": 1.0,
    "max_tokens": 131072,
    "seed": 0,
    "timeout": 7200,
    "stream": false,
    "extra_body": {
      "ignore_eos": false,
      "chat_template_kwargs": {
        "thinking": false,
        "reasoning_effort": "none"
      }
    },
    "top_p": 1.0,
    "reasoning_effort": "none"
  },
  "thinking_mode": "no_thinking",
  "repeats": 10,
  "datasets": {
    "aime25": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_022347-y_f71z1z/reports/baseline/aime25.json",
      "score": 0.5533,
      "metric": "accuracy",
      "aggregation": "mean",
      "metric_identity": {
        "name": "accuracy",
        "aggregation": "mean",
        "dimensions": {}
      },
      "num": 300,
      "execution_summary": {
        "requested": 300,
        "succeeded": 300,
        "errored": 0,
        "incomplete": false,
        "subsets": {
          "default": {
            "requested": 300,
            "succeeded": 300,
            "errored": 0
          }
        }
      },
      "report_count_mismatch": false,
      "report_invalid": false,
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_022347-y_f71z1z/predictions/baseline/aime25_default.jsonl",
      "records": 300,
      "expected_records": 300,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "stop": 300
      },
      "max_tokens": 0,
      "empty_final_content": 0,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 300,
        "unknown_records": 0,
        "total": 735109
      },
      "invalid": false
    }
  },
  "model_path": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731",
  "model_path_source": {
    "kind": "service_models_snapshot",
    "file": "models.json",
    "scope": "Selected model entry"
  },
  "service_model": {
    "id": "baseline",
    "object": "model",
    "created": 1794767027,
    "owned_by": "vllm",
    "root": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731",
    "parent": null,
    "max_model_len": 262144,
    "permission": [
      {
        "id": "modelperm-bc6b7f4670899baa",
        "object": "model_permission",
        "created": 1794767027,
        "allow_create_engine": false,
        "allow_sampling": true,
        "allow_logprobs": true,
        "allow_search_indices": false,
        "allow_view": true,
        "allow_fine_tuning": false,
        "organization": "*",
        "group": null,
        "is_blocking": false
      }
    ]
  },
  "server_revision_source": null,
  "server_runtime": null,
  "server_runtime_source": null,
  "tau_bench": null
}
