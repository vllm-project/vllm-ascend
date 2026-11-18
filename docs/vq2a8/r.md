# 历次精度评测记录

按结果目录中的时间从早到晚整理，共 **13 次评测：VQ2A8 8 次、baseline 5 次**，包含 19 份数据集成绩、22704 条回答记录。
时间取自目录名，不代表评测结束时间；原始摘要未注明时区。每次完整 JSON 保留在对应的折叠区，便于核查报告路径、版本和哈希。

## 按次总览

精度统一为 `accuracy / mean`，下表显示百分比和含重复采样的记录数；`—` 表示该次摘要未包含该数据集，不是 0 分。
平均输出长度单位为 tokens/回答，按 `output_tokens.total / output_tokens.known_records` 计算并保留两位小数；本页所有已有数据集的回答长度均已知，均值包含重复采样、截断及空 final 记录。缺失数据集的长度同样记为 `—`，不记为 0。

| 次数 | 目录时间 | 模型 | 模式 | 实际 repeats | GPQA Diamond：精度 / 记录数 | GPQA 平均输出 tokens | AIME25：精度 / 记录数 | AIME25 平均输出 tokens | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [01](#run-01) | 2026-11-15 22:36:15 | VQ2A8 | no-thinking | 8 | 74.43% / 1584 | 450.79 | — | — | 标签 r20 与实际不符 |
| [02](#run-02) | 2026-11-15 23:30:22 | VQ2A8 | no-thinking | 20 | 74.02% / 3960 | 477.29 | 53.00% / 600 | 3,055.22 | — |
| [03](#run-03) | 2026-11-16 00:25:47 | VQ2A8 | no-thinking | 10 | — | — | 53.33% / 300 | 3,217.17 | 标签 r20 与实际不符 |
| [04](#run-04) | 2026-11-16 00:52:27 | VQ2A8 | no-thinking | 10 | 75.20% / 1980 | 444.94 | 43.00% / 300 | 3,149.26 | — |
| [05](#run-05) | 2026-11-16 01:51:26 | baseline | no-thinking | 10 | 73.99% / 1980 | 398.17 | 44.67% / 300 | 2,943.91 | 缺少服务端运行记录 |
| [06](#run-06) | 2026-11-16 01:57:22 | baseline | no-thinking | 10 | — | — | 57.00% / 300 | 2,495.26 | 缺少服务端运行记录 |
| [07](#run-07) | 2026-11-16 02:17:18 | baseline | no-thinking | 10 | 74.75% / 1980 | 401.76 | 52.00% / 300 | 2,461.12 | 缺少服务端运行记录 |
| [08](#run-08) | 2026-11-16 02:23:47 | baseline | no-thinking | 10 | — | — | 55.33% / 300 | 2,450.36 | 缺少服务端运行记录 |
| [09](#run-09) | 2026-11-16 02:40:50 | VQ2A8 | no-thinking | 10 | 72.93% / 1980 | 449.34 | — | — | — |
| [10](#run-10) | 2026-11-16 02:44:48 | VQ2A8 | no-thinking | 10 | 71.11% / 1980 | 451.39 | — | — | 服务端口 8002 |
| [11](#run-11) | 2026-11-16 02:57:29 | VQ2A8 | no-thinking | 10 | — | — | 50.33% / 300 | 3,060.25 | — |
| [12](#run-12) | 2026-11-16 03:15:19 | baseline | thinking-high | 10 | 89.90% / 1980 | 9,009.51 | 99.00% / 300 | 11,742.66 | GPQA 截断 3；缺少服务端运行记录 |
| [13](#run-13) | 2026-11-16 21:28:59 | VQ2A8 | thinking-high | 10 | 90.25% / 1980 | 11,366.42 | 99.33% / 300 | 17,712.30 | GPQA 截断 7；AIME25 截断 1 |

## Thinking-high 对照与输出长度

以下为第 12、13 次，均为 thinking/high、repeats=10。平均输出长度 = `output_tokens.total / output_tokens.known_records`，单位为 tokens/回答；含重复采样和截断回答，未剔除空 final。

| 模型 | 数据集 | 精度 | 回答数 | 输出 token 总数 | 平均输出长度 | max_tokens / 空 final |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | GPQA Diamond | 89.90% | 1980 | 17,838,823 | 9,009.51 | 3 / 3 |
| baseline | AIME25 | 99.00% | 300 | 3,522,797 | 11,742.66 | 0 / 0 |
| VQ2A8 | GPQA Diamond | 90.25% | 1980 | 22,505,505 | 11,366.42 | 7 / 7 |
| VQ2A8 | AIME25 | 99.33% | 300 | 5,313,690 | 17,712.30 | 1 / 1 |

| 数据集 | VQ2A8 − baseline 精度 | VQ2A8 相对 baseline 平均输出长度变化 |
| --- | --- | --- |
| GPQA Diamond | +0.35 个百分点 | +26.16% |
| AIME25 | +0.33 个百分点 | +50.84% |

合并两个数据集时按回答数加权，不能直接平均两个数据集的均值：

| 模型 | 回答数 | 输出 token 总数 | 加权平均输出长度 |
| --- | --- | --- | --- |
| baseline | 2280 | 21,361,620 | 9,369.13 |
| VQ2A8 | 2280 | 27,819,195 | 12,201.40 |

合并后的 VQ2A8 平均输出长度比 baseline 高 **30.23%**。长度仅指摘要 usage 记录的输出 token 数，不是字符数，也不能直接当作最终答案长度；这两次所有回答的输出长度均已知。摘要没有逐条长度或 reasoning/final 分项，因此不能据此计算 P50/P99、长度分布或拆分思考与最终正文。

上述精度差按报告中已舍入的分数计算，仅描述这两次观测，不表示统计显著优势。两次客户端提交不同，baseline 又缺少服务端提交和启动配置，不能认定其与 VQ2A8 的全部运行条件已严格对齐；thinking 与 no-thinking 也应分开比较。

## 共同参数与记录边界

| 项目 | 摘要记录 |
| --- | --- |
| EvalScope | `1.12.0` |
| 评测范围 | `full`，每次已选数据集的全量评测；不代表每次都测两个数据集 |
| 思考模式 | 第 01～11 次：no-thinking，`thinking=false`、`reasoning_effort=none`；第 12～13 次：thinking-high，`thinking=true`、`reasoning_effort=high` |
| 采样 | `temperature=1`、`top_p=1`、`seed=0` |
| 输出与超时 | `max_tokens=131072`、`timeout=7200` 秒 |
| 响应方式 | `stream=false`、`ignore_eos=false` |
| 服务上下文 | `/v1/models` 快照均记录 `max_model_len=262144` |
| 样本数量 | GPQA Diamond 为 198 题 × repeats；AIME25 为 30 题 × repeats |

- 13 次均记录 `status=finished`；各数据集请求数、成功数、预测记录数一致，错误、重复索引及无效标记均为 0 或 false。第 01～11 次全部以 `stop` 结束，无截断或空 final。
- 第 12 次 baseline 的 GPQA 有 3 条 `max_tokens`、3 条 `empty_final_content`，AIME25 两项均为 0；第 13 次 VQ2A8 的 GPQA 两项各 7 条，AIME25 两项各 1 条。两类计数相等不证明逐条重合，不能相加成独立失败数；请求成功也不等于有最终正文。保留原报告分数和全部记录，不剔除截断回答重算。
- 第 01 次标签包含 `r20`，实际 `repeats=8`；第 03 次标签也包含 `r20`，实际 `repeats=10`。整理以结构化字段和记录数为准，原始标签保留。
- 所有标签包含 `c64`，但这些摘要没有独立的客户端 `concurrency` 字段，不能仅凭标签核实实际客户端并发。
- VQ2A8 的启动记录确认 TP4/DP1/EP4、B64、chunk 8192、block size 128、显存预算 0.9、`FULL_DECODE_ONLY` 图桶 `[1,2,4,8,16,32,64]`，关闭 prefix cache 和 DSA overlap。服务端口及提交见逐次记录。
- baseline 的 `server_revision`、`server_runtime` 和 `server_runtime_source` 均为 null。TP4/DP1/EP4、B64、compile mode 0 仅见于标签；实际显存比例和服务端提交未记录，不能用当前文档中的 0.8 或客户端提交倒填历史配置。
- VQ2A8 的 `device_execution_verified=false` 表示启动记录未提供设备执行验证；本页保留评测成绩，不据此声称已经验证在线请求使用的内核。

### 模型与制品

- VQ2A8：`/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero`。
- baseline：`/mnt/share/g00872988/DeepSeek-V4-Flash-0731`，原始 0731 checkpoint。

8 次 VQ2A8 记录中的以下版本和哈希一致；baseline 摘要未包含对应制品哈希。

| 项目 | VQ2A8 记录 |
| --- | --- |
| vllm | `0.30.0+empty` |
| vllm-ascend | `0.1.dev5957+g335ba184c` |
| torch | `2.10.0` |
| torch-npu | `2.10.0.post7` |
| config.json SHA256 | `d164072b0683f4e813e20582c82d7f7d74242bb3f919a7aa82c9ed2300b12105` |
| model.safetensors.index.json SHA256 | `e911c058aee986daad999b66ac602b9eebf6267f9ca17b19c14da439095b5368` |
| 自定义算子扩展 SHA256 | `f58c9a9dc8519986cf3e0c7d80f1f43a465311fcca09368d330f9443469b680b` |

## 逐次记录

<a id="run-01"></a>

### 第 01 次：VQ2A8，2026-11-15 22:36:15

- 运行 ID：`20261115_223615-3hqteru3`；对应整理前第 1 段 JSON。
- 结果目录：`benchmark-results/accuracy/20261115_223615-3hqteru3`。
- 重复次数：`8`；客户端提交：`b635cd563`；服务端提交：`f718cf92e`。
- 启动记录：`127.0.0.1:8003`；`gpu_memory_utilization=0.9`。
- 标签修正说明：原标签的 `r20` 不代表实际重复次数，以 `repeats=8` 为准。
- 原始标签：`noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r20-o131072`。

| 数据集 | 精度 | 成功 / 请求记录数 | 输出 token 总数 |
| --- | --- | --- | --- |
| GPQA Diamond | 74.43% | 1584 / 1584 | 714049 |

<details>
<summary>展开本次原始 JSON</summary>

```json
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
```

</details>

<a id="run-02"></a>

### 第 02 次：VQ2A8，2026-11-15 23:30:22

- 运行 ID：`20261115_233022-v34olom7`；对应整理前第 2 段 JSON。
- 结果目录：`benchmark-results/accuracy/20261115_233022-v34olom7`。
- 重复次数：`20`；客户端提交：`b635cd563`；服务端提交：`f718cf92e`。
- 启动记录：`127.0.0.1:8003`；`gpu_memory_utilization=0.9`。
- 原始标签：`noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r20-o131072`。

| 数据集 | 精度 | 成功 / 请求记录数 | 输出 token 总数 |
| --- | --- | --- | --- |
| GPQA Diamond | 74.02% | 3960 / 3960 | 1890067 |
| AIME25 | 53.00% | 600 / 600 | 1833135 |

<details>
<summary>展开本次原始 JSON</summary>

```json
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
```

</details>

<a id="run-03"></a>

### 第 03 次：VQ2A8，2026-11-16 00:25:47

- 运行 ID：`20261116_002547-ld1gzu9r`；对应整理前第 3 段 JSON。
- 结果目录：`benchmark-results/accuracy/20261116_002547-ld1gzu9r`。
- 重复次数：`10`；客户端提交：`0628f4d51`；服务端提交：`0628f4d51`。
- 启动记录：`127.0.0.1:8003`；`gpu_memory_utilization=0.9`。
- 标签修正说明：原标签的 `r20` 不代表实际重复次数，以 `repeats=10` 为准。
- 原始标签：`noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r20-o131072`。

| 数据集 | 精度 | 成功 / 请求记录数 | 输出 token 总数 |
| --- | --- | --- | --- |
| AIME25 | 53.33% | 300 / 300 | 965151 |

<details>
<summary>展开本次原始 JSON</summary>

```json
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
```

</details>

<a id="run-04"></a>

### 第 04 次：VQ2A8，2026-11-16 00:52:27

- 运行 ID：`20261116_005227-m2dwt2z5`；对应整理前第 4 段 JSON。
- 结果目录：`benchmark-results/accuracy/20261116_005227-m2dwt2z5`。
- 重复次数：`10`；客户端提交：`d7a6537cb`；服务端提交：`d7a6537cb`。
- 启动记录：`127.0.0.1:8003`；`gpu_memory_utilization=0.9`。
- 原始标签：`noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r10-o131072`。

| 数据集 | 精度 | 成功 / 请求记录数 | 输出 token 总数 |
| --- | --- | --- | --- |
| GPQA Diamond | 75.20% | 1980 / 1980 | 880975 |
| AIME25 | 43.00% | 300 / 300 | 944777 |

<details>
<summary>展开本次原始 JSON</summary>

```json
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
```

</details>

<a id="run-05"></a>

### 第 05 次：baseline，2026-11-16 01:51:26

- 运行 ID：`20261116_015126-7f4dxd03`；对应整理前第 8 段 JSON。
- 结果目录：`benchmark-results/accuracy-baseline/20261116_015126-7f4dxd03`。
- 重复次数：`10`；客户端提交：`c0ff05102`；服务端提交：未记录。
- 服务端口、显存比例及运行配置：摘要未记录。
- 原始标签：`official-0731-mrv2-tp4-dp1-ep4-b64-c64-compile0-no-thinking-t1-r10-o131072`。

| 数据集 | 精度 | 成功 / 请求记录数 | 输出 token 总数 |
| --- | --- | --- | --- |
| GPQA Diamond | 73.99% | 1980 / 1980 | 788368 |
| AIME25 | 44.67% | 300 / 300 | 883174 |

<details>
<summary>展开本次原始 JSON</summary>

```json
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
```

</details>

<a id="run-06"></a>

### 第 06 次：baseline，2026-11-16 01:57:22

- 运行 ID：`20261116_015722-wpl8uoe7`；对应整理前第 9 段 JSON。
- 结果目录：`benchmark-results/accuracy-baseline/20261116_015722-wpl8uoe7`。
- 重复次数：`10`；客户端提交：`c0ff05102`；服务端提交：未记录。
- 服务端口、显存比例及运行配置：摘要未记录。
- 原始标签：`official-0731-mrv2-tp4-dp1-ep4-b64-c64-compile0-no-thinking-t1-r10-o131072`。

| 数据集 | 精度 | 成功 / 请求记录数 | 输出 token 总数 |
| --- | --- | --- | --- |
| AIME25 | 57.00% | 300 / 300 | 748579 |

<details>
<summary>展开本次原始 JSON</summary>

```json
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
```

</details>

<a id="run-07"></a>

### 第 07 次：baseline，2026-11-16 02:17:18

- 运行 ID：`20261116_021718-wxywgsbp`；对应整理前第 10 段 JSON。
- 结果目录：`benchmark-results/accuracy-baseline/20261116_021718-wxywgsbp`。
- 重复次数：`10`；客户端提交：`c0ff05102`；服务端提交：未记录。
- 服务端口、显存比例及运行配置：摘要未记录。
- 原始标签：`official-0731-mrv2-tp4-dp1-ep4-b64-c64-compile0-no-thinking-t1-r10-o131072`。

| 数据集 | 精度 | 成功 / 请求记录数 | 输出 token 总数 |
| --- | --- | --- | --- |
| GPQA Diamond | 74.75% | 1980 / 1980 | 795483 |
| AIME25 | 52.00% | 300 / 300 | 738335 |

<details>
<summary>展开本次原始 JSON</summary>

```json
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
```

</details>

<a id="run-08"></a>

### 第 08 次：baseline，2026-11-16 02:23:47

- 运行 ID：`20261116_022347-y_f71z1z`；对应整理前第 11 段 JSON。
- 结果目录：`benchmark-results/accuracy-baseline/20261116_022347-y_f71z1z`。
- 重复次数：`10`；客户端提交：`c0ff05102`；服务端提交：未记录。
- 服务端口、显存比例及运行配置：摘要未记录。
- 原始标签：`official-0731-mrv2-tp4-dp1-ep4-b64-c64-compile0-no-thinking-t1-r10-o131072`。

| 数据集 | 精度 | 成功 / 请求记录数 | 输出 token 总数 |
| --- | --- | --- | --- |
| AIME25 | 55.33% | 300 / 300 | 735109 |

<details>
<summary>展开本次原始 JSON</summary>

```json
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
```

</details>

<a id="run-09"></a>

### 第 09 次：VQ2A8，2026-11-16 02:40:50

- 运行 ID：`20261116_024050-9nyvj4be`；对应整理前第 5 段 JSON。
- 结果目录：`benchmark-results/accuracy/20261116_024050-9nyvj4be`。
- 重复次数：`10`；客户端提交：`c0ff05102`；服务端提交：`c0ff05102`。
- 启动记录：`127.0.0.1:8003`；`gpu_memory_utilization=0.9`。
- 原始标签：`noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r10-o131072`。

| 数据集 | 精度 | 成功 / 请求记录数 | 输出 token 总数 |
| --- | --- | --- | --- |
| GPQA Diamond | 72.93% | 1980 / 1980 | 889702 |

<details>
<summary>展开本次原始 JSON</summary>

```json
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
```

</details>

<a id="run-10"></a>

### 第 10 次：VQ2A8，2026-11-16 02:44:48

- 运行 ID：`20261116_024448-93yub4yz`；对应整理前第 6 段 JSON。
- 结果目录：`benchmark-results/accuracy/20261116_024448-93yub4yz`。
- 重复次数：`10`；客户端提交：`c0ff05102`；服务端提交：`c0ff05102`。
- 启动记录：`127.0.0.1:8002`；`gpu_memory_utilization=0.9`。
- 原始标签：`noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r10-o131072`。

| 数据集 | 精度 | 成功 / 请求记录数 | 输出 token 总数 |
| --- | --- | --- | --- |
| GPQA Diamond | 71.11% | 1980 / 1980 | 893744 |

<details>
<summary>展开本次原始 JSON</summary>

```json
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
```

</details>

<a id="run-11"></a>

### 第 11 次：VQ2A8，2026-11-16 02:57:29

- 运行 ID：`20261116_025729-ubi74yvj`；对应整理前第 7 段 JSON。
- 结果目录：`benchmark-results/accuracy/20261116_025729-ubi74yvj`。
- 重复次数：`10`；客户端提交：`c0ff05102`；服务端提交：`c0ff05102`。
- 启动记录：`127.0.0.1:8003`；`gpu_memory_utilization=0.9`。
- 原始标签：`noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r10-o131072`。

| 数据集 | 精度 | 成功 / 请求记录数 | 输出 token 总数 |
| --- | --- | --- | --- |
| AIME25 | 50.33% | 300 / 300 | 918075 |

<details>
<summary>展开本次原始 JSON</summary>

```json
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
```

</details>

<a id="run-12"></a>

### 第 12 次：baseline，2026-11-16 03:15:19，thinking-high

- 运行 ID：`20261116_031519-wby1s9zj`；本次补充的 thinking-high 结果。
- 结果目录：`benchmark-results/accuracy-baseline/20261116_031519-wby1s9zj`。
- 重复次数：`10`；客户端提交：`c0ff05102`；服务端提交：未记录（`null`）。
- 思考模式：`thinking=true`、`reasoning_effort=high`；`temperature=1`、`top_p=1`、`seed=0`、`max_tokens=131072`。
- 缺少服务端启动记录，不能从标签或客户端提交倒填服务端配置。
- 原始标签：`official-0731-mrv2-tp4-dp1-ep4-b64-c64-compile0-thinking-high-t1-r10-o131072`。

| 数据集 | 精度 | 成功 / 请求记录数 | 输出 token 总数 | 平均输出 tokens/回答 | max_tokens / 空 final |
| --- | --- | --- | --- | --- | --- |
| GPQA Diamond | 89.90% | 1980 / 1980 | 17838823 | 9,009.51 | 3 / 3 |
| AIME25 | 99.00% | 300 / 300 | 3522797 | 11,742.66 | 0 / 0 |

<details>
<summary>展开本次原始 JSON</summary>

```json
{
  "status": "finished",
  "scope": "full",
  "label": "official-0731-mrv2-tp4-dp1-ep4-b64-c64-compile0-thinking-high-t1-r10-o131072",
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
        "thinking": true,
        "reasoning_effort": "high"
      }
    },
    "top_p": 1.0,
    "reasoning_effort": "high"
  },
  "thinking_mode": "thinking",
  "repeats": 10,
  "datasets": {
    "gpqa_diamond": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_031519-wby1s9zj/reports/baseline/gpqa_diamond.json",
      "score": 0.899,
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
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_031519-wby1s9zj/predictions/baseline/gpqa_diamond_default.jsonl",
      "records": 1980,
      "expected_records": 1980,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "max_tokens": 3,
        "stop": 1977
      },
      "max_tokens": 3,
      "empty_final_content": 3,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 1980,
        "unknown_records": 0,
        "total": 17838823
      },
      "invalid": false
    },
    "aime25": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_031519-wby1s9zj/reports/baseline/aime25.json",
      "score": 0.99,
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
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy-baseline/20261116_031519-wby1s9zj/predictions/baseline/aime25_default.jsonl",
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
        "total": 3522797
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
    "created": 1794770119,
    "owned_by": "vllm",
    "root": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731",
    "parent": null,
    "max_model_len": 262144,
    "permission": [
      {
        "id": "modelperm-8da5351144a976af",
        "object": "model_permission",
        "created": 1794770119,
        "allow_create_engine": false,
        "allow_sampling": true,
        "allow_logprobs": true,
        "allow_search_indices": false,
        "allow_view": true,
        "allow_fine_tuning": false,
        "organization": "",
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
```

</details>

<a id="run-13"></a>

### 第 13 次：VQ2A8，2026-11-16 21:28:59，thinking-high

- 运行 ID：`20261116_212859-a0ozfo_i`；本次补充的 thinking-high 结果。
- 结果目录：`benchmark-results/accuracy/20261116_212859-a0ozfo_i`。
- 重复次数：`10`；客户端提交：`26f5439a0`；服务端提交：`26f5439a0`。
- 思考模式：`thinking=true`、`reasoning_effort=high`；`temperature=1`、`top_p=1`、`seed=0`、`max_tokens=131072`。
- 启动记录：`127.0.0.1:8003`；`gpu_memory_utilization=0.9`，KV 自动规划。
- 原始标签：`noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-thinking-high-t1-r10-o131072`。

| 数据集 | 精度 | 成功 / 请求记录数 | 输出 token 总数 | 平均输出 tokens/回答 | max_tokens / 空 final |
| --- | --- | --- | --- | --- | --- |
| GPQA Diamond | 90.25% | 1980 / 1980 | 22505505 | 11,366.42 | 7 / 7 |
| AIME25 | 99.33% | 300 / 300 | 5313690 | 17,712.30 | 1 / 1 |

<details>
<summary>展开本次原始 JSON</summary>

```json
{
  "status": "finished",
  "scope": "full",
  "label": "noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-thinking-high-t1-r10-o131072",
  "model": "vq2a8",
  "client_revision": "26f5439a019808b0a4b5aba2a8b1f1c96950da44",
  "server_revision": "26f5439a019808b0a4b5aba2a8b1f1c96950da44",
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
        "thinking": true,
        "reasoning_effort": "high"
      }
    },
    "top_p": 1.0,
    "reasoning_effort": "high"
  },
  "thinking_mode": "thinking",
  "repeats": 10,
  "datasets": {
    "gpqa_diamond": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_212859-a0ozfo_i/reports/vq2a8/gpqa_diamond.json",
      "score": 0.9025,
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
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_212859-a0ozfo_i/predictions/vq2a8/gpqa_diamond_default.jsonl",
      "records": 1980,
      "expected_records": 1980,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "max_tokens": 7,
        "stop": 1973
      },
      "max_tokens": 7,
      "empty_final_content": 7,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 1980,
        "unknown_records": 0,
        "total": 22505505
      },
      "invalid": false
    },
    "aime25": {
      "report_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_212859-a0ozfo_i/reports/vq2a8/aime25.json",
      "score": 0.9933,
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
      "prediction_file": "/home/g00872988/vllm-ascend-vq2a8/benchmark-results/accuracy/20261116_212859-a0ozfo_i/predictions/vq2a8/aime25_default.jsonl",
      "records": 300,
      "expected_records": 300,
      "count_mismatch": false,
      "duplicate_indices": 0,
      "index_mismatch": false,
      "stop_reasons": {
        "max_tokens": 1,
        "stop": 299
      },
      "max_tokens": 1,
      "empty_final_content": 1,
      "model_length": 0,
      "content_filter": 0,
      "unknown": 0,
      "tool_calls": 0,
      "errors": 0,
      "output_tokens": {
        "known_records": 300,
        "unknown_records": 0,
        "total": 5313690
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
    "created": 1794835739,
    "owned_by": "vllm",
    "root": "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero",
    "parent": null,
    "max_model_len": 262144,
    "permission": [
      {
        "id": "modelperm-9494d60365044e27",
        "object": "model_permission",
        "created": 1794835739,
        "allow_create_engine": false,
        "allow_sampling": true,
        "allow_logprobs": true,
        "allow_search_indices": false,
        "allow_view": true,
        "allow_fine_tuning": false,
        "organization": "",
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
    "server_revision": "26f5439a019808b0a4b5aba2a8b1f1c96950da44",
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
    "sha256": "73f3e0bd54b80df570df0583cc1998e8745b08a1baf54a2a0779db08fa70f5f8",
    "models_snapshot": "models.json",
    "match": "requested and benchmark model_id == service id; root == startup model_path",
    "scope": "Startup configuration and artifact identity; not live HTTP proof of kernel execution."
  },
  "tau_bench": null
}
```

</details>
