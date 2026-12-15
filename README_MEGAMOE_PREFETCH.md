# MegaMoE KV Prefetch & Ordered Indexer 编译与部署指南

本分支（`megamoe_prefetch`）基于 `vllm-ascend`（`67bb102`）产品化合入了面向 **Ascend 950DT (Atlas A5)** 的两项核心优化：

1. **两段式非 MoE KV 异步预取（`o_proj` + `fused_qkv_a_proj` Prolog）**：在 `AscendW8A8MXFP8DynamicLinearMethod` 量化之后、纯 Cube 矩阵乘之前，按比例将跨层历史 KV 搬运切分到前层 `o_proj` 与下层 `fused_qkv_a_proj` 的副流执行，避开 CANN MegaMoE 全核竞争。
2. **混合精度保序 Indexer（Ordered Indexer + `CUTOFF_BIT`）**：在纯 Decode 批次下，FP8 层调用保序 QLI V2、BF16 层调用保序 BF16 Indexer（支持 row-dual 与 S2），通过 bit 30（`CUTOFF_BIT`）与 Triton 融合行打包算子严格保留原生 SFA 顺序。

## 1. 环境与依赖基线

- 硬件平台：Ascend 950DT / Atlas A5（`dav-3510`，32 AIC / 64 AIV）
- 架构与系统：AArch64 Linux
- CANN：CANN 9.2.1（含 `bisheng` 编译器与 `libascendc_runtime.a`）
- Python / 框架：Python 3.12、PyTorch 2.10+、`torch_npu` 2.10+、vLLM（Ascend 950 对应版本）
- 传输层：MemFabric Hybrid 1.3.0+（支持 A5 `rank_local` 大页内存池与 `get_dva()`）

## 2. 编译步骤

开始前先加载 CANN 环境：

```bash
source "${KV_CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
```

### 2.1 安装 / 编译 `vllm-ascend`

```bash
cd /path/to/vllm-ascend
export SOC_VERSION="ascend950dt_9582"
export COMPILE_CUSTOM_KERNELS=1
python3 -m pip install -e . --no-build-isolation --no-deps
```

如当前环境已安装好自定义算子且仅更新 Python 代码，可设 `COMPILE_CUSTOM_KERNELS=0` 跳过全量 C++ 重编。

### 2.2 编译切片分页预取算子 `KvPagedPlanLoadSlice`（本仓自带）

本仓 `csrc/attention/kv_paged_plan_load_slice/` 提供了两段式切分搬运的 AscendC kernel 与 `torch_npu` 分发封装：

```bash
cd /path/to/vllm-ascend/csrc/attention/kv_paged_plan_load_slice
bash build_split.sh
```

编译完成后将在同目录生成：
- `libkv_plan_split_kernel.so`
- `libkv_plan_split_dispatch.so`

若启用近期页直写（`use_direct_decode_slots=True`，默认开启），另需编译 `decode_kv_out.cpp`：
```bash
cd /path/to/vllm-ascend/csrc/attention/kv_paged_plan_load_slice
KV_BF_ORDERED_ROOT=/path/to/bf16-ordered bash build_decode_out.sh
export KV_DECODE_OUT_SO="$PWD/libkv_decode_out.so"
```

运行时通过环境变量指定：
```bash
export KV_PLAN_SPLIT_KERNEL_SO="/path/to/vllm-ascend/csrc/attention/kv_paged_plan_load_slice/libkv_plan_split_kernel.so"
export KV_PLAN_SPLIT_DISPATCH_SO="/path/to/vllm-ascend/csrc/attention/kv_paged_plan_load_slice/libkv_plan_split_dispatch.so"
```

### 2.3 编译 Echo 规划算子与全量分页加载算子

Echo Decode 依赖以下两个外部自定义算子库（源码见 `vllm-moe-prefetch` `main` 分支的 `vendor/echo/` 与 `native/`）：

1. **Echo LRU 槽位规划算子（`echo_lru_qli`）**：
```bash
cd /path/to/vllm-moe-prefetch
JOBS=4 bash vendor/echo/build.sh
export KV_ROAD2_SO="$PWD/vendor/echo/build/libsimt_vs_echo_ops.so"
```

2. **全量分页加载与 MTP 刷新算子（`KvPagedPlanLoad`）**：
```bash
cd /path/to/vllm-moe-prefetch
bash native/build.sh
export KV_PAGED_LOAD_SO="$PWD/.local/plan-load/libkv_plan_load.so"
export KV_PAGED_DISPATCH_SO="$PWD/.local/plan-load/libkv_paged_dispatch.so"
```

### 2.4 编译保序 Indexer 算子（启用 `use_ordered_indexer=True` 时必需）

1. **C8 保序 QLI V2**：
   基于 `sparse/ops-transformer`（commit `e1f34b63`）构建 `cann_ops_transformer_gptv2ordered`，并将产物根目录配置到环境变量：
```bash
export KV_ORDERED_QLI_ROOT="/path/to/qli-ordered"
```

2. **BF16 保序 Indexer（row-dual 与可选跨核 S2）**：
   使用 `kv-decode/experiments/bf16-ordered-indexer/` 中的脚本基于 `sparse/ops-transformer@e1f34b63` 构建：
```bash
cd /path/to/kv-decode/experiments/bf16-ordered-indexer
JOBS=4 bash build.sh
bash build_dispatch.sh
export KV_BF_ORDERED_SO="$PWD/../../.local/bf16-ordered/libbf16_ordered_dispatch.so"

# 可选：构建跨核 S2 版本
bash s2/build.sh
export KV_BF_S2_SO="$PWD/../../.local/bf-s2/libdispatch.so"
export KV_BF_ORDERED_S2=1
```

## 3. 运行时配置（`SparseKVOffloadConfig`）

在 `additional_config.sparse_kv_offload_config` 中启用 Echo 两段式预取与保序 Indexer（要求 `tensor_parallel_size=1`、`index_topk=2048`）：

```json
{
  "sparse_kv_offload_config": {
    "enabled": true,
    "use_echo_decode": true,
    "use_ordered_indexer": true,
    "use_bf16_ordered_s2": true,
    "use_direct_decode_slots": true,
    "echo_prefetch_mode": "split_oproj_prolog",
    "oproj_split_pct": 60,
    "oproj_prefetch_aivs": 16,
    "prolog_prefetch_aivs": 16,
    "wait_oproj_prefetch_after_matmul": true,
    "a5_host_pool_scope": "rank_local",
    "a5_host_pool_pages": "giant"
  }
}
```

常用配比参考（Ascend 950DT 2 卡、`local_bs=20`、`ctx_len=128k`、`mtp=3` 实测）：
- `oproj_split_pct=50` + `16/16 AIV`：在 `miss=100~200` 全档位下最均衡（`miss=200` 时 E2E p50 开销约 `+0.82%`）。
- `oproj_split_pct=60` + `16/16 AIV`：在 `miss<=150` 档位下几乎零开销（E2E p50 `+0.02%~+0.03%`）。

## 4. 单元测试验证

```bash
pytest -q --noconftest \
  tests/ut/attention/test_ordered_indexer_and_echo_prefetch.py \
  tests/ut/attention/test_sfa_kv_offload.py \
  tests/ut/distributed/kv_transfer/sparse_kv_offload/test_sparse_kv_offload_manager.py
```

## 5. 主要改动文件

- `vllm_ascend/ascend_config.py`：新增 `use_echo_decode`、`use_ordered_indexer`、`oproj_split_pct` 等配置与 A5 校验。
- `vllm_ascend/attention/ordered_indexer.py`、`vllm_ascend/attention/indexer.py`：混合精度保序 Indexer 调度与 `CUTOFF_BIT` 编码。
- `vllm_ascend/ops/triton/ordered_pack.py`：保序行打包与原生 SFA 槽位还原 Triton kernel。
- `vllm_ascend/distributed/kv_transfer/sparse_kv_offload/echo_decode.py`、`sparse_kv_offload_manager.py`：Echo Decode 规划、A5 rank-local 大页内存池与两段式预取状态机。
- `vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py`、`vllm_ascend/attention/sfa_kv_offload.py`、`vllm_ascend/device/device_op.py`、`vllm_ascend/worker/v2/attn_utils.py`：`o_proj` / `fused_qkv_a_proj` 插桩与 SFA 同步汇合。
- `csrc/attention/kv_paged_plan_load_slice/`：切片搬运 AscendC 源码与构建脚本。
- `tests/ut/attention/test_ordered_indexer_and_echo_prefetch.py`：单元测试。
