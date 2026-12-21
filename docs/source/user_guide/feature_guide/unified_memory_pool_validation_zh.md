# 统一内存池穿刺与长效验证总结

本文记录 `feature/unified-memory-pool` 分支当前的代码修改、PR 27289 review 处理和 A2 长效验证结果。实现以现有 vLLM-Ascend PD 共池为基础，统一 block 检索和 HiSparse tensor-row 检索，并把 Ascend 侧适配收口在 `vllm_ascend.hisparse`。

## 当前版本

- vLLM 分支为 `review/hisparse-dp-host-pool`，提交为 `23a2535f9a`。
- vLLM-Ascend 分支为 `feature/unified-memory-pool`。
- 当前验证与 review 修复内容已随本分支推送。
- vLLM 侧的三个通用 UMBP 文件保持用户指定基线内容，统一内存池适配器和检索索引位于 vLLM-Ascend 的 HiSparse 目录。

## DeepSeek 解码补满 block 后的 indexer K 冷恢复

2026-12-21 在同机两张 Atlas A2 上运行两层随机 BF16 权重的 `DeepseekV32ForCausalLM`。每层执行 DeepSeek indexer 和 sparse MLA，`index_topk=128`，block 大小为 128 个 token。写端和读端通过 `HiSparseConnector + AscendStoreConnector` 使用同一个 1 GB 的 `host_tcp` MemCache，启用 `save_decode_cache`、`discard_partial_chunks` 和 `eager_host_mirror`。对照组在读端卡上新建独立进程，仅启用 HiSparse，重算相同请求。

| 核验项 | A2 实测 |
| --- | --- |
| decode 写回的完整 block 可作 prefix | 写端以 383 个输入 token 开始，第一个生成 token 补满第 3 个 block。写端重置本地 prefix cache、保留外部池，并把两层共 6 个非零 indexer HBM 页清零后逐页确认。另一张卡上的新 worker 对 386 个输入 token 命中 384 个，包含 decode 补满的 block。全量重算组命中 0 个。 |
| 冷恢复的 indexer K 可用于 top-k | 在实际 NPU indexer 的 block table 上定位 3 页 × 2 层，共 196,608 字节。写端清零前、冷读端、重算对照的逐页 SHA-256 全部相同。在上下文长度 387 时，读端和对照的两层实际 top-k 输出摘要分别一致。 |
| 主 KV 按行 H2D 和续写 | 读端实际执行 HiSparse gather 后，逐字节对比 host 源行和 HBM 目标行，累计通过 256 次行拷贝检查。读端和对照生成的 6 个 token ID 完全相同。行数按拷贝次数统计。 |

读端共池日志包含 `Total tokens 386, kvpool hit tokens: 384, need to load: 384`。三个角色的逐页校验值、top-k 摘要、续写 token 和行检查次数见[原始记录](deepseek_indexer_host_a2.json)。

在配置好 CANN、MemCache、两个可见 NPU 及该随机模型配置的容器中，从 vllm-ascend 根目录运行以下命令。容器内 0、1 分别映射到宿主 NPU 1、2。

```bash
PYTHONPATH="$PWD:${PYTHONPATH}" VLLM_VERSION=0.35.0 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  python benchmarks/deepseek_indexer_host.py --model /inputs/deepseek-v32-mini --writer-device 0 --reader-device 1
```

```text
PASS cold_prefix=384 cleared_pages=6 indexer_bytes=196608 topk_layers=2 continuation_tokens=6 verified_main_rows=256
```

写端在实验期间保持 host 服务在线。实验覆盖写端设备副本被显式清除后的跨 worker 恢复，以及从读端 HiSparse 本地 host 池按行取主 KV。自然 HBM 压力下的淘汰、官方规模权重和生产 gather 直接使用统一池行地址仍待验证。

### 专用 connector 对 host 与 HBM 两类页的支持

修复前，`AscendUnifiedMemoryPoolConnector` 在 `validate_shared_pool` 以 `Shared pool does not yet support host-resident cache groups` 终止。设备布局使用 `num_blocks` 计算页地址，按 device 注册缓冲区并提交设备方向的拷贝。本次 A2 实验中 host Source 有 364 页，设备池有 35,200 页，两个页号使用各自的 block table。只删除检查，会让 host 地址进入设备注册或拷贝路径，也会放宽 host 页的有效上界。

修复位于 vllm-ascend。UMBP scheduler 继续生成各 cache group 的 block 计划并处理跨请求 prefix lookup。HiSparse worker handle 复用 PD bulk worker 的页视图注册与 MemCache 批量传输，按 group 自身的容量校验物理页号。主 KV 在本地 host Source 与共池间复制，indexer 在 HBM 与共池间复制，Hot 和 Resident 留在本地。写端在提交完整 block 前等待 NPU 写入完成，读端按请求报告整批的恢复结果。物理对象 key 保留 UMBP 的模型命名空间、rank、group 和前缀哈希。两端均使用专用 connector。

复现时在本节命令末尾加 `--store-connector AscendUnifiedMemoryPoolConnector`。添加 `--cold-reads 1000` 可让读端连续发起 1000 个独立请求。首个请求在另一张卡上冷启动，随后每次请求前重置本地 prefix cache，逐页清空上一请求的 6 张 indexer HBM 页，并保留外部池。每轮核验实际外部命中数、页内容、两层 top-k、续写 token 和 gather 后的主 KV 行。用相同前缀反复冷恢复，覆盖同一份 decode 写回内容被持续读取的情况。

A2 验收通过。写端 383 个 prompt token 加第一个 decode token 补满第 3 个 block。读端 1000/1000 个请求均从共池命中 384/386 个 token，重算对照命中 0 个。每轮 6 个 indexer 页共 192 KiB 的摘要、两层 top-k 和 6 个输出 token 均与对照一致。累计 256,000 次主 KV 行 H2D 拷贝通过逐字节比对。其余 999 次清页和读回共用时 160.625 秒，含探针与比对开销。完整实验退出码为 0。容量越界、部分读取失败、统一池检索及 lookup client 两组针对性回归共 14 项通过。三方摘要和长效计数见[专用 connector 实测记录](deepseek_indexer_umbp_a2.json)。

本版支持整块传输，Store TP 与引擎 TP 相同，PCP 和 DCP 均为 1。实验拓扑是同机、每个引擎 TP1。写端需要 eager host mirror。目前每次有 block 写回时会同步 NPU，性能开销尚未单独测量。该实验使用 UMBP 自身的对象 key。旧 AscendStore 对象跨 connector 格式读取、独立 P/D 服务、自然 HBM 淘汰以及生产 gather 直接使用共池行地址仍是独立验证项。

## PR 27289 review 处理

PR 链接为 [vllm-ascend#27289](https://github.com/vllm-project/vllm-ascend/pull/27289)。逐条检查后，当前分支处理如下。

| review 意见 | 当前处理 |
| --- | --- |
| `lookup_tensor_rows` 计算出的 physical row 可能超过注册 tensor 的实际行数 | 在 `vllm_ascend/hisparse/unified_memory_pool.py` 增加 `layout.tensor.shape[0]` 边界校验，并增加越界回归用例 |
| `lookup_umbp_keys` 的 ZeroMQ 收发和解码异常会让 scheduler 退出 | 增加异常捕获、warning 日志、关闭失效 client，并返回等长的全 miss 结果。这样当前请求降级为 cache miss，后续 scheduler 可以重建 client |
| `RetrievalGranularity` 使用 `is` 比较 | 改为 `==`，并用原始字符串 `"tensor"` 增加回归覆盖 |
| `UMBPRuntimeFactory.register("ascend", ...)` 与 pinned vLLM 合约不兼容 | 这条意见针对旧提交 `e6d390e11`。当前分支已经把 Ascend UMBP 注册收口到 `HiSparseUnifiedMemoryPoolConnector`，不再调用不支持 `ascend` 的通用 runtime factory |

## 统一内存池实现范围

- `vllm_ascend/hisparse/unified_memory_pool.py` 维护稳定 block ID、prefix key、失效和重新激活状态。
- block 检索通过完整 block key 服务 PD prefix reuse，key 可以在多请求和多 batch 间复用。
- tensor 检索通过 tensor 名、block ID 和行号返回行地址与字节长度，供 HiSparse top-k 选中行的 H2D 路径使用。
- `vllm_ascend/hisparse/umbp_connector.py` 和 `umbp_runtime.py` 复用 vLLM 已有 UMBP scheduler、worker lifecycle、block load/store 计划和 PD 共池 IO。
- 首版 decode D2H 仍按完整 block 写回，符合本次穿刺阶段的目标。
- `vllm_ascend/hisparse/umbp_worker.py` 处理 Ascend `(K, V)` tuple cache 的 worker 侧布局适配，避免扩大 vLLM 通用 UMBP 改动范围。

## DeepSeek 稀疏注意力长效验证

长效模型脚本位于 `tools/deepseek_hisparse_unified_pool_soak.py`。它使用两层随机权重 `DeepseekV32Config` 模型和 `load_format="dummy"`，保留 `DeepseekV32ForCausalLM`、sparse MLA、DeepSeek indexer、`ASCEND_HISPARSE_INDEXER`、`ASCEND_SFA` 和 `HiSparseConnector`。

每轮提交两个请求。两个请求共享 256 个 token 的前缀，使用 8 组可重复前缀循环，开启 prefix caching。每个请求生成 2 个 token，模型 worker 会在同一份 HiSparse host pool 上完成 KV cache 写入、读取和生命周期管理。

A2 实际执行命令如下。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=${ATB_CXX_ABI:-1}
export PYTHONPATH=/usr/local/Ascend/cann-9.3.0.P253/python/site-packages:/vllm-workspace/vllm:/vllm-workspace/vllm-ascend:${PYTHONPATH}
cd /vllm-workspace
python /vllm-workspace/vllm-ascend/tools/deepseek_hisparse_unified_pool_soak.py \
  --iterations 1000 --report-every 100
```

启动日志确认以下稀疏后端被选中。

```text
ASCEND_HISPARSE_INDEXER
ASCEND_SFA
```

实际结果如下。

```text
DEEPSEEK_HISPARSE_SOAK_PROGRESS iteration=1000 requests=2000 elapsed=72.72s
DEEPSEEK_HISPARSE_SOAK_RESULT PASS iterations=1000 requests=2000 prompt_tokens=[257] first_batch_latency=3.24s last_batch_latency=0.07s elapsed=72.72s
```

这轮验证完成 1000 轮、2000 个 DeepSeek 稀疏注意力请求。每轮都执行两个共享前缀请求，覆盖同一模型实例中的跨请求、跨 batch prefix reuse 和连续 HiSparse host pool 生命周期。该模型使用随机权重，结果用于验证执行路径和内存生命周期。

PASS 输出后日志记录 HiSparse host pool 已释放 0.1 GiB，进程管理器随后对一个残留 EngineCore 发出 force-kill 警告，主脚本退出码为 0。该关闭阶段现象需要在后续优化 worker graceful shutdown 时继续处理。

## 底层统一内存池生命周期长效探针

长效脚本位于 `tools/hisparse_unified_pool_soak.py`。它启动两个独立进程，分别绑定 A2 NPU 1 和 NPU 2。两个进程各自创建统一内存池对象，同时映射同一个共享 host KV mmap。

每轮交替执行以下流程。

1. 当前 owner 使用稳定 block ID 1 绑定 `shared-prefix`，写入可校验的 BF16 block。
2. 另一个 worker 通过 block key 和 tensor-row 检索读取第 0、3、15 行。
3. 真实 `AscendHiSparseBackend.swap_blocks_batch` 完成行 H2D，并逐元素比较 NPU 结果。
4. reader 请求 recall，owner 完成 recall fence，两个进程清除旧 prefix 映射。
5. reader 重新取得 block 1，重新绑定 prefix，并进入下一轮 owner 状态。

A2 实际执行命令如下。

```bash
cd /vllm-workspace
PYTHONPATH=/vllm-workspace/vllm:/vllm-workspace/vllm-ascend \
  python /vllm-workspace/vllm-ascend/tools/hisparse_unified_pool_soak.py \
  --iterations 1000 --writer-device 1 --reader-device 2
```

实际结果如下。

```text
HISPARSE_UMBP_SOAK_WORKER role=writer iterations=1000 row_h2d=500 elapsed=34.05s
HISPARSE_UMBP_SOAK_WORKER role=reader iterations=1000 row_h2d=500 elapsed=33.48s
HISPARSE_UMBP_SOAK_RESULT PASS iterations=1000 row_h2d=1000
```

这轮底层探针完成 1000 轮交替生命周期和 1000 轮行 H2D。两个 worker 各完成 500 轮行读取，覆盖同一份 host KV cache 的双向使用、稳定 block ID、prefix 绑定、row H2D、recall、失效和重新获取。每轮都重新执行 block 生命周期，验证结果不依赖单次请求的初始状态。

## 既有 A2 证据

- Qwen3-4B 的 producer/consumer 日志确认 3 个 128-token 完整 block 被第二个请求复用，`load_tokens=384`，consumer 退出码为 0。该实验验证 PD block prefix reuse，Qwen3-4B 本身没有启用 HiSparse indexer。
- 两进程共享生命周期探针已通过 `UMBPHISPARSE_SHARED_LIFECYCLE_RESULT PASS`，覆盖真实 HiSparse row H2D、共享 host KV、recall、失效和 block 重用。
- DeepSeek-V3.2 的两层随机权重模型保留 `DeepseekV32ForCausalLM`、sparse MLA、DeepSeek indexer、`ASCEND_HISPARSE_INDEXER` 和 `ASCEND_SFA`，已完成 1000 轮、2000 个请求的长效运行。官方权重和精度尚未验证。

## 回归检查

在 A2 容器中执行了以下针对性回归。

```text
test_unified_memory_pool.py       4 passed, 3 warnings in 6.33s
test_pool_scheduler.py -k TestLookupKeyClient
                                  7 passed, 310 deselected, 3 warnings in 17.37s
```

完整 vLLM-Ascend pytest 入口在该容器中被镜像内 vLLM 与 vLLM-Ascend 的版本差异阻断，公共 conftest 导入 `align_mamba_prefill_checkpoints` 时失败。上述两个测试使用 `--confcutdir` 绕过了这段不相关的公共初始化并实际通过。独立长效脚本和共享生命周期探针均直接在 A2 NPU 上运行。

## 当前边界

- 生产 HiSparse top-k gather kernel 还没有直接消费统一内存池返回的行地址。底层探针直接调用真实 `swap_blocks_batch` 完成行 H2D，DeepSeek 长效模型验证覆盖模型级稀疏注意力和 HiSparse host pool 生命周期。
- decode D2H 还没有实现 tensor-row 级写回。
- DeepSeek 实验使用随机权重，不能用于精度结论。
- 尚未覆盖完整多 DP 模型服务、跨节点 `device_rdma`、真实淘汰压力和官方 DeepSeek 规模权重。
- 完整 Qwen3-4B producer/consumer 在本轮重构后的两套容器中未重新完成。一套缺少 MemCache 需要的 driver version 挂载，另一套在模型启动前的 Ascend Triton `get_arch` 阶段失败。原始 Qwen block transfer 结果和本轮 connector、单测、共享生命周期、长效验证结果分别记录在本页和英文验证页中。
