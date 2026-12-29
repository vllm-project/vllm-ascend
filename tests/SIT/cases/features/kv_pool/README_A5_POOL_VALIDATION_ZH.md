# A5 池化用例与验证结果

本文汇总本轮改造的 A5 池化用例，包含测试方法、已完成的硬件验证以及待跟进问题。
统计日期为 2026 年 12 月 7 日；执行结果来自此前已完成的测试，不表示当天重新执行。
本文不统计本目录中的其他模型和硬件用例。

## 用例范围

已完成验证的范围共 **3 套模型用例、4 个可执行测试项**，均有完整通过记录。
另有一个 N11 1P1D Python 入口，已在 26+28 实测：池化组未通过、无池化对照组通过，
见后文，不计入上述四项的通过数量。
DeepSeek-V4.1 和 GLM5.3 本轮仅验证 Memcache，暂不测试 Mooncake 场景。
各模型的配置、执行结果和待跟进事项统一维护在本文，不再单独维护模型说明 MD。

| 模型 | 池化后端 | 并行方式 | 传输方式 | 已通过环境 |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B W8A8 MXFP8 | Mooncake | TP1 | 非 layerwise | 26：195.121.10.26 |
| Qwen3.8-27B W8A8 MXFP8 | Memcache | TP1 | layerwise、device_urma | 26：195.121.10.26 |
| DeepSeek-V4.1-Flash FP8 | Memcache | DP8 × TP1、EP | 非 layerwise、device_urma | 26：195.121.10.26 |
| GLM5.3-Flash W8A8 MXFP8 | Memcache | TP8、EP | 非 layerwise、device_urma | 28：195.121.12.28 |

用例文件对应关系：

| 模型 | Python 测试入口 |
| --- | --- |
| Qwen3.8 | [test_qwen38_27b_w8a8_mxfp8_dram_a5.py](test_qwen38_27b_w8a8_mxfp8_dram_a5.py) |
| DeepSeek-V4.1 | [test_dsv41_flash_fp8_memcache_a5.py](test_dsv41_flash_fp8_memcache_a5.py) |
| GLM5.3 | [test_glm53_flash_w8a8_mxfp8_memcache_a5.py](test_glm53_flash_w8a8_mxfp8_memcache_a5.py) |

## 测试方法

统一复用 [PR #22099](https://github.com/vllm-project/vllm-ascend/pull/22099)
引入的 Python A/B 测试框架，公共逻辑位于
[kv_pool_watch.py](../../../../e2e/pull_request/kv_pool_watch.py)。
Python 用例直接加载真实权重执行生成，不通过 HTTP 服务和 AISBench 发请求。
本文的通过结果来自上表中的 Python 测试入口，运行参数以对应代码为准。

### A/B 对照

- **A 组：开启外部池化**，验证 Memcache 或 Mooncake 的缓存保存与加载。
- **B 组：不接入外部池化**，使用本地 prefix cache 作为对照。
- 同一模型的两组尽量保持模型、并行、量化、图模式和负载配置一致。
- Qwen、GLM 的混合缓存使用 `mamba_cache_mode="align"`，两组均开启本地 prefix cache。
  A 组在池化命中轮次、性能探针和每个性能采样波次前清空本地缓存，保留外部池化内容，
  避免把本地命中误计为池化收益；B 组保留本地缓存。

### 正确性与命中检查

1. 在长输入中放入预设答案，检查模型是否能够正确提取。
2. 重复相同输入执行 R1/R2/R3，要求 R2/R3 的外部命中量达到用例规定的下限。
3. R4 使用无关输入，要求外部命中为零，验证请求隔离。
4. Qwen 还检查边界生成、简单算术和池化轮次内的输出一致性。
5. DeepSeek 保留 DSpark5，GLM 保留 MTP5，因此检查语义答案，不要求两组生成 token 完全一致。

R1 不保证是冷请求：此前的正确性检查可能已经发送过相同输入。
R2/R3 的正确性和命中断言才是重复命中验证的重点。

### 性能采样与判定

| 项目 | 方法 |
| --- | --- |
| 单条输入 | 65,536 token |
| 共享前缀 | 约 90%，按模型缓存对齐要求构造 |
| 非共享部分 | 每条性能请求使用不同尾部，避免整条输入重复命中 |
| 并发与每轮请求数 | 16 |
| 预热 | 公共框架执行两轮、每轮两条请求；Qwen 和 GLM 另外启用 16 条并发种子请求预热 |
| 正式采样 | 共 8 轮，丢弃前 3 轮，统计后 5 轮 |
| 可比性检查 | A/B 性能探针命中 token 数必须相同 |
| 性能门槛 | 池化输入吞吐量 ÷ 本地缓存输入吞吐量：Qwen ≥ 0.95，DeepSeek 和 GLM ≥ 0.90 |

这里的吞吐量是公共框架统计的 **input token/s**，不是输出 token/s。
探针命中量相同是性能结果有效的前提，不能只根据原始吞吐判断池化收益。

## 已完成的硬件验证

### 完整测试结果

| 测试项 | 环境 | 池化输入吞吐量（token/s） | 本地缓存输入吞吐量（token/s） | A/B 比例 | 结果 |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen3.8 Mooncake | 26 | 39,188.3 | 39,918.2 | 98.17% | 通过 |
| Qwen3.8 Memcache | 26 | 39,274.4 | 39,843.8 | 98.57% | 通过 |
| DeepSeek-V4.1 Memcache | 26 | 420,914.5 | 452,408.6 | 93.04% | 通过 |
| GLM5.3 Memcache | 28 | 135,619.6 | 145,154.9 | 93.43% | 通过 |

- Qwen 两个后端合计：`2 passed`，耗时 **1,510.79 秒**。
- DeepSeek-V4.1：`1 passed`，耗时 **1,121.07 秒**。
- GLM5.3：`1 passed`，耗时 **478.66 秒**。

此前执行时使用 85% 门槛；现已将 Qwen 的门槛提高到 95%，DeepSeek 和 GLM 提高到 90%。
上述历史测量值也均满足新门槛，但修改门槛后尚未重新执行硬件测试。
这些结果用于同一模型的池化与本地缓存对比，
不同模型的并行配置不同，不应直接用表中的绝对吞吐量比较模型性能。
通过记录只覆盖对应环境和配置，不代表这些配置已经在所有节点验证通过。

### 命中量

| 模型 | R2/R3 外部命中量 | A/B 性能探针命中量 |
| --- | ---: | ---: |
| Qwen3.8，两种后端 | 每轮 65,408 token | 两组均为 59,136 token |
| DeepSeek-V4.1 | 每轮合计 524,288 token | 每副本 59,008，八副本合计 472,064 token |
| GLM5.3 | 每轮 63,360 token | 两组均为 58,752 token |

DeepSeek 使用 DP8，探针会在其他副本上重放以保持 EP 集合通信同步，指标按副本累加。
GLM 池化性能计时波次每轮外部命中 **940,032 token**，即 `16 × 58,752`。
三套模型的正确性、重复命中和无关输入隔离检查均已在上述通过记录中完成。

### 服务器上的日志目录

| 测试 | 节点 | 日志与验证记录目录 |
| --- | --- | --- |
| Qwen 两个后端 | 26 | `/home/c00893695/pool-watch-retest.SBPQ0U/` |
| DeepSeek-V4.1 非 layerwise | 26 | `/home/c00893695/dsv41-memcache-nonlayer.ll5zs2xa/` |
| GLM5.3 最终通过版本 | 28 | `/home/c00893695/glm53-memcache-28-shared1-seed.1c54ajqi/` |

测试结束时出现过弃用提示或 multiprocessing 资源清理警告，以上通过记录的 pytest 退出码均为 0。

## GLM5.3 的配置调整与待跟进问题

### 通信配置

最终通过的 28 环境测试保留图模式 `FULL_DECODE_ONLY`、MTP5、非 layerwise 传输和
`TEST_MF_TRANSPORT_FULL_MESH=1`，并设置：

```bash
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
```

原配置曾在长输入性能预热期间出现 HCCL 通道初始化超时，随后报
`aclrtSynchronizeEvent 107000 / EE1016`。
加入这两项配置后的最终通过测试未重现这些错误；这是一轮对应配置的验证结果，
不代表已经分别隔离并证明两项配置各自的作用。

### 让 A/B 达到相同缓存命中量

GLM 的缓存对齐粒度为 **1,152 token**，目标命中为 `51 × 1,152 = 58,752 token`。
无池化 B 组的 MTP 本地缓存哈希还包含检查点之后的 **1 个输入 token**。
因此当前用例采用以下配套调整：

| 项目 | 最终配置 |
| --- | ---: |
| 性能请求总长度 | 65,536 token |
| 共享输入长度 | 58,753 token |
| 预热种子请求的唯一尾部 | 1,151 token |
| 预热种子请求总长度 | 59,904 token |
| 目标缓存命中量 | 58,752 token |

只增加共享长度而不缩短预热尾部，会把预热总长度改为 59,905，改变保留的循环状态检查点，
实际复测仍会导致 B 组零命中。因此共享长度和预热尾部必须一起调整。
最终版本保持预热总长度不变，A/B 性能探针均命中 58,752，完整测试通过。

### 暂缓处理的缓存复用问题

在 28 的定向验证中，服务配置不变，顺序发送具有共同前缀的请求得到：

| 请求关系 | B 组本地命中量 |
| --- | ---: |
| 前 58,752 个输入 token 相同，紧接着的 token 不同 | 0 |
| 额外保证第 58,753 个输入 token 相同 | 58,752 |
| 再次换掉第 58,753 个输入 token | 0 |

这里讨论的 token 属于输入 prompt，不是模型输出。
当前代码中，AscendStore 关闭了核心 lookahead 哈希检查，并保留独立的尾块回退与重算规则；
无池化 B 组则启用了 1-token lookahead 哈希，因此两组在原始请求构造下出现不同命中结果。

这一验证确定了触发条件，但不能据此断言框架没有缺陷。
是否应保留更多循环状态检查点，或回退复用更早的安全前缀，仍需后续分析。
当前多共享 1 个 token 的方案用于继续完成公平的池化 A/B 验证，**并未修复上述复用问题**。

定向验证记录在 28：`/home/c00893695/glm53-b-cache-diag/`，包括
`results.json`、`root_cause_analysis.json` 和 `diagnose.py`。

## 外部 PR #24804：N11 用例分析

本节仅分析外部 PR 的实现和作者提供的结果，不计入本文已执行的四个测试项。
分析版本为 2026 年 12 月 7 日查询到的提交
`8d122f462d99a0144d96226fa6761cf6ec86cbf5`。
来源：[PR #24804](https://github.com/vllm-project/vllm-ascend/pull/24804)、
[N11 源码](https://github.com/lizy124/vllm-ascend/blob/8d122f462d99a0144d96226fa6761cf6ec86cbf5/tests/SIT/cases/features/kv_pool/test_dsv41_flash_a5_n11.py)。

### 配置与默认测试范围

N11 使用 DeepSeek-V4.1-Flash FP8、DP8 × TP1、EP8、DSpark5 和
`FULL_DECODE_ONLY` 图模式，连接器为非 layerwise 的 AscendStore + Mooncake。
通信设置包括 `PEER2PEER`、`ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`
和 `HCCL_OP_EXPANSION_MODE=CCU_SCHED`。

| 项目 | N11 的设置 |
| --- | --- |
| A 组 | 开启 Mooncake，关闭本地 prefix cache |
| B 组 | 关闭外部池化，开启本地 prefix cache |
| SSD 开关 | `KV_POOL_SSD_ENABLE`，默认 `0`，即默认只测 DRAM 池化 |
| 压力请求数量 | `A5_OFFLOAD_PRESSURE_PROMPTS`，默认 `0` |
| DRAM 配置 | `global_segment_size` 默认 `2GB`，可由 `A5_OFFLOAD_DRAM_TIER` 调整 |
| 本地缓冲区 | `local_buffer_size=1GB` |
| 正确性/命中输入长度参数 | `16384 + 4`，答案为 `7391`；实际请求以构造函数返回的 token 数为准 |
| 性能输入长度 | 36,408 token |
| 性能共享前缀 | 32,768 token，约 90% |
| 性能预热种子长度 | 32,896 token，即共享前缀后再接 128 token |
| 性能门槛 | A/B 吞吐比至少 85%，并要求两组探针命中量相同 |

其公共框架同样使用两轮预热、并发 16、八轮采样，丢弃前三轮、统计后五轮。
性能门槛来自该 PR 公共框架的默认值，和本文本地用例现设的 90%/95% 不同。

### 执行顺序

1. 先启动 A 组，发送带秘密答案的输入，要求生成答案 `7391`。
2. 执行 `run_pool_hit_sequence`：重复输入检查 R2/R3 的外部命中，
   使用无关输入检查 R4 零命中，并检查秘密答案；不要求 DSpark 的生成 token 完全一致。
3. 只有同时满足 `KV_POOL_SSD_ENABLE=1` 和 `A5_OFFLOAD_PRESSURE_PROMPTS>0`，
   才发送额外压力请求。每条压力请求使用不同秘密答案，意图扩大工作集并促使 DRAM 数据下刷。
4. 压力请求之后重新发送最初的输入，只断言答案仍为 `7391`。
5. 继续执行 A 组性能采样，然后启动 B 组执行正确性、本地命中与性能对照，最后判定 A/B。

此前的正确性请求可能已经填充池化，因此不能仅依据 R1 名称把它视为严格冷写。

### SSD 路径如何开启，以及目前缺少的证据

开启 SSD 时，代码为 Mooncake master 增加 `--enable_offload=true`，并配置：

```python
enable_ssd_offload = True
ssd_offload_path = ssd_root
enable_ssd_prefetch = True
```

SSD 目录由 `KV_POOL_SSD_ROOT` 指定，未指定时创建临时目录。
但开启 SSD 本身不会自动执行压力回读，还需要将压力请求数设为大于零。

当前实现只验证“压力后答案正确”，没有验证压力工作集实际超过 DRAM 容量，
也没有检查 SSD 下刷、SSD 读取或提升回 DRAM 的指标。
即使原前缀仍在 DRAM 中，或已经丢失并被重新计算，也可能返回正确答案并通过断言。
R2/R3 命中检查位于压力请求之前，因此也不能证明压力后从 SSD 回读。
若要严格验证 SSD，需要在压力阶段证明目标数据已下刷，并在回读阶段证明 SSD 读取/提升，
同时保留内容正确性检查。

此外，该版本对用户指定的 SSD 目录也注册了递归删除回调；分析和复用时需注意，
其清理逻辑并不只针对自动创建的临时目录。本文未执行该 SSD 用例。

### PR 作者报告的执行情况

PR 描述记录：2026 年 12 月 6 日在 26 节点使用默认环境运行 N11，
`1 passed`，耗时 9 分 31 秒；R2/R3 指标均为 131,072，
池化吞吐为 564,133，本地缓存为 580,641 input token/s，比例约 97.2%。
这组数字是作者提供的记录，不是本轮重新执行的结果。
由于默认 `KV_POOL_SSD_ENABLE=0`，这条通过记录验证的是 DRAM 池化 A/B，
**不能据此宣称 SSD 下刷与回读已经通过验证**。

## 新增 N11 1P1D Python 用例（26+28 实测未完整通过）

入口：[test_dsv41_flash_a5_n11_1p1d.py](test_dsv41_flash_a5_n11_1p1d.py)。
用 Python 对象构造运行配置，不读取或生成 YAML。
本阶段只验证 Mooncake DRAM 池化，不启用 SSD、压力下刷或 SSD 回读。
该入口使用 `python -m` 执行，尚未注册为 nightly pytest 测试项。

### 拓扑和对照方式

需要两台各有八张可用 A5 NPU 的机器，共十六张卡：

```text
节点 0：P，DP8 × TP1、EP8
    ↓ MooncakeHybridConnector：跨节点传输本次请求的 KV
节点 1：D，DP8 × TP1、EP8
```

- A 组：P、D 两端均使用 `MultiConnector`，组合 PD 传输与 AscendStore + Mooncake 池化；
  P 端两个子连接器均为 `kv_producer`，D 端均为 `kv_consumer`，两端本地 prefix cache 关闭。
  这是对齐 PR YAML 后的当前配置；早期 P 端 Store 使用 `kv_both` 的尝试仅保留在历史记录中。
  Store 的 `kv_producer` 默认也开启 lookup，不能理解为只能写入。
- B 组：保留相同的 P→D 传输拓扑，移除池化连接器，开启 P 端本地 prefix cache。
- B 组 D 端仅使用 PD 消费连接器，并关闭本地 prefix cache。
- A 组 MultiConnector 的 KV 加载失败策略为 `recompute`，与 PR 一致；
  测试另行检查 P 端 Store 错误日志，避免回退重算掩盖池化读取失败。
- P 端采用 eager 和 bounded replay，D 端采用 `FULL_DECODE_ONLY`，两组配置一致。
  这是参照 PR #24804 的双节点 PD 部署方式调整，不能直接等同于原单机 N11 的图模式。
- 使用 `uboe:device`，保留 `ASCEND_LOCAL_COMM_RES` 1.3 和 `CCU_SCHED`。
  独立 Store `PEER2PEER` 仅为历史尝试，当前配置不包含该覆盖项。
- 当前 `HCCL_BUFFSIZE` 为 P 端 1024、D 端 1600，与 PR 一致。
  历史高并发配置需要提高 P 端缓冲，不能套用为当前配置的固定要求。

为避免动态路由导致 B 组命中未预热的 P rank，P 节点启动八个轻量代理，
每个代理固定一组 P rank 与 D rank。小于八条的正确性、预热和探针批次会补齐到八条，
实际测量请求仍为每轮十六条。只汇总 P 端缓存指标，避免把 PD 传输计作外部池化收益。

### 测试内容与结果文件

复用现有公共框架，检查秘密答案、R2/R3 池化命中、R4 隔离，以及 B 组本地缓存命中。
性能输入采用原 N11 的 36,408 token，共享 32,768 token，种子尾部 128 token；
并发十六、八轮采样、丢弃前三轮。探针对八个 P rank 发请求，预期两组均累计命中
262,144 token。最终 A/B 比例要求至少 **90%**。

先分别执行 `pool` 和 `control` 阶段，每个阶段都需要在两台机器启动本地入口。
P 节点负责发请求和写入 `pool/result.json`、`control/result.json`；
D 节点等待 P 端服务停止后退出。两台无需共享日志目录，最终比较在 P 节点进行。
使用新的日志目录，避免误用之前的结果；命中量不同、吞吐无效或比例不足时比较失败。
P 端出现 Store 读取/加载错误时，用例也会失败；不能只凭 lookup 命中计数和答案判断缓存加载成功。

在两台机器的容器内，从仓库根目录分别执行以下命令。
将示例地址替换为真实 P、D 地址；两端需有相同模型权重及兼容的运行环境。
本脚本只管理当前节点新启动的进程，不通过 SSH 自动占用远端设备。

```bash
# 两端先设置相同参数。RUN 是本机日志目录，不要求共享文件系统。
CASE=tests.SIT.cases.features.kv_pool.test_dsv41_flash_a5_n11_1p1d
P_IP=192.0.2.1
D_IP=192.0.2.2
MODEL=/home/weight/DeepSeek-V4.1-Flash-1017
RUN=/home/c00893695/n11-1p1d-run-001

# A 组：P 机器执行下面命令；同时在 D 机器运行同一命令，将 node-index 改为 1。
python -m "$CASE" --phase pool --node-index 0 \
  --cluster-ips "$P_IP" "$D_IP" --model "$MODEL" --log-dir "$RUN"

# 等待 A 组在两端均退出，再启动 B 组；D 机器同样使用 node-index 1。
python -m "$CASE" --phase control --node-index 0 \
  --cluster-ips "$P_IP" "$D_IP" --model "$MODEL" --log-dir "$RUN"

# 两组完成后，仅在 P 机器比较。
python -m "$CASE" --phase compare --log-dir "$RUN"
```

启动服务前可给 `pool` 或 `control` 命令加 `--dry-run`，只输出两端服务器及代理命令。
A 组 HTTP 端口为每台 `7100–7107`、P 端代理 `1999–2006`；
B 组分别为 `7200–7207`、`2099–2106`。
A/B 的 DP RPC 端口分别为 `12321` 和 `12421`，Mooncake master/metrics 为 `30050/30052`，
PD 连接器基础端口为 P `26010`、D `27010`，实际派生端口还需按运行时确认。
执行前应确认相关端口可用，避免与其他任务冲突。

### 无 NPU 检查

已在 28 容器中使用 Python 完成无 NPU 检查：A/B 命令渲染、8+8 rank 拓扑、
连接器角色、本地缓存开关、固定 P/D 路由、P 端指标汇总，以及 90% 边界、
低于门槛和命中量不同的失败判定。检查使用模拟 HTTP 响应，没有启动模型服务。
记录目录：`/home/c00893695/n11-1p1d-python-check.8Ms99q/`。
Python 语法编译和本地空白、文档链接检查通过。完整 Ruff 检查未完成：
容器未安装 Ruff，当前软件源未能提供所需的 0.14.0 版本。
新增的 Store 错误检查另使用下面第二轮的真实失败日志验证，能够拒绝该结果。

### 2026 年 12 月 7 日：26 为 P、28 为 D 的实测

两端分别使用 `pd26-norootinfo`、`pd28-norootinfo` 容器，各八张 NPU。
两端仓库基础版本均为 `ca2ba6904`，DeepSeek 模型配置哈希一致。
26 的原有 helper 缺少新接口，本次在运行目录中加载同一份独立 helper，
没有覆盖两端仓库原有 helper 或运行时代码。

| 阶段 | 结果 | 主要证据 |
| --- | --- | --- |
| 池化第 1 次 | P 端启动失败 | MoE 算子报 `561002 / Get WinSize failed`；需要约 3074MB，实际窗口为 2048MB |
| 池化第 2 次 | 性能预热失败，不能认定池化通过 | 改为 `HCCL_BUFFSIZE=1600` 后两端启动；命中和答案断言通过，但部分 Store 读取报 `-800/-707`，随后预热 HTTP 500 |
| 池化第 3 次 | 出现原生通道错误后主动停止 | PD 走 UBoE、Store 独立 PEER2PEER；P 节点内 NPU 间 `ub_ctp` 通道报 HIXL `103901` 建连超时，首批正确性请求未完成 |
| 无池化对照 | 测量完成，P 端主驱动退出码 0 | 答案、本地命中、探针和全部八轮性能完成 |

第 1 次把 P 端缓冲统一为 1600 后，已越过该启动失败点。
第 2 次虽然 R2/R3 均累计计数 131,072 token，秘密答案和 R4 检查也通过，
但底层日志明确存在读取失败，说明这些断言不足以证明所有缓存加载成功。
第三轮增加了读取日志检查，避免今后将类似结果误记为通过。

无池化对照的测量结果：

| 项目 | 结果 |
| --- | ---: |
| 答案正确性 | 八个 P/D 路由的秘密答案检查通过 |
| 本地重复命中量 | 合计 131,072 token |
| 性能探针命中量 | 合计 262,144 token（8 × 32,768） |
| 性能采样 | 八轮全部完成，统计后五轮 |
| 输入吞吐量 | 521,129.1 token/s |

对照组测量结束后，进程清理阶段出现 Gloo 对端连接关闭日志。
测量结果已写入 `control/result.json`，P 端主驱动退出码为 0；清理日志与测量阶段分开记录。

目前可以确认：该模型的基础 1P1D PD 链路能执行这套对照负载；
当前配置下的 P 节点内 Mooncake Store 通路仍存在超时。
**没有有效的池化吞吐量或 A/B 比例，不能判定 90% 门槛通过，也不能把单机 N11 的结果代入比较。**

这份 Python 用例是独立的 A/B 变体，不是原 PR 双节点 YAML 的等价转换。
上述失败只适用于本地变体及本次配置，不能据此判定原 YAML 或整个环境的 1P1D 池化不可用。

两端运行目录：`/home/c00893695/n11-1p1d-26-28.SGwvKY/`。
`attempt-01`、`attempt-02`、`attempt-03` 保存池化尝试与原因记录，
`control` 保存无池化对照；P 端还保存 `validation_summary.json`。
本次按用户要求停止了 26 原有的 Qwen3.8 TP8 服务，不再恢复。

### 与 PR 原始 1P1D YAML 的差异（对齐前的历史配置）

本节记录首次测试时的配置差异。后续已对齐服务配置，最新结果见下方测试报告；
本表不能作为当前 Python 用例的配置说明。

用户已向 PR 作者确认原 YAML 可以执行。下面对比的 PR 版本仍为
`8d122f462d99a0144d96226fa6761cf6ec86cbf5`，文件为
[DeepSeek-V4.1-Flash-A5-1P1D-Pool.yaml](https://github.com/lizy124/vllm-ascend/blob/8d122f462d99a0144d96226fa6761cf6ec86cbf5/tests/SIT/cases/models/configs/DeepSeek/DeepSeek-V4.1-Flash-A5-1P1D-Pool.yaml)。
该 YAML 在 PR 中属于双节点 N5；本地 Python 是从单机 N11 测试方法衍生的 PD 变体。

| 对比项 | PR 原始 YAML | 本地 Python 变体 |
| --- | --- | --- |
| 拓扑 | 两台各八卡，P/D 均 DP8 × TP1、EP8 | 相同 |
| P 端连接器 | MultiConnector：PD producer + Store producer | MultiConnector：PD producer + Store kv_both |
| D 端连接器 | MultiConnector：PD consumer + Store consumer | 仅 PD consumer，没有 Store 子连接器 |
| 加载失败策略 | MultiConnector 顶层 `recompute` | `fail`，并增加 P 端 Store 错误日志检查 |
| Mooncake 池容量配置 | `global_segment_size=4GB` | `2GB` |
| Mooncake 本地缓冲 | `local_buffer_size=5GB` | `1GB` |
| 通信资源 | 顶层 `uboe:device` | 前两轮顶层 UBoE；第三轮另加 Store PEER2PEER |
| 最大模型长度 | P/D 均 1,048,576 | P/D 均 36,536 |
| P 端 batch token 上限 | 5,120 | 4,096 |
| P 端最大并发序列数 | 16 | 64 |
| D 端 batch token/并发 | 1,024 / 64 | 相同 |
| D 端显存比例 | 0.92 | 0.90 |
| HCCL 缓冲 | P 1024、D 1600 | 首轮相同，后续 P 也调为 1600 |
| P 端 additional-config | `multistream_engram_overlap=false`，shared expert overlap 开启 | 未显式关闭 Engram overlap，另设 `combine_quant_mode=4` |
| D 端 additional-config | shared expert overlap、combine quant 4，并启用 recompute scheduler | 缺少 recompute scheduler 配置 |
| 代理及命中请求 | 一个负载均衡代理；R1/R2/R3 各发一条，统计所有 P rank 指标 | 八个固定 P/D 路由；小批次补齐八条，要求各 rank 一起参与 |
| R2/R3 检查 | 单请求预期约 16,384；不足时最多尝试四次 | 一轮八请求预期累计 131,072；没有同样的重试流程 |
| 性能负载 | AISBench：约 1M 输入、最多 1024 输出，32 条请求、batch 8 | 合成长输入 36,408、输出 1，并发 16、八轮 |
| 本地缓存对照 | 没有另起本地缓存 B 组 | 新增独立 B 组，要求池化/本地吞吐比至少 90% |

P eager、D FULL_DECODE_ONLY、DSpark5、非 layerwise、Engram CPU offload 与 DP 共享内存，
两种方案的这些基本选项相同。

原 YAML 的 AISBench `baseline=1`、`threshold=0.95` 不是本地变体的池化/本地缓存 A/B 比例门槛；
两者没有同一个 B 组，也不是同一套性能负载，不能直接比较吞吐结果。
原 YAML 的 Store producer 默认可以 lookup，不能将它解释成“只写不读”。
对应实现见 [pool_scheduler.py](https://github.com/lizy124/vllm-ascend/blob/8d122f462d99a0144d96226fa6761cf6ec86cbf5/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L95-L104)。

P 端并发序列数从 16 增至 64，会改变推测解码显存探测的批量和 MoE 通信窗口要求，
与本地首轮窗口不足有直接关联。其余连接器组合、缓冲容量和并发访问模式的变化，
也可能影响传输路径及压力，但尚未逐项隔离，不能认定其中某项已被证明是后续超时的根因。

后续复现应先将原 YAML 的配置与请求流程逐项等价转换为 Python，
保留两端 MultiConnector、原角色、4GB/5GB 池配置和原调度参数；
先复现其 R1–R4，再单独增加八路并发或 A/B 测试，避免一次引入多项变化。

## DeepSeek-V4.1-Flash 1P1D 测试报告

完整测试配置、结果、详细报错与排查证据已拆分到
[DeepSeek-V4.1-Flash 1P1D 池化测试报告](REPORT_DSV41_FLASH_A5_1P1D_POOL_ZH.md)。

## 原四个测试项的执行命令

在模型权重和运行依赖均已准备好、NPU 空闲的目标容器内，从仓库根目录执行：

```bash
# Qwen：执行 Mooncake 和 Memcache 两个测试项，占用一张卡。
ASCEND_RT_VISIBLE_DEVICES=2 pytest -sv \
  tests/SIT/cases/features/kv_pool/test_qwen38_27b_w8a8_mxfp8_dram_a5.py

# Qwen：单独选择一个后端，可将 mooncake 换成 memcache。
ASCEND_RT_VISIBLE_DEVICES=2 pytest -sv \
  tests/SIT/cases/features/kv_pool/test_qwen38_27b_w8a8_mxfp8_dram_a5.py -k mooncake

# DeepSeek-V4.1：Memcache，占用八张卡。
pytest -sv tests/SIT/cases/features/kv_pool/test_dsv41_flash_fp8_memcache_a5.py

# GLM5.3：Memcache，占用八张卡。
pytest -sv tests/SIT/cases/features/kv_pool/test_glm53_flash_w8a8_mxfp8_memcache_a5.py
```

各用例默认模型路径见对应 Python 文件。28 环境的 GLM 权重实际位于
`/home/weight/GLM-5.3-Flash-w8a8-mxfp8/dir`，当时验证使用该路径；
在其他环境执行前需确认模型路径与实际目录一致。
