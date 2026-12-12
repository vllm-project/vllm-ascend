# DeepSeek-V4.1-Flash 1P1D 池化测试报告（2026-12-08）

用例文件：[test_dsv41_flash_a5_n11_1p1d.py](test_dsv41_flash_a5_n11_1p1d.py)。
其他模型与历史尝试见[池化验证汇总](README_A5_POOL_VALIDATION_ZH.md)。
服务配置对齐依据为
[PR #24804 的双节点 Pool YAML](https://github.com/lizy124/vllm-ascend/blob/8d122f462d99a0144d96226fa6761cf6ec86cbf5/tests/SIT/cases/models/configs/DeepSeek/DeepSeek-V4.1-Flash-A5-1P1D-Pool.yaml)。

## 测试结论

**当前 Python 用例未通过池化验证；无池化对照组完成。没有有效的池化吞吐量和 A/B 比例，
不能判定 90% 性能门槛是否达到。**

完整模型测试在 2026-12-07 执行，2026-12-08 核对结果并补充最小复现排查。
以下结果对应对齐服务配置后的运行，不与前面的历史尝试混用。
该用例保留八路固定代理和 A/B 对照负载，与 PR 原始 YAML 的请求流程仍有差异；
本次失败不能直接推导为 PR 原始 YAML 无法执行。

## 环境与用例

| 项目 | 实际配置 |
| --- | --- |
| Python 用例 | `test_dsv41_flash_a5_n11_1p1d.py` |
| P 节点 | `195.121.10.26`，八张 NPU |
| D 节点 | `195.121.12.28`，八张 NPU |
| 并行策略 | 两端各 DP8 × TP1，启用 EP8；合计 16 张 NPU |
| 模型 | `/home/weight/DeepSeek-V4.1-Flash-1017`，两端模型配置哈希一致 |
| 仓库基础版本 | `ca2ba6904`，叠加本次 Python 用例与独立 helper |
| 镜像标签 | `nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190` |
| 对齐依据 | PR #24804 的 `8d122f462d99a0144d96226fa6761cf6ec86cbf5` 版本双节点 Pool YAML |
| 存储范围 | Mooncake DRAM，不测试 SSD |

服务配置已对齐以下关键项：

| 配置 | P 节点 | D 节点 |
| --- | --- | --- |
| 池化连接器 | MultiConnector：PD producer + Store producer | MultiConnector：PD consumer + Store consumer |
| Store 加载失败策略 | `recompute` | `recompute` |
| layerwise | 关闭 | 关闭 |
| 执行模式 | eager | `FULL_DECODE_ONLY` 图模式 |
| 推测解码 | DSpark，5 个推测 token | DSpark，5 个推测 token |
| 最大模型长度 | 1,048,576 | 1,048,576 |
| batch token 上限 / 最大序列数 | 5,120 / 16 | 1,024 / 64 |
| 显存使用比例 | 0.90 | 0.92 |
| `HCCL_BUFFSIZE` | 1024 | 1600 |
| Mooncake `global_segment_size` / `local_buffer_size` | 4GB / 5GB | 4GB / 5GB |

两端均设置了以下通信配置，并非缺少其中某一项：

```bash
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
```

最小复现的底层日志也确认读取了 UBoE 配置，并输出
`Set LocalCommRes to: {"version":"1.3"}`。
完整模型原配置未显式提高 `MC_TRANSFER_TIMEOUT`；后续单独验证了 90 秒配置。

## 测试方法与判定标准

1. A 组开启 Mooncake Store，关闭 P 端本地 prefix cache；B 组关闭 Store，开启 P 端本地 prefix cache。
   两组均保留 P→D 传输，D 端本地 prefix cache 关闭。
2. 使用八个固定 P/D 代理配对；小批次补齐为八条请求，使八个 P rank 均参与缓存写入和读取。
3. 正确性请求包含秘密值 `7391`，校验生成答案；通过 R1–R4 请求序列检查缓存行为。
   重复命中检查的预期合计为 131,072 token。
4. 性能输入为 36,408 token，其中共享前缀 32,768 token，输出 1 token。
   性能探针要求合计命中 262,144 token；并发 16，共八轮，丢弃前三轮、统计后五轮。
5. 除命中计数外，检查 P 端 Store 错误日志。出现读取失败即判失败，
   避免 `recompute` 回退后答案正确或 lookup 计数增长掩盖实际缓存加载失败。
6. 两组均有效完成且探针命中量一致后，才比较输入吞吐量，要求 A/B ≥ 90%。

## 完整模型执行结果

| 项目 | A：池化组 | B：本地缓存对照组 |
| --- | --- | --- |
| 服务启动 | 两端已启动并进入请求阶段 | 两端已启动并完成测试 |
| 正确性与命中阶段 | 检测到 Store 读取错误，中止 | 通过 |
| 重复命中量 | 无完整有效结果 | 131,072 token |
| 性能探针命中量 | 未完成 | 262,144 token |
| 性能采样 | 未完成 | 八轮完成，统计后五轮 |
| 输入吞吐量 | 无有效结果 | 497,524.6 token/s |
| P / D 驱动退出码 | 1 / 0 | 0 / 0 |
| 整体判定 | 失败 | 对照测量完成 |

D 端池化驱动退出码为 0，仅表示其等待和清理流程结束，不代表 A 组通过。
失败发生在 P 节点内部的 Store 跨卡读取阶段，尚无证据将其归因于跨节点 P→D 链路。
本地缓存对照完成，说明基础模型与 PD 链路能够执行这套对照负载。

### 完整模型报错详情

以下摘录来自对齐配置后的同一次运行。时间保留日志原值；省略了完整 key 哈希、
大段 block ID 和重复错误，不将不同层次的日志顺序当作已证明的因果关系。

**1. 服务已启动，失败由测试日志检查触发。**

实际调用栈为：

```text
measure()
  -> run_pool_hit_sequence()
     -> R1: _generate(prompt_a)
     -> snap1 = snapshot_metrics(runner)
        -> runner.get_metrics()
           -> runner.assert_no_store_errors()
AssertionError: Store transfer error in /home/c00893695/n11-1p1d-aligned.rp3Agv/pool/node-0/rank-1.log: Failed to get
```

`run_pool_hit_sequence()` 之前还执行了秘密答案正确性请求，因此这里的 R1 并非整个进程的第一批请求。
日志检查扫描此前累积的内容，不能仅根据断言位置断定所有错误都由 R1 这一批请求产生。
可以确定的是：R1 返回后第一次采集命中快照时，检查发现已有 Store 读取错误；
尚未完成 R2/R3 的命中断言，也没有进入有效性能采样。
这次退出是测试主动判失败，不能表述为“模型加载失败”或“服务一启动就崩溃”。

**2. P 端批量缓存读取失败，涉及多个 rank。**

```text
(Worker_DP1_EP1 pid=563891) ERROR 12-07 11:25:20 [mooncake_backend.py:815] Failed to get 128 keys out of 128. error_codes=[-800, -707]. Check key existence and memory state.
(Worker_DP1_EP1 pid=563891) ERROR 12-07 11:25:20 [kv_transfer.py:1387] Failed to load blocks. failed_count=128
```

在 P 端 `rank-1.log`、`rank-4.log`、`rank-5.log`、`rank-6.log`、`rank-7.log`
各检索到一条 `Failed to get`；rank 0、2、3 未检索到该标记。
这里的 128 表示该次批量读取的 128 个 key 全部失败，不代表只有一个 key 或单个 rank 出错。
同段日志中还出现 `BatchGet failed ... LEASE_EXPIRED`，说明存在租约过期状态；
目前没有证明租约过期是首因，还是通信迟滞后的后续现象。

**3. Hybrid 请求的 KV 加载失败，但 HTTP 200 不能证明池化成功。**

```text
[pool_worker.py:1679] KV load failed for hybrid request ... Skip invalid-block fallback to avoid scheduler crash.
[mooncake_hybrid_connector.py:1610] Delaying free of 152 blocks for request ...
POST /v1/completions HTTP/1.1" 200 OK
```

以上为日志节选，`...` 省略请求 ID。日志说明缓存加载失败后仍可能观察到请求返回；
不能仅凭 HTTP 200、答案正确或 lookup 命中计数增长判定缓存数据已成功加载。
本用例因而增加错误日志检查。对于该条失败请求最终实际采用了哪种恢复路径，
当前未逐请求追踪，不将其直接认定为已成功回退重算。

**4. 同一 P 节点内不同 Store engine 的自动建链超时。**

`rank-1.log` 中底层错误摘要如下，所有地址均位于 26 节点：

```text
Connect prefetch GetRemoteMem/Import failed.
peer:195.121.10.26:20755, timeout=33064 ms
Exchange endpoint info failed.
HixlCSClientConnect failed, timeout:33064 ms
Failed to connect client, remote_engine:195.121.10.26:20755, timeout:33064 ms
Failed to auto connect, local_engine:195.121.10.26:20153, remote_engine:195.121.10.26:20755, timeout:33064 ms
Failed to auto connect before TransferSync
```

这段证据将至少一条失败通路定位在 P 节点内部：建立连接时交换远端内存信息或导入信息失败，
随后无法在传输前完成自动连接。日志没有给出足够证据区分网络可达性、设备链路、
SDK 并发处理或资源限制，不能仅凭 `timeout` 就认定为某个网口配置错误。

**5. 超时预算警告和退出后的清理错误应分别看待。**

初始化阶段存在以下警告摘要：

```text
MC_TRANSFER_TIMEOUT (30s) does not cover the Ascend transfer budget
ASCEND_TRANSFER_TIMEOUT (33064ms) is retried up to 2 times
the outer deadline must be greater than 67s
Raise MC_TRANSFER_TIMEOUT or lower ASCEND_TRANSFER_TIMEOUT.
```

这是明确的超时预算不匹配风险；本次完整模型配置保留了默认 30 秒。
后续最小复现提高到 90 秒仍失败，说明不能把这条警告视为全部问题的唯一解释。

P 端日志还记录到停止进程阶段的 `AsyncLLM output_handler failed`，主驱动最后输出
`ERR99999 UNKNOWN applicaiton exception`。结合最终调用栈，主驱动的直接退出原因是
Store 错误检查断言；这些尾部错误不应取代此前读取失败和建链超时的排查优先级。

## 最小复现与环境变量排查

在 26 节点使用同一镜像创建临时容器，不加载模型，直接调用 Mooncake API。
每个进程使用一张 NPU，同时创建 PD 用 TransferEngine 和 Store 独立引擎；
使用批量 put/get 接口，读取后核对数据。每个测试块为 512KiB，分为两个缓冲。
批量矩阵测试统一设置 `MC_TRANSFER_TIMEOUT=90`，其余通信配置使用上文三项。
镜像内读取到 `mooncake-transfer-engine-npu` 版本为 `0.3.14.post1`。

| 测试条件 | 观察结果 |
| --- | --- |
| 两卡、每卡 128 个块 | 通过，数据校验正确 |
| 八卡、每卡 1 个块 | 通过，数据校验正确 |
| 八卡、每卡 128 个块，各 rank 使用独立 key | 失败，批量写入返回 `-800` |
| 八卡、每卡 128 个块，各 rank 使用相同 key | 失败，批量写入返回 `-800` |
| 八卡批量，增加 `ASCEND_THREAD_POOL_SIZE=1` | 首轮通过，独立 key 复测及相同 key 测试失败 |
| 八卡批量，增加 `TEST_MF_TRANSPORT_FULL_MESH=1` | 首轮通过，独立 key 复测失败 |

最小复现底层出现 `HixlBatchPut`、`aclrtSynchronizeStreamWithTimeout`、
`507046 / stream sync timeout` 和 `NOTIFY_WAIT` 超时。
其失败点是批量写入；完整模型观察到的是缓存读取失败及建链超时。
二者都指向底层传输路径，但尚未证明是同一个具体缺陷。

原配置日志还提示：`MC_TRANSFER_TIMEOUT=30s` 小于 Ascend 传输及重试所需的约 67 秒预算。
提高到 90 秒后最小复现仍有失败，因此该超时预算问题不能单独解释全部故障。
减少线程数和开启 FULL_MESH 均未稳定解决问题，不能记为有效修复。

### 最小复现报错详情

独立 key 场景 `stress-unique/worker0.log` 中，批量写入超时后返回传输失败：

```text
E1208 01:42:27.287010 402 transfer_task.cpp:1021] Failed to complete transfers after 60000 milliseconds for batch 187652139711824
E1208 01:42:27.287842 402 client_service.cpp:3681] Operation for key unique-0-4 failed: TRANSFER_FAIL (Transfer 0 failed)
```

该轮各 rank 的 put 返回结果中，rank 0 有 35 个 `-800`，rank 3 有 12 个，rank 7 有 31 个；
其余返回值为 0。测试在写入结果校验处报 `AssertionError: [-800]`，没有继续执行读取校验。
因此该失败轮应记为“批量 put 失败”，而不是“get 校验失败”或“数据值校验错误”。

同一进程的底层 plog 记录了更早发生的设备流等待超时。以下为字段摘录：

```text
2026-12-08-01:41:38.259.748 SynchronizeExecutedTask:
  Stream synchronize timeout, device_id=0, stream_id=49, timeout=10000ms.
2026-12-08-01:41:38.266.315 PrintStreamTimeoutSnapshotInfo:
  stream_id=49, task_id=1, taskType=14 (NOTIFY_WAIT), NotifyId=4.
2026-12-08-01:41:38.266.322 PrintStreamTimeoutSnapshotInfo:
  stream_id=47, task_id=1, taskType=14 (NOTIFY_WAIT), NotifyId=6.
2026-12-08-01:41:38.266.408 rtStreamSynchronizeWithTimeout:
  ErrCode=507046, desc=[stream sync timeout], InnerCode=0x7030010
2026-12-08-01:41:38.269.158 BatchTransferDeviceSync:
  ErrorNo: 103901
  aclrtSynchronizeStreamWithTimeout failed, kernel=HixlBatchPut, list_num=28, slot=4
```

该进程通过 `ASCEND_RT_VISIBLE_DEVICES` 仅暴露一张物理卡；plog 中的 `device_id=0`
是进程内设备编号，不能把所有 worker 的 `device_id=0` 都当作物理 0 号卡。
`NOTIFY_WAIT` 表示设备流在等待通知时超时；当前日志不能证明通知未完成的最终原因。
`103901` 出现在 HIXL 对底层 ACL 调用失败的报告中，`507046` 则直接对应这里的流同步超时。

本次存在多个不同层次的时间限制：底层同步日志为 10 秒，完整模型建链日志为 33,064 毫秒，
最小复现批量任务报 60,000 毫秒，而环境配置的 `MC_TRANSFER_TIMEOUT` 为 90 秒。
这些值来自不同接口和层次，不能假定设置 90 秒就会同时覆盖所有内部等待。
其中 60 秒任务超时的具体配置来源尚未追踪，报告不将其解释为环境变量已生效到该接口。

线程数和 FULL_MESH 调整后均出现首轮通过、复测失败，说明当前复现具有不稳定性；
现有样本不足以计算失败概率，也不足以把并发规模直接认定为最终根因。

## 原因判断与证据边界

- 已将失败缩小到不依赖模型的八卡批量传输场景，需继续排查 Mooncake/HIXL 和设备通信路径。
- UBoE、LocalCommRes 1.3、CCU_SCHED 均已配置，目前没有证据证明缺少某个必需环境变量。
- 小规模测试通过不代表所有卡对或批量路径均正常；现有证据不能区分 SDK 缺陷、链路问题或资源配置限制。
- 本地 Python 保留八路并发与 A/B 负载，未等价复现原 YAML 的单代理请求流程和 AISBench 长输入负载。
  PR 作者反馈原 YAML 可执行，与本次变体失败并不矛盾。
- 后续应对比作者的 Mooncake、CANN、驱动及链路配置，并在相同请求流程下复测。
  当前不能宣称已定位最终根因，也不能宣称存在稳定规避方法。

## 结果与日志位置

以下均为服务器路径：

| 位置 | 内容 |
| --- | --- |
| 两端 `/home/c00893695/n11-1p1d-aligned.rp3Agv/` | 对齐配置后的启动脚本、节点日志和退出码 |
| 26 上述目录的 `control/result.json` | 无池化对照组有效测量结果 |
| 26 上述目录的 `pool/node-0/rank-*.log` | P 端 Store 读取失败日志 |
| 26 `/home/c00893695/store-env-probe.aqTUsD/` | 最小复现脚本、各场景 `summary.json` 和 worker 日志 |
| 最小复现目录的 `native-logs/` | 排查时保存的底层 plog |

临时最小复现容器已删除，清理后确认八卡均无运行进程。
此次报告不将尚未完成的测试或单次偶然通过计为通过结果。
