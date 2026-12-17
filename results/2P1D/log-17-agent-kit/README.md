# 2P1D V3 日志诊断与验证

[下载完整 Agent 执行包](./log17-Agent-Kit.zip)　[阅读操作任务书](./AGENT.md)

解压后先阅读 AGENT.md。包内补丁仅增加诊断日志，不包含传输修复。

# 交给执行 Agent 的任务 | log-17，2P1D，V3

你负责执行排查、在隔离副本修正已证实的问题、验证并交付证据。先读完整文件。无需重复撰写原理报告。压缩包不含已验证的传输修复。无设备时完成离线步骤并明确阻塞点。不虚构运行结果。

## 0. 已知条件与判定目标

- 上次日志 https://github.com/wyb2939/vllm-ascend/tree/op_access/results/2P1D/log-17 。历史摘要见 baseline.json。old 为 BF16，new 为 INT8 C8-PTH 加 V3 150%。两组都出现传输失败。不能用两者差值评价补丁。历史 64 并发 D 端最多运行 47、最多等待 18，状态池峰值 99.82%，注意力峰值 24.53%。先查正确性，再查容量。
- 四轮 D 每轮 522 条传输失败记录，涉及 261 个不同请求 ID。BF16 主要异常由 74 和 4 个块号做相邻差分复现。INT8 只确认长度不等。Mamba 组、MTP 预留、重算均为待验证假设。异常发生在本次 batch_transfer_sync_read 前。
- 现场以实际加载代码、运行参数为准。历史 Qwen3.6-27B-W8A8，2P1D，各 TP2，MTP3，前缀缓存开，D 最大序列数 64、批量 Token 预算 4096、max_model_len 73728。历史参数用于复现，不得写入运行时代码。禁止直接删长度检查、强行截断状态块、修改精度掩盖问题或引入新算子。

## 1. 盘点与隔离

在解压目录执行 Bash。保持本次 shell 变量，重开 shell 时恢复路径。只在获准的空闲测试资源上执行。不要停止别人的服务或覆盖原始日志。

```bash
KIT=$(pwd -P)
OUT=$(mktemp -d "$HOME/log17-validation.XXXXXX")
echo "$OUT"
npu-smi info > "$OUT/npu.txt"
python -c 'import vllm_ascend as a;print(a.__file__)'
ps -eo pid,comm | grep -Ei 'vllm|python|proxy'
```

用服务对应的 Python 和工作目录运行导入检查。历史路径为 /vllm-workspace/vllm-ascend。定位实际仓库、两个 P 与 D 启动脚本、代理入口、模型、原压测客户端、输入文件和计量脚本。记录各端提交、未提交修改、vLLM/Ascend 版本、卡号、可用端口、连接器类名及文件路径。保存脱敏配置。找不到时先从历史脚本和服务日志定位，不猜端口、请求格式、模型名。隔离副本须含实际部署的本地修改和编译扩展。不要在现网源码上打补丁。

```bash
# REPO 是已核实的隔离副本绝对路径
cd "${REPO:?请先设置隔离副本路径}"
git rev-parse HEAD > "$OUT/head.txt"
git status --short > "$OUT/status.txt"
M=vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py
cp "$M" "$OUT/hybrid.before.py"
grep -nE 'Different C8|_transfer_kv_cache_all_groups|_compute_transfer_block_ids|C8_MAP' "$M"
grep -nE 'c8_pth_attention_pct|C8 V3' vllm_ascend/core/c8_dual_pool.py
```

历史服务打印 MooncakeHybridConnector，原 V3 规划检查涉及 MooncakeConnectorV1。核实别名、实际类及现场改动，不能直接替换连接器。若运行目录已包含 V3，禁止再应用完整补丁。需要原版时用独立 worktree 从 e4d6b8d7a322900dabde30a12a485ea3ba5de847 创建；若现场基线不同，先核对差异并单独标注。不要把 op_access 分支名当作现场提交证明。

## 2. 保留 150%，只给 D 加日志

```bash
F="$KIT/C8-Mooncake-log17-diagnostic.patch"
git apply --check "$F" && git apply "$F"
grep -n C8_MAP "$M"
python -m py_compile "$M"
```

已存在 C8_MAP 时跳过打补丁。检查失败则停下对照实际函数移植相同日志，不强打。检查通过后用现场原脚本启动隔离的 P0、P1、D 和代理，若已有专用测试 P 只需重启 D。核对进程加载路径和双池数量，保存独立日志。用一轮一目录，文件名采用 prefill0.log、prefill1.log、decode.log、client.jsonl。客户端保留请求 ID、P 端远端 ID 对应关系、输入标识、返回内容、Token ID、首字与结束时间、重试及错误。没有字段就标记缺失。

## 3. 最小复现，先不跑 48/64

1. 用同权重、同 KV 精度和采样参数的本地混部作为参考，确认它能答对。固定温度 0 和种子，限制输出 32 Token。按实际分词后长度构造 65536 Token 或现场允许的长输入，开头放随机码，末尾要求仅返回该码。使用原请求协议，经 PD 代理以并发 1 依次请求冷启动 A、重复 A、独立 B。B 换正文和随机码。记录是否命中缓存、真实路由及响应。确认两路 P 都覆盖，必要时补测。冷启动用新隔离实例，禁止清理共享服务缓存。
2. 在相同输入下另测 BF16 关闭 V3、INT8 未打补丁，区分既有缺陷和新增问题。各端 KV 精度和代码版本必须一致。诊断日志只打印每接收线程前 12 次进入分组逻辑的调用。若没有 C8_MAP，先排除完全命中、健康检查耗尽限额、错误模块或日志路径。
3. 每轮设置 RUN 指向本轮目录，执行以下命令。脚本只统计信号，不自动判定正确性。历史日志文件名可直接传入。

```bash
python "$KIT/scan.py" "$RUN"/*.log > "$RUN/summary.json"
grep -E 'C8_MAP|Different C8|Failed to transfer|ValueError|KV cache transfer for request' "$RUN/decode.log" > "$RUN/trace.txt"
```

## 4. 根据第一条异常选择分支

按 remote_request_id、TP rank、gid 对齐。先看 P_after 与 D 的数量。P_after 是模拟原裁剪规则的长度。两端物理 ID 无须相同，非零不代表有效，空列表需确认是否应跳过。

|现场信号|下一步操作|
|---|---|
|state=True 且数量不等|追踪 P 的 request_finished_all_groups、_compute_transfer_block_ids 与 D 的 update_state_after_alloc、get_unhashed_block_ids_all_groups。记录截断前后 Token 数、实际已算位置、空槽、检查点与 MTP 预留。核对 D 重算最后一个 Token 时是否需要 h(N−1)。另跑仅关闭 MTP 的单变量对照。|
|state=False 且数量不等|检查组顺序、UniformType 包装、每组块长、命中 Token 数与 D 未命中区间。核对 P 的有效后缀与 D 目标是否覆盖相同逻辑位置。|
|长度一致但输出偏离|对比两端实际选中块的 K、V、两组 scale、Conv、SSM 的形状、步长和校验值。D 读取完成后、计算改写前取样。记录有无重算。|
|传输引擎实际被调用且返回失败|再查注册区、地址边界、传输返回码和 RDMA 网络。先区分零传输、命中本地、成功读取或明确重算。|

只修改已证实的分支，先写最小失败测试。按逻辑位置映射，不按列表长度猜测。异常路径应释放资源并返回明确失败或可验证重算，不能把未写块标记为成功。独立保存修复 diff，勿混入诊断日志。若不能确定有效状态槽，停止性能试验，回传匹配失败的首个请求、组、两端列表及缺失证据。

## 5. 正确性门槛

对实际块长 L 测 L−1、L、L+1、长输入、不同前缀交错、重复、取消后重用，覆盖两个 P 与全部 TP rank。比对同精度参考输出及首次分歧位置。不同精度单独记录，不要求跨精度逐 Token 相同。隔离模拟一次读取失败，确认无假成功、无资源泄漏。正常请求传输错误为零、冷请求有可验证的真实读取、随机码全对、无未解释的输出差异及越界才能继续。重算通过不代表传输修复。移除纯诊断日志，重启复验，不把诊断开销计入压测。

```bash
# 仅对本轮已应用且上下文未变的诊断补丁执行
git apply --reverse --check "$F" && git apply --reverse "$F"
```

## 6. 通过后调容量

同一修复版本先跑 INT8 150% 对 100%，再按 records.csv 补齐 BF16、INT8 关闭、紧凑单池。只合并已有 --additional-config 字段，不覆盖其他设置。两端同步配置，启动时核对各自 scheduler/worker。150 意为注意力块数是状态块数的 1.5 倍。100 配置如下。

```json
{"c8_pth_compact_state":true,"c8_pth_attention_pct":100}
```

先 48 再 64。固定输入顺序、相同或独立前缀比例、预热、输出长度和采样窗口。沿用原客户端，明确稳态窗口起止，避开升压与收尾。各组交替至少三轮。每轮记录成功请求数和输出 Token 数除以同一窗口秒数、成功率、TTFT P95、排队、抢占、各池使用率和 denied_checks 首末差。失败和重试单列。没有客户端时间数据不得改用服务端峰值冒充。按轮次报告中位数和范围。

状态压力降低但注意力开始拒绝再试 125%。100% 仍缺状态则先排查回收、MTP 预留和状态组占用，勿直接设低于 100 的非零比例。两池都宽裕才转向算子与带宽分析。吞吐增益超过轮间波动且成功率、延迟无不可接受退化才推荐切换。

## 7. 回传与回退

每阶段回报已完成步骤、证据路径、下一动作。最终交付脱敏配置、日志、summary.json、失败请求的分组对照、复现命令、独立修复补丁与回归结果、records.csv。区分事实、推断和未验证事项。若阻塞，明确最后通过的步骤和需要补齐的数据。结束时仅停止本次创建的隔离进程，保留原服务与输出，不覆盖原仓库。

