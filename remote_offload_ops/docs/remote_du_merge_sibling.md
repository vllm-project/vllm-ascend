# Pool DU 生产基线：L2 预取与 sibling 并行

**部署补充：** 以下 L2/sibling/Commit 优化自身只需更新 Pool；当前版本另外加入
[CPU miss plan v2](cpu_miss_plan.md)，此次整体升级还必须更新客户端 Torch extension、普通及 C8 OPP并重新建链。
归并多写 CPU 私有来源 tag，最终分类同时生成 routes；原 classify 计时包含此工作。

## 1. 当前唯一生产路径

- [x] CPU 私有 token→slot flat 索引；不使用哈希或有序 residency 扫描做分类。
- [x] 两次 MergePair 内固定 `__builtin_prefetch(index+token,0,2)`。
- [x] 每个主 worker 固定一个持久化 SMT sibling，分工完成两次 MergePair。
- [x] 最终 union、hit/miss、slot 分配、gather、Commit 仍由主 worker 完成。
- [x] 删除扫描回退、预计算 slot、TopK/merge/index 预热 probe 和跨层预测的生产代码。
- [x] 删除上述编译开关与 sibling 启停选项，保留 CPU 部署参数与最小计时。
- [x] payload/metadata/completion 一次链式提交，仅末条 strong-order completion 带 SIGNALED。
- [x] Commit 只更新 miss 的双向映射，移除不再被读取的有序 residency 重建。
- [x] 回包链/Commit 修改：21项 Pool 回归、13项 LISSend workload、5项 overlap 测试通过；WQE 构造通过配套真实 URMA header 的语法检查。
- [x] 本地 19 项回归通过，ARM64 汇编确认保留 `pldl2keep`。
- [ ] 清理后的版本在服务器复核端到端；先前优化收益不能代替本次部署验证。

## 2. 已测收益与结论边界

以下为用户服务器回报的近似值，不是重新解析原始 CSV，也没有补写未记录的样本数：

| 实验 | 观察结果 |
| --- | --- |
| MergePair 预取 locality=1 | classify 约 110–120μs |
| 改为 locality=3 | classify 约 70μs |
| 改为 locality=2 | classify 约 60μs |
| 使用历史 union 做跨层预测 | 收益不明显，不纳入生产路径 |
| sibling 并行第二次 MergePair | 用户确认仍有十几 μs 收益，纳入生产路径 |

后续曾报告 90–100μs 并怀疑代码回退，用户已确认前后 miss=100/400 不同，不能直接比较。
不把 sibling 的十几 μs 与上表 60μs 直接相减来推导最终时延。曾观察到约 140μs 的
端到端暴露时间，也不等同于 ClassifyUnion 或当前版本的最终端到端时延。
更早的预计算实验见 [历史归档](remote_du_warmup_results.md)。

## 3. 每请求执行流程

```text
主 worker：发布 helper 任务 → MergePair(q0,q1)＋L2 预取 → 等 helper → 最终 union/classify → 分配 slot
helper：                  MergePair(q2,q3)＋L2 预取 → 发布结果
```

两路使用同一 MergePair，各写现有 merge_ 的一个半区；不增加 TopK 或归并结果拷贝。
helper 只读取 TopK、提示预取 flat 索引、写归并结果和长度，不修改 residency、marks、misses。
最终分类仍真实读取 tokenSlots[token]；索引和 Commit 语义不变。Commit 后不再保存历史 union
或发起下一层预测预取，相关历史缓冲也已删除。

helper 仅在 Session 初始化创建，忙轮询，不逐请求建线程或分配内存，不使用 notify/sleep。
主线程 release 发布任务，helper acquire 后读取；helper release 完成，主线程 acquire 后
消费结果。控制描述符和完成标记按 128B 分隔。每 worker 最多一笔 helper 任务，复用前等待完成。
关闭时先结束主 worker，再停止 helper，避免主线程 Wait 时 helper 提前退出。
新 mailbox 是 CPU 私有普通内存；没有改变 URMA 地址、command/reply/completion、
generation/APPLIED、NPU schema 或 GraphEx 流与 placeholder。

原有 `--du-classify-timing` 仍只有两次时钟读取：包含提交、两路归并、等待和最终分类，
不包含 slot 分配及 Commit。关闭计时也执行相同算法。`--du-overlap-csv` 和 perf 支持保留。
需要细分时使用新增的 `--du-classify-detail`，阶段定义见[Classify内部细分](remote_du_overlap.md#31-classify内部细分)。
SMT 共享资源、helper 忙轮询、并行后预取提前量缩短都可能影响收益，仍需看 reply/Consume wait。

## 4. 编译与绑核

只重编并重启 Pool，无需重编客户端、NPU 算子或 hcomm：

```bash
bash test/urma_mock_pool/build.sh
```

需要 perf 符号时使用 `PROFILE=1`；它不增加算法计时。
以下环境变量已不再读取，请从旧启动脚本中移除：
`DU_FLAT_LOOKUP`、`DU_INDEX_PREFETCH`、`DU_PRECOMPUTE_SLOTS`、`DU_NEXT_LAYER_PREFETCH`。
生产没有开关回退路径，历史实验需使用对应旧 commit。

Pool DU 必须给出主 CPU 列表 `--gather-cpus`。每个主 worker 默认 sibling=主 CPU+1，
符合当前服务器的配对；初始化仍核对真实拓扑和 affinity。
`--du-sibling-cpus` 仅覆盖绑定列表，不再是启停开关。省略它不会关闭 helper。
主列表长度与 `--gather-threads` 一致，至少覆盖实际 `--du-workers`；
显式 sibling 列表长度必须等于实际 worker 数。

当前机器主 CPU 为 4,6,…,66 时，在原 Pool 命令中使用：

```bash
--du-concurrency 2 --du-workers 32 --gather-threads 32 \
--gather-cpus "$(seq -s, 4 2 66)"
```

自动使用 5,7,…,67，也可显式追加 `--du-sibling-cpus "$(seq -s, 5 2 67)"`。
这是 32 个主线程＋32 个 helper；poll 不应与这些物理核重叠。
拓扑不同的机器必须指定正确列表；不静默退化为未绑核性能运行。
纯 CPU 单测允许主辅均不绑核，但不用于证明 SMT 性能。

启动日志固定包含 `residency_lookup=flat prefetch_locality=2 merge_sibling=1`。
对应的 `CPU_PLACEMENT role=du/du_merge` 应显示相同 siblings 集合、不同 effective CPU。
初始化失败先查看 `REMOTE_DU init failed: ...`；它会被外层包装成 raw UB exchange failed，
不代表客户端协议需要重新编译。

## 5. 功能验证与历史版本

```bash
python3 -B -m unittest discover -s test -p test_remote_du_replay.py
```

生产测试默认经过真实 sibling helper，逐项比较参考算法的 hit/miss、destination、
owners、656B payload；覆盖空 cache、最大 union、跨轮淘汰、1/16/32 主 worker、
双上下文、1/4 层、计时开关和停止重建。原离线 reference/replay 保留，不是线上算法选择。

历史恢复点：`1b0e26cf3` 为预热 probe，`82694e9cb` 为跨层预测，
`60654f256` 为可选 sibling A/B。这些实验接口已从生产删除，但可由 Git 恢复。

## 6. 回包链与精简 Commit

```text
整组 Prepare → 整组 Gather → 一次 post [payload → metadata → completion]
                         → 只等末条 CQE → Commit → 释放 context
```

| WQE | place_order | comp_order | complete_enable |
| --- | --- | --- | --- |
| payload（零 miss 时省略） | 1：relax | 1 | 0 |
| metadata：header/offsets/records | 1：relax | 1 | 0 |
| completion：8B generation | 2：strong | 1 | 1 |

设置依据是配套 `hcomm-a5` 的 `HostCpuUrmaChannel::UrmaPostJettySendWr` 与公开 URMA
header：SIGNALED 只决定是否报告成功 CQE，不是写入顺序屏障。末条使用 strong placement，
所有条目启用 completion ordering；此链仅包含 WRITE，不使用针对 READ/atomic 的 fence。
每条链一次 `urma_post_jetty_send_wr`，Poll 仍独占同一个 jetty/SQ/CQ，G0/G1 使用独立
reply 源区和 cookie。不改注册 VA/GVA、wire、NPU schema 或 GraphEx 编排。

末条成功 CQE 之前，整条链的源数据都不可改写，Commit/Finish 也不提前。
链式 post 失败可能已有前缀 WQE 在途；发生提交失败、异常 CQE 或无法 drain 时终止 Pool，
不尝试释放仍可能被 DMA 访问的注册区后重连。正常停止仍等待末条 CQE，原有5秒退出
drain 上限保留。设备端 completion 的可见性与正确性仍须在真实机器多轮验证。

Classify/Allocate 算法不变。Commit 保留逐 miss 的旧 token 映射清除、新 token→slot、
slot→token 更新，以及 free/victim hand、marks 清零与 committed generation 发布；
删除 `residents_`、`next_` 和全表归并。S=8192 时每 request/layer 少两份64KiB表。
这里只减少无用工作，**没有把 Commit 提前到网络传输期间**；不能把节省的 Commit 时间
直接从同轮 Consume wait 中扣除。

只需重编、重启 Pool，原参数不变，启动日志新增：

```text
reply_chain=tail_signaled commit=miss_only
```

CPU 回归覆盖 WQE 顺序/flags/GVA、零 miss 与400 miss、多 worker、多层淘汰、CQE 延迟及
源区不提前复用；替身测试不证明硬件 strong-order 行为。服务器先以原 LISSend 功能命令
验证多轮 KV/SFA，再比较相同真实 miss 数下的 Consume wait 和 msprof。目标仍为暴露窗口
从约140μs降至110μs以下，目前不宣称已达到。

`completion_post_us` 现在记录整条链的 post 返回时刻，比旧版“payload/metadata 各自
CQE 之后才 post completion”更早；比较新旧服务时长以 `completion_cqe_us-accepted_us`
和 NPU 实际等待为主，不能把 completion post 提前量当成数据提前到达的收益。
