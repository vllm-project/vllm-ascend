# L3 内存：独立穿刺与固定工作区

## 生产Pool：TopK直达锁定区＋索引双槽工作区

新增两个独立开关，默认均为`default`，不会默默锁内存：

| 参数 | default | normal | l3 |
| --- | --- | --- | --- |
| `--topk-memory` | 原注册池 | 普通内存command-only MR | L3 mmap的command-only MR |
| `--du-index-memory` | 直接使用DRAM权威索引 | 普通内存双槽快照 | L3双槽快照 |

`--topk-probe-memory`仍只供echo，不要用于真实DU；与生产`--topk-memory`互斥。
生产TopK模式支持Store/selection连接，不分配旧raw mock KV/aggregate区域，
真实KV backing与Host reply buffer保持原分配。`--blocks`不决定该command-only区域大小。
当前只支持单jetty、单poll、`--pipeline-mib 0`；`--du-reply-segments 1|2`仍可使用。

### 固定容量与生命周期

- command保留原8槽布局，逻辑约4.0625MiB，驱动分配向上取整为8MiB。
  MR覆盖逻辑区域，控制面传回实际注册GVA；NPU直接写这里，没有中间TopK拷贝。
- 索引工作区逻辑容量为`concurrency × min(init.batch,16) × 2 × C × sizeof(int32_t)`，
  不乘层数或selection group数量。C=128K、BS16、concurrency=1时16MiB；
  concurrency=2时预留32MiB，不能误当成仍只有16MiB。
- 工作区按job所属worker的LLC域合并分配，每域一个arena；每域向上取2的幂且至少1MiB。
  根据`DU_INDEX_WORKSPACE`及`DU_INDEX_WORKSPACE_TOTAL`核对实际容量。
  sysfs LLC域不保证与厂商驱动锁区一一对应；其它进程的锁区也会消耗容量，失败不回退。
- TopK在poll CPU上分配；索引arena在对应worker域CPU上分配、首次触页，之后恢复分配线程
  原affinity。不改变worker/helper绑核策略。wrapper的auto CPU分配可直接复用。
- 全量token→slot权威副本、owners、marks、routes、KV backing仍在普通DRAM。
  只改变分类查表的数据来源，不改MergePair/ClassifyUnion/分配victim算法。

每个job两个快照记录`State身份（selection group/稳定row）＋committed generation`。
分类前版本吻合直接用，否则整表拷入；辅助merge线程结束后解除快照绑定。
提交仍由原worker完成：用同一miss journal更新当前快照及DRAM权威索引，不整表写回。
下一次命令仍须满足busy/APPLIED；工作区版本不能代替设备消费确认。

v5在selection group最后一个payload层的最终回包CQE之后，poll才发布POST_REPLY任务，
worker把下一有效selection group的相同行索引拷入另一个槽。DU在该阶段先commit再预加载；
GATHER_ONLY不做commit，但包含零payload在内，有前瞻目标时也发布预取任务。
全部后处理结束才发布Done并释放context；Done之后worker不再隐式预加载。
新job/row重排时再次核对身份和版本。
快照复制与权威索引提交使用每state独立锁；预加载使用try_lock，忙则跳过。
分类、KV gather不持这个锁；关闭工作区时不启用这些锁。

注意：这是CPU显式memcpy，不是`__builtin_prefetch`把数据迁移到新地址，也不是DMA。
它不再与本命令未完成的gather/发送争带宽，但仍可能与其它context/进程争抢资源，
并延长本context释放时间；需要同时对比reply_us、total_us和下一命令queue_us。
v3/v4没有selection group前瞻计划，仍能使用固定快照，但切层首次加载通常暴露在Prepare中。

### 编译与逐项验证

仅重编Pool，不需要OPP、Torch extension或hcomm：

```bash
bash test/urma_mock_pool/build.sh
```

在已跑通的Pool启动命令追加参数；使用wrapper时放在`--`之后。
保留已有device/EID、Store、DU ports、worker/poll CPU配置，客户端完全不改。

```text
基线：       --topk-memory default --du-index-memory default
布局对照：   --topk-memory normal  --du-index-memory normal
只锁TopK：   --topk-memory l3      --du-index-memory normal
只锁索引：   --topk-memory normal  --du-index-memory l3
组合：       --topk-memory l3      --du-index-memory l3
```

L3 TopK要求显式`--poll-cpus`，索引要求显式主worker CPU列表（wrapper auto会生成）。
分配器使用`--l3-device /dev/hisi_soc_cache_mgmt`。先单端口小batch验证，再扩8端口；
不要根据整机546MiB直接认为每个端口都能申请上述容量。
需要诊断时追加`--du-classify-timing --du-overlap-csv /tmp/l3-new.csv`，
CSV追加了列，必须用新文件，不能复用旧schema文件。

```bash
python test/analyze_du_overlap.py /tmp/l3-new.csv --per-command \
  --warmup-steps 2 --output /tmp/l3-command.csv
```

重点比较相同IO量下`reply_us/total_us/classify_union_max_us`的p95/p99/max，不能只比p50。
工作区另外记录：

- `index_load_{mean,max}_us`：版本检查和未命中时的整表加载，不包含在classify计时内。
- `index_writeback_{mean,max}_us`：完整Commit（含快照patch、DRAM稀疏更新及marks清理），
  在回包CQE之后，不应加到本命令reply_us上。
- `index_prefetch_prior_{mean,max}_us`：保留历史列名以兼容分析脚本；本版本改为本命令
  CQE之后POST_REPLY阶段的工作区预加载CPU时间，当轮Done前结算，不再归到下一命令。
  它不包含在reply_us中；不要与旧版本的跨轮归属数据混算，建议使用新的CSV文件。
- `index_workspace_hits`：该命令有多少请求命中了有效快照；GATHER_ONLY为0。

上述工作区列在开启classify计时且完整CPU提交被poll观察后才填；关闭/未完成为空，不报假零。
不同请求的最大值不要相加；预加载在本命令回包CQE后，判断收益仍以设备链和Pool尾时延为准。
同机Host回归覆盖真实CPU算法、selection轮换、并发、缩批/row重排及Store原始字节；
本机无L3设备、URMA SDK或NPU，mmap/注册/DMA可见性与尾时延收益须服务器验证。

前两节保留独立穿刺入口；文末提供生产Pool的可选固定工作区接入。
两项实验先分别运行普通内存和L3版本，再组合启用；不要同时改变后归因单项收益。

## 驱动契约与边界

使用 openEuler `hisi_soc_cache_mgmt` 的 `open + mmap(MAP_SHARED, offset=0)`
接口分配新区域，不是对已有 vector 执行 mlock，也不是调用 HHA 清缓存。
参考：[openEuler 驱动合入说明](https://gitee.com/openeuler/kernel/pulls/15910)。
服务器驱动版本、允许的锁定容量、映射属性仍需现场确认。

- 分配线程必须绑定单个 CPU，驱动可能据此选择缓存域；worker/poll 也应在相同域。
- 分配长度向上取 2 的幂，普通对照使用相同分配长度。日志区分 logical/allocation bytes。
- 失败直接报告 open/mmap/注册错误，不自动回退为普通 DRAM。
- L3 总容量 546MiB 不等于一个映射可锁定 546MiB，更不是单个 LLC 域容量。
- 先测小尺寸、单请求，再扩大；不要在有其它业务的机器上一次锁定全部层的索引。
- 没有锁住 CPU L1/L2，也没有保证性能提升；mmap 成功仅说明驱动接受了请求。

## 穿刺一：当前 DU 的 token→slot 索引

扩展现有 `test/run_remote_du_bench.sh`，继续运行生产 `remote_du::Session`。
`--index-memory default` 保持原 vector；`normal`/`l3` 将同一连续 arena 分给各个
request/layer 的 token→slot 表。owners、marks、TopK、KV backing 和算法不变。
索引分配、初始化、输入构造不计入测量；保持原有最终状态、routes、payload 验证。

例如以下 CPU 号需要按本机拓扑替换：主线程 2、worker 4、helper 5。
它们应位于同一 LLC 域，主线程与 worker 不应占同一个物理核。

```bash
for memory in normal l3; do
  bash test/run_remote_du_bench.sh \
    --bs 1 --workers 1 --concurrency 1 --layers 1 \
    --source-capacity 131072 --slots 8192 --union-tokens 3072 \
    --misses 100,400 --warmup 10 --iterations 100 \
    --main-cpu 2 --cpus 4 --sibling-cpus 5 --classify-timing \
    --index-memory "$memory" --csv "tmp/du_${memory}.csv"
done
```

优先对比 `.summary.csv` 中 `group_classify_mean_p50_us`、
`group_prepare_p50_us`、`group_commit_p50_us` 及各自 p95；同时观察完整 `batch_cpu`。
CSV/控制台均带 `index_memory`，重复 normal→l3→normal 排除机器负载漂移。
先读回 `BindAndReport` 的 CPU/LLC 信息，不只看绑核参数。

索引逻辑空间为 `layers × bs × source_capacity × 4B`：128K 时单请求单层 512KiB，
BS16 单层 8MiB。这个首版是一个缓存域上的连续映射，不是跨 NUMA 的每 worker 分片分配。
同一 benchmark 还会分配 `layers × bs × source_capacity × 656B` 普通 KV backing，
不要把这部分内存误算成 L3 用量。`default` 可用于核对原分配方式，但收益 A/B 应比较
`normal` 与 `l3`，避免把 vector→arena 的布局差异算作锁定收益。

### 单独关闭索引预取

设置 `DU_BENCH_INDEX_PREFETCH=0` 后，脚本编译的 bench 会去掉主 worker 和
helper 在 `MergePair` 中的 `__builtin_prefetch(index + token, 0, 2)`。
默认值为 `1`；这是编译期选择，不增加逐 token 分支。生产 Pool 构建默认不变，
`PrefetchMetadata`、下一层状态预取及其它算法步骤不变。
日志、逐轮 CSV 和 summary CSV 均追加 `index_prefetch=on/off` 对应标识。

同一 LLC 上的 BS6/W6 对照（CPU 编号需按实际拓扑调整）：

```bash
for prefetch in 1 0; do
  for memory in normal l3; do
    DU_BENCH_INDEX_PREFETCH="$prefetch" bash test/run_remote_du_bench.sh \
      --bs 6 --workers 6 --concurrency 1 --layers 1 \
      --source-capacity 131072 --slots 8192 --union-tokens 3072 \
      --misses 100,400 --warmup 10 --iterations 100 \
      --main-cpu 2 --cpus "$(seq 4 2 14 | paste -sd, -)" \
      --sibling-cpus "$(seq 5 2 15 | paste -sd, -)" --classify-timing \
      --index-memory "$memory" \
      --csv "tmp/du_${memory}_prefetch${prefetch}.csv"
  done
done
```

每次脚本调用都会重编 `tmp/remote_du_bench`，四组串行运行，不并发重编该文件。
比较 Classify、Prepare 和完整 batch CPU 的 p50/p95，不能仅凭归并阶段变快判断收益。
本地普通内存验证不能替代服务器上的 L3 映射、缓存命中或性能验证。

## 当前验证范围

### 无模块 BTF 时定位 mmap EINVAL

若 `/sys/kernel/btf` 只有 `vmlinux`，且内部函数被内联，先导出服务器实际模块的
`hisi_soc_l3c_do_lock` 反汇编，不猜私有结构体的字段偏移：

```bash
bash tools/inspect_hisi_l3c.sh
```

工具调用 `modinfo`、`objdump`，支持 `.ko/.ko.xz/.ko.zst/.ko.gz`，压缩模块需要对应的
解压工具。输出路径会打印在终端，回传该目录的 `do_lock.asm` 和 `module.txt` 即可。
不会执行 mmap、加载/卸载模块或更改系统配置；解压模块及诊断输出仅保留在独立临时目录，
不提交这些产物。若模块内建或文件不可访问，工具直接报错。

### 已验证范围

- 本地普通内存：实际 DU benchmark 的 W1/W4、多层、miss=0/100/400 校验通过。
- 现有 `test_remote_du_clean.cpp` 生产算法回归通过；Python 语法检查通过。
- 本地没有 Linux L3 设备、URMA SDK 和 NPU；Pool 构建、L3 mmap、URMA 注册、
  DMA 可见性及锁定收益均需在服务器执行以上实验，尚未验证。
