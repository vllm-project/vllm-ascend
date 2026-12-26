# 固定 Miss 数的 CPU Gather 实验

使用真实 Host Store 和共享 Gather 测量连续区间重载的开销，运行时无需 NPU。

## 输入与算法

- `H` 为 resident slot 数，默认 12,288；`M` 为每请求真正不在 resident 的 token 数，
  默认 300。`C` 为 source capacity，默认 131,072。
- hit density 是 **H 个 slot 中本轮需要保留的 hit 的比例**，不是 TopK 命中率或
  CPU cache 命中率。默认 0.18/0.24/0.30。
- 在 ring hand 和 hand+H/2 两个候选起点，扫描至包含 M 个可替换 slot；选择较短区间，
  相同长度再比较目的 WR 段数。区间内受保护 hit 保留原 slot，但需要一起重新发送。
- 区间长度 `L = M + reload`；不覆盖区间外 slot。ring 跨尾时至少分成两段。
- `uniform` 随机分布；`clustered` 在两个候选前方各放一簇，是明确的压力分布，
  不代表模型实测分布。每层／每轮变换输入，不反复只搬同一个热列表。

同一输入配对三路，并随机交错执行：

| 模式 | 搬运 token | 用途 |
| --- | --- | --- |
| `miss-only` | M 个真实 miss | 当前只搬 miss 的基线 |
| `interval-dst` | L 个，目的 slot 顺序 | 连续目的区间的候选路径 |
| `same-token-source-order` | 同一批 L 个，按源地址排序 | 区分增加数据量和源访问顺序的影响 |

第三路仅是 CPU 源局部性对照；如果改变输出排列，真实发送前还需要重排／路由，不能把
其 Gather 收益直接当作可部署的免 Scatter 收益。`wr_runs` 也只是连续 resident extent
假设下的目的段数；本实验没有改分配器，没有提交真实 WRITE。

## 运行

先用小规模确认字节及路由校验：

```bash
bash test/run_remote_du_bench.sh --experiment interval-gather \
  --bs 1 --workers 1 --concurrency 1 --layers 2 \
  --source-capacity 8192 --slots 4096 --misses 100 \
  --hit-densities 0,0.24 --patterns uniform,clustered \
  --warmup 1 --iterations 3 --csv tmp/interval-smoke.csv
```

服务器目标配置：

```bash
bash test/run_remote_du_bench.sh --experiment interval-gather \
  --bs 16 --workers 7 --concurrency 1 --layers 4 \
  --source-capacity 131072 --slots 12288 --misses 300 \
  --hit-densities 0.18,0.24,0.30 --patterns uniform,clustered \
  --pipeline-mib 0.5 --warmup 5 --iterations 30 \
  --main-cpu <POLL_CPU> --cpus <7_WORKER_CPU_IDS_COMMA_SEPARATED> \
  --backing-dir /dev/shm --store-numa-node 0 --store-thp madvise --prefault on \
  --csv tmp/interval-b16-m300.csv
```

默认 Store 数据约 `4 × 16 × 131072 × 656 = 5.50GB`，另有元数据和 Gather 工作区。
Store 创建、逐页 PUT、绑定、预触及输入构造都在计时外。确认 `/dev/shm` 剩余容量；
`--backing-dir` 是父目录，程序创建独立临时子目录并在退出时清理自己的文件。
`--store-thp madvise` 只表示请求 THP，不等于实际映射全部为 2MiB 页；须另查 smaps。
默认 backing 使用系统临时目录、THP default，适合本机功能检查。

本实验一个 command 最多 BS16。先保持 worker 数、绑核、NUMA、THP、预触一致，再改变
M=100/300/400/500 或 BS=1/7/16。`--pipeline-mib` 在这里只配置生产 Gather 的分段，
**没有网络发送重叠**，不能拿它直接报告真实 URMA pipeline 收益。

## 结果口径

`*.csv` 是逐层逐轮结果，`*.csv.summary.csv` 和 `*.csv.summary.txt` 是紧凑摘要。

- `plan_us`：两候选扫描及计划构造；`source_prepare_us`：源页寻址和可选排序；
  `submit_us`：生产 Gather Begin／offset 发布准备；`gather_us`：Publish 至 Ready。
  不把规划开销藏入计时外；三路共享规划时间，不能重复相加。
- `gather_window_us`：worker 活动跨度；`max_task_us`：最慢的生产 128-token 小任务，
  不是最慢 worker 的整轮累计时长。
- interval 两路的 `actual_GBps = L × B × 656 / gather_time`；miss-only 用 M 而非 L。
  `useful_GBps = M × B × 656 / gather_time`。后者才反映同样真实 miss 工作的效率。
- CSV 的 M/L/reload 为每请求计划数量，`gather_tokens` 和 `payload_bytes` 才是该模式
  的整批实际搬运量；miss-only 的 L/reload 仍记录配对的区间计划，不表示它重载了 hit。
- 同时看 `reload`、`actual_interval_density`、源页数、源连续段数、目的 WR 段数，以及
  配对的 `interval_minus_miss_us`、`dst_minus_source_order_us` 分位数。
- 同一输入三路会共享 CPU cache。摘要中的 `first_exposure_*` 只统计该输入第一路，
  三种模式平衡轮换；必须同时看这组结果，不能仅凭后两路的热缓存带宽推断 DRAM 收益。
- Gather 逐 token 的 656B 内容，以及 hit 原 slot／miss 安装约束必须通过；不要求两种
  算法产生相同物理 slot，也不把 CPU 检查当作设备 Scatter／mirror 正确性证明。
