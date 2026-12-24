# Host SDMA H2D 性能测试

在 x86 Host 上分别测量 CPU Gather、H2D 及二者重叠后的耗时。
测试复用生产 KV Store、Session、Worker 和共享 SDMA 传输模块，固定 Miss 计划。
独立基准负责 ACL 初始化、整块 HBM 分配和回读校验。共享传输模块借用当前设备上下文，
管理锁页源区、专用流和每组尾事件。汇总的 `buffer_bytes` 记录设备分配大小，回包的
Completion 槽只占设备空间，其源数据直接取自 Host 响应头的 Generation。
五种模式均跳过 DU 分类。接入业务时请使用 [Host SDMA 库](../../../host_offload/host_sdma.md)。

## 准备与编译

从算子仓根目录执行。需要 Linux、C++17、CMake 3.18+、Python 3.8+（仅标准库）及与驱动匹配的 CANN。
先加载目标机的 CANN 环境，确认 `ASCEND_HOME_PATH` 下有 `include/acl/acl.h` 和 `lib64/libascendcl.so`。

```bash
src=microbench/offload-components/sdma
cmake -S "$src" -B tmp/sdma-build -DCMAKE_BUILD_TYPE=Release
cmake --build tmp/sdma-build --parallel 2
tmp/sdma-build/sdma_bench --help
python3 "$src/run.py" --matrix smoke --dry-run
```

`--dry-run` 仅打印命令，不要求已编译，不查询设备或写结果。正式运行前用 `npu-smi info` 确认空闲卡，
用 `lscpu -e=CPU,NODE,SOCKET,CORE,ONLINE` 核对拓扑和允许使用的核。只在已分配的空闲资源上运行。
包括 gather 在内的五种模式均初始化 ACL 和分配锁页内存、HBM。BS32 默认 KV Store 约 2.56 GiB，
另需 Host 和 HBM 回包区、校验内存及页表等。确认 `TMPDIR` 所在文件系统有足够空间。

## 15K Token 测试配置

[16 卡实测结果与绑核表](../../../prof/sdma-15k-360b/README.md)使用每卡 30 个请求、每请求 500 个 Miss、360 B/Token。
默认构建为 656 B/Token，直接运行同样的请求数会搬运更多数据。

复测时，在 **单独的测试源码副本** 中将 [Store](../../../host_offload/remote_kv_store.h) 和
[回包协议](../../../aiv_urma/remote_du_protocol.h) 的 `kTokenBytes` 同步设为 360，
将 [Store 日志](../../../test/remote_du_interval_gather.h) 的 `token_bytes=656` 改为 `token_bytes=360`，
再按上节命令从空构建目录编译。仅修改日志或指定 `--bytes` 不会改变 pipeline 的 Token 布局。
本节直接使用原生程序，避免 Python 脚本按默认 656 B 计算 Payload 和匹配历史带宽。

以下是本次 0 号卡的进程参数。用实际分配的卡和 CPU 编号替换示例值，确保每个进程有独立的输出文件。
每卡 6 核时将 Worker 数改为 5，两组核号分别改为 `32,33,34,35,36` 和 `272,273,274,275,276`。

```bash
printf 'pipeline 500 2048\n' | taskset -c 37 tmp/sdma-build/sdma_bench \
  --mode sweep --device 0 --bs 30 --workers 3 --cpus 32,33,34 --sibling-cpus 272,273,274 \
  --submit-cpu 37 --runtime-cpu 277 --source-capacity 131072 \
  --warmup 30 --iterations 100000 --samples 1 > tmp/card0.log
```

汇总行应有 `bytes=5400000`、`h2d_bytes=5821072`、`segments=4`、`verified=1`。
检查每卡有 100,000 条连续编号的 `sample`，对 `elapsed_us` 升序排序，取第 99,000 个值。
上面的命令仅运行一张卡。归档实测另在测试构建中协调 16 个进程同步起跑和结束后的补跑，
保持采样窗口内 16 卡并发。单进程命令本身不包含多卡协调。

## 运行默认矩阵

以下假定可用逻辑卡号为 0。脚本串行启动子进程，每项独立初始化，默认预热 5 轮、正式测量 50 轮，
单项超时 300 秒（可用 `--timeout` 调整）。每次指定新的输出目录，避免覆盖前次结果。

```bash
device=0
python3 "$src/run.py" --device "$device" --matrix smoke --output tmp/sdma-smoke
python3 "$src/run.py" --device "$device" --matrix basic --output tmp/sdma-basic
python3 "$src/run.py" --device "$device" --matrix full --output tmp/sdma-full
python3 "$src/run.py" --device "$device" --matrix workers --output tmp/sdma-workers
```

| 矩阵 | BS | 每请求 Miss | 主 Worker | 分段 KiB | 模式 | 项数 |
|---|---|---|---|---|---|---:|
| smoke | 16 | 400 | 7 | 512 | 全部 | 5 |
| basic | 1、4、8、16、24、32 | 100、400、1000 | 7 | 512 | 全部 | 90 |
| full | 同 basic | 100、200、300、400、500、1000 | 7 | 512、1024、2048、4096 | 三种回包 | 432 |
| workers | 16 | 400 | 1、2、4、7、8、16 | 512 | gather、serial、pipeline | 18 |

### 批量运行回包测试

`--sweep` 按 BS 和 Worker 数分组，每组启动一个进程，适用于 `ready_write`、`serial`、`pipeline`。
完整矩阵只需启动 6 个进程。各组复用 ACL 上下文、传输资源和只读 KV 页，每项重新创建 Session、
设置保护区、预热并回读校验。该方式与逐项独立启动的缓存及调度状态可能不同，比较时应注明运行方式。

```bash
python3 "$src/run.py" --device "$device" --matrix full --sweep --output tmp/sdma-full-sweep
```

输出的 `cases-N.txt` 是各进程的标准输入，每行依次为模式、每请求 Miss 和分段 KiB。
`--timeout` 此时对整个进程生效。进程报错、样本缺失或校验失败时整组不计入统计，可按 BS 单独重测。
对每请求源容量 131072、7 个 Worker 且 Miss 非零的成功回包项，脚本另写 `c7-matrix.md`，
沿用历史 C7 键和有效带宽格式。`repeats=1/1` 表示一次独立运行，轮数见 `summary.csv`。
完整对照需要 432 个不重复的键，不能仅凭输出文件存在判断成功。

默认不指定线程绑定。正式比较时建议选择靠近 NPU 的 NUMA 节点，给每个主 Worker 配一个同物理核的 SMT Helper。
将逗号分隔的主核和兄弟核列表分别传给 `--cpus`、`--sibling-cpus`，顺序一一对应。
扫描线程数时取两份列表的前 N 项。记录主线程亲和性及内存策略，跨轮复用同一配置。

可配对指定 `--runtime-cpu` 和 `--submit-cpu`。前者用于 ACL 和设备初始化，后者用于后续提交，
以减少运行时回收线程抢占提交线程的机会。省略两项时保留启动时的亲和性。
除纯 h2d 外，分开绑核还需显式指定 Worker 和 Helper。下面的例子使用 4 个物理核，
其中 327 和 87 是同一物理核的两个逻辑 CPU。运行前按实际拓扑替换核号。

```bash
python3 "$src/run.py" --device "$device" --mode pipeline --bs 28 --misses 400 --workers 3 \
  --cpus 80,81,82 --sibling-cpus 320,321,322 --runtime-cpu 327 --submit-cpu 87 \
  --chunk-kib 512 1024 2048 4096 --sweep --warmup 30 --iterations 250 --output tmp/sdma-pinned
```

原生程序的 `CPU_PLACEMENT` 日志记录当前线程在两个阶段的实际绑核。
后台线程的最终位置取决于运行时实现，可在运行期间查看 `/proc/<pid>/task/<tid>/status` 的 `Cpus_allowed_list`。

```bash
# 单项或自定义组合，指定的参数替换矩阵中相应维度
python3 "$src/run.py" --device "$device" --bs 16 --misses 400 --workers 7 \
  --mode serial pipeline --chunk-kib 512 1024 --warmup 5 --iterations 100 --output tmp/sdma-pair
# 正确性检查，零 Miss 跳过 Payload，回包仍有 Metadata 和 Completion
python3 "$src/run.py" --device "$device" --bs 1 17 --misses 0 --mode gather ready_write serial pipeline \
  --warmup 1 --iterations 3 --output tmp/sdma-zero
```

使用 `--binary` 指定其他构建路径。直接运行单项也可用 `tmp/sdma-build/sdma_bench --mode pipeline --samples 1`。
固定输入种子 41，默认每请求源容量 131072。Payload 为 BS × 每请求 Miss × 656 B。
按完整 Token 切段，每组最多 16 个请求。BS16 × 400、512 KiB 时，每段至多 799 个 Token，
共 9 段，Payload 为 4,198,400 B，实际 H2D 含 Metadata 和 Completion 共 4,378,120 B。

## 计时与校验

| 模式 | 每轮 elapsed_us 的起点和终点 |
|---|---|
| h2d | 预填连续 Payload，从 Submit 前到 Wait 返回，单次连续传输 |
| gather | 首组 StartFrozen 前到所有组 PollGather 完成，另记派发并等待 Worker 的 worker_us |
| ready_write | 所有组聚合结束到所有组尾事件完成，含分段 Payload 和回包尾部 |
| serial | 首组 StartFrozen 前到所有组尾事件完成，全部聚合后才提交首段 |
| pipeline | 起止点同 serial，分段就绪即可提交 |

计时排除初始化、预热、Commit/Finish、回读校验和文件输出。h2d 校验最后一轮回读数据，
gather 覆盖旧数据后额外跑一轮校验，回包模式检查 Host 结果、设备回读、代次与保护区。
通过校验后才输出正式轮次。进程异常、超时、校验失败、样本缺失或均值不符都会排除整项，
其余项继续，最终有失败则脚本返回 1。排查时先看 `failures.csv` 中的原因和复现命令。

## 读报告

- `report.md` 给出快速对比。先看 serial 和 pipeline 的均值与流水收益，再结合 gather、ready_write 和 h2d 定位耗时。
- `summary.csv` 每个成功用例一行，含样本数、时延均值、P50/P95/P99、各类字节数、带宽和命令。
  分位数取升序第 ⌈p × N⌉ 个样本。50 轮的 P99 等于最大值，分析长尾时应增加轮数并复测。
- `samples.csv` 每个正式轮次一行。回包记录首段就绪、提交返回、最后观察到聚合完成等时间。
  `last_gather_observed_us` 从 StartFrozen 前开始，ready_write 的首段和总耗时则从聚合结束起算。
  `early_submit=1` 表示首段提交返回时仍有组未完成聚合。真实硬件重叠程度需单独采集 Profiling。
- `environment.json` 和 `placement.log` 记录环境、代码版本、二进制哈希、命令及线程落点。
  缺失信息请在正式比较前补录。原始输出放在 `tmp/`，需交换的精简结果和复现信息放入 `log/` 对应实验目录。

有效带宽（GB/s）= Payload 字节数 ÷ 平均耗时（μs）÷ 1000。脚本对 gather 使用完整准备和聚合时间，
原生 gather 的 `effective_GBps` 只按 Worker 阶段计算。流水收益 = (1 − pipeline 均值 ÷ serial 均值) × 100%。
仅同次运行、相同 BS、Miss、Worker 和分段的成功项配对，收益为负表示流水更慢。

默认读取 `prof/c6a-c6b-c7-new/c7-matrix.md` 中的 URMA 历史带宽，可用 `--baseline` 指向同格式文件。
仅对源容量 131072、7 主线程和 7 Helper、相同 BS、Miss、分段和模式的成功回包项计算差异。
历史时延由 Payload 和带宽换算，`delta_us` 为本次均值减历史时延，带宽变化为 (本次 ÷ 历史 − 1) × 100%。
缺少对照时留空。历史表为单次运行，主机、绑核、NUMA、内存注册与锁页方式、HBM 布局和完成机制均可能影响差异。
不能将差异全部归因于传输方式，也不能直接推导整网收益。
