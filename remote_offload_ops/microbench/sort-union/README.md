# 无序 TopK 排序与 union 微基准

这是明确保留的独立 CPU 算法基准，不依赖 CANN、Torch、NPU 或内存池。
只计算每请求的升序去重 union，不携带 query 归属，不查询 residency，也不生成 miss plan。
它不能代替生产 Pool DU、通信或整网性能测试。

## 1. 数据规模

| 项目 | 配置 |
|---|---|
| BS | 32 |
| MTP3 | 每请求 4 路 query |
| TopK | 每路 2048 个不同 INT32 token，输入无序 |
| 输入量 | 每请求 32KiB，整批 1MiB |
| token 范围 | 128K / 512K / 2M（分别为 2 的 17/19/21 次方） |
| 每请求 union 数 | 默认 3072；建议补测 2500、4000 |
| worker | 默认 32，一个线程处理一个请求；4 worker 时每线程处理 8 个请求 |

输入是固定种子的合成数据，不是真实 LI 输出。先生成 U 个不同 token，再用四个重叠窗口
各取 2048 个，最后分别打乱；四路 union 恰为 U。每请求每轮均有独立输入，共轮换 16 批。
分配、输入生成和校验不在计时范围内。

## 2. 运行命令

在仓库根目录运行。构建需要 Python 3.8+、CMake 3.18+、Git 和支持 C++17 的编译器，
ARM Linux 建议使用较新的 GCC。默认 Release 并针对当前 CPU 编译，二进制不要跨不同 CPU 机器复制。

```bash
# 默认：32 worker，近似冷缓存，逐线程自动选择不同物理核。
# Linux 容器必须允许访问至少 32 个物理核。
python3 microbench/sort-union/run.py

# 手动指定经核对的 CPU 集合；下面只是编号示例，不保证所有服务器的偶数核就是物理核。
python3 microbench/sort-union/run.py \
  --workers 32 --cpus 4-66:2 --cache cold --evict-mib 1024 \
  --unions 2500,3072,4000 --iterations 80

# 同一机器对比 warm；不重新编译。
python3 microbench/sort-union/run.py --no-build \
  --workers 32 --cache warm --warmup 32 --iterations 160

# 与此前本地表格口径接近：4 worker，无主动缓存扰动。
python3 microbench/sort-union/run.py --no-build \
  --workers 4 --cache warm --warmup 32 --iterations 160

# 只测 2M，表格输出 p95；CSV始终同时保留p50/p95/min。
python3 microbench/sort-union/run.py --no-build --capacities 2m --metric p95
```

每条构建及运行命令在执行前打印。结束时输出中文 Markdown 表格，例如下面的纯格式示意：

```text
| 算法 | 128K范围 | 512K范围 | 2M范围 |
|---|---:|---:|---:|
| 两轮 radix＋去重 | 128.0（÷8≈16.0） | 144.0（÷8≈18.0） | 160.0（÷8≈20.0） |
```

这些示意数值不是实测。单元格为整批耗时（外推到 32 worker 的理想线性值）。
真实使用 32 worker 时直接标记“32 worker实测”，不会再除以 8。
外推假设单核性能不变、完全线性扩展；没有包含跨机器差异、共享缓存/带宽竞争及长尾。

原始 CSV 默认写到仓库忽略的 `tmp/sort-union/results-时间戳.csv`，可用 `--csv` 指定路径。
CSV只含配置、性能及验证结果，不含命令；构建产物也默认在 `tmp/sort-union/`，不提交。

## 3. cold / warm 的准确语义

我们希望模拟“TopK已在 DRAM，但尚未进入 CPU cache”，不是缺页或 swap。

- `warm`：预热后轮换 16 批，没有主动 cache flush。不能把它称为冷缓存测试。
- `cold`：每次 warmup 和测量前，所有 worker 并行扫描独立的 eviction buffer，
  每 64B 进行一次 volatile 读改写，等全部线程完成，再开始算法计时。
- `--evict-mib` 是全体 worker 合计容量，默认 1024MiB，而不是每线程 1GiB。
- eviction 的派发、扫描和等待均不计入算法时延，另记 `eviction_avg_us`。
- 算法自身第一次加载 TopK，以及排序所需的输入复制，计入算法时延。
- 每轮结果校验在计时后进行；下一轮 cold 会重新扰动缓存，避免校验造成直接热启动。

必须注意：这是近似缓存驱逐，不是精确的“仅TopK冷缓存”。它也会驱逐 scratch、计数表和
其他数据，扰动 TLB，且扫描结束后的硬件行为不能仅凭buffer大小保证。
没有使用可能受权限限制的 ARM cache维护指令，也没有声称通过PMU证明每次加载来自DRAM。

应按 CPU 的实际共享缓存域选择容量，建议用 256/512/1024MiB 比较结果是否趋于稳定；
必要时继续增加。不能只比较整机所有 LLC 的加总容量，也不能把稳定的时延直接当作命中率证明。
没有充足空闲内存时先减小容量，避免把 swap/内存压缩混入实验。
冷缓存模式会扫描大量数据，比warm明显耗时；需要对照看p50和p95，不只看一次最小值。

## 4. 线程、绑核与 NUMA

worker 为常驻忙等待线程，没有每轮创建线程或 condition_variable 唤醒。
调用线程也是 worker0，计时包含派发和等全部请求完成的开销。

Linux `--cpus auto` 在当前允许的 CPU 集合内，根据 package/die/core id 每个物理核选一个
逻辑CPU，然后逐线程 `pthread_setaffinity_np` 并读回验证。启动打印 `AFFINITY ... verified=1`。
物理核数量不足会报错，不会静默改成 SMT 或超额线程。

- 可用 `--cpus 4,6,8,10` 或 `--cpus 4-66:2` 显式指定，数量须与 workers 一致。
- `--cpus none` 明确不绑核。
- macOS无法使用此Linux接口，auto不绑核，只设置QoS；不能宣称本地已固定在P核。
- auto不是NUMA优化器。输入和eviction分配/首触策略不模拟真实URMA注册内存的NUMA位置。
  服务器应结合自己的拓扑显式选CPU和内存策略；例如在合适的NUMA节点中运行，或者用
  `numactl` 做受控对照，不要把跨NUMA差异归为排序算法差异。

## 5. 算法与 SIMD

比较以下8项，全部输出相同的升序union：

1. 每路 `std::sort` 后两两归并。
2. 每路 `std::sort` 后四路归并。
3. 每路 Highway VQSort 后两两归并。
4. 合并8192个元素后 `std::sort`，再无分支去重。
5. 合并8192个元素后 VQSort，再无分支去重。
6. 两轮radix，再无分支去重；128K/512K/2M使用9+8、10+9、11+10 bit。
7. 三轮radix，再无分支去重；对应6+6+5、7+7+5、7+7+7 bit。
8. 一张union bitmap，包含清零、构造和枚举。

radix是基于非负token范围的实现，不是通用有符号INT32排序。第一遍直接读原始输入，
不额外复制；其他需要保护输入的排序会复制到预分配buffer，复制计时。
每次变更配置，先验证全部16批，随后再预热和测量。

VQSort依赖 [Google Highway](https://github.com/google/highway)，固定到
`993f67ca6d5e1d9d653f44976bf09afaf522afc5`，首次构建由CMake下载；不把依赖源码vendor进仓库。
断网服务器可自行传入同版本源码：

```bash
python3 microbench/sort-union/run.py --highway-source /path/to/highway
```

本构建屏蔽通用可伸缩 `SVE/SVE2` 目标，因为这个版本的VQSort在该路径上会回退，
保留专用 `SVE_256` / `SVE2_128` 和 NEON 等目标。是否能用专用SVE还取决于CPU向量长度、
编译器和库的支持。输出 `HIGHWAY_AVAILABLE` / `HIGHWAY_SELECTED`，CSV也保存目标名。
不能仅凭服务器CPU flags包含SVE，就把VQSort结果称作SVE测试。

`--simd neon`可显式限制VQSort使用已生成且CPU支持的NEON目标；不会修改std::sort或radix
的编译器自动向量化设置，因此它不是整份程序的“禁止SVE”开关。

## 6. 验证边界

本地可以验证真实C++算法、构建、正确性、cold/warm流程和表格格式。
Linux绑核及服务器SVE目标需要在真实服务器验证；本机不做SDK替身、拓扑mock或伪SVE测试。
这份微基准不产生生产DU所需的query归属和miss路由，也不维护跨step索引状态。
纯union通过50μs准入不代表完整DU或LISSend→Pool→CopySFA链路通过。
