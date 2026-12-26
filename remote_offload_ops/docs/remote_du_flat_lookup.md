# Pool DU：有序扫描与 token→slot 直查对照

> 历史归档：本文实验接口及编译开关已从生产删除；旧命令仅适用于旧 commit。
> 最新构建、默认算法与绑核要求见 [DU 生产基线](remote_du_merge_sibling.md)。

目的：验证 ClassifyUnion 的 residency 扫描是否为主要成本。该历史版本默认已切换为 flat＋
[MergePair 索引预取](remote_du_warmup_results.md)；本文对照命令显式关闭预取。
`DU_FLAT_LOOKUP=1` 使用 CPU 私有的 token→slot flat table，不增加逐 token
运行时模式分支。两组均保留完整 marks/misses 写入，不使用 mock hit 或跳过分类。

若两组耗时接近，可继续运行 [预计算真实 slot 穿刺](remote_du_precomputed_slots.md)，
保留真实 hit/miss 和写入地址，仅替换计时区内的查找过程。

## 实现边界

- 相同：两次 MergePair、最终 union、hit/miss 计数、marks、升序 misses、slot 分配、
  `noinline`、原 Commit 时机、G0/G1 调度与网络协议。
- 扫描版：在有序 residents 上单调推进。
- flat 版：`slot = tokenSlots[token]`，`-1` 表示 miss，否则为真实 HBM slot。
- 容量直接取已有 INIT 的 `sourceCapacity`；表在 Session 初始化时从 owners 构建，
  每 request/layer 独占，不注册到 URMA，不放到 HBM。
- Commit 中增量清除 victim 的旧映射并发布 miss 的新映射，不在 Classify/Allocate
  阶段提前更新，不逐轮清空整张表。不改变原有 APPLIED/worker 同步。
- 为隔离查找差异，flat 版仍保留、更新原 residents；这不是消除 Commit 成本的实验。
- 热路径继续信任合法输入：token 必须在 `[0, sourceCapacity)` 内，无新增逐项检查。

flat 表额外占用 `sourceCapacity × sizeof(int32_t)`：128K 容量时每 request/layer
为 512KiB，BS32、4 层合计 64MiB；1M 容量则单表 4MiB，但当前 Pool 的 INIT
上限仍为 256K，本次不扩展协议容量。缓存和多核压力需要实测，不能提前保证更快。

## 服务器 A/B

先结束旧 Pool，再构建并重启。不要在 perf 采样期间覆盖其可执行文件。
两组只更改构建开关，Pool 启动参数、绑核、客户端输入、warmup/iterations 保持一致：

```bash
# A：有序扫描回退。
DU_FLAT_LOOKUP=0 DU_INDEX_PREFETCH=0 DU_PRECOMPUTE_SLOTS=0 PROFILE=1 bash test/urma_mock_pool/build.sh

# 完成 A 的采样并停止 Pool 后，构建 B：真实 token→slot 直查。
DU_FLAT_LOOKUP=1 DU_INDEX_PREFETCH=0 DU_PRECOMPUTE_SLOTS=0 PROFILE=1 bash test/urma_mock_pool/build.sh
```

构建输出包含 `Pool DU build: DU_FLAT_LOOKUP=0/1`，保留这行以区分二进制。
`DU_FLAT_LOOKUP` 是构建变量，不是 Pool 启动环境变量或命令行参数。
不需要重新编译 NPU 算子、Torch extension 或 hcomm。

计时沿用 [最小打点](remote_du_overlap.md) 的 `--du-classify-timing` 和
`--du-overlap-csv`；A/B 使用不同 CSV 文件。先检查完整客户端正确性，再比较
相同 layer/group、miss 数下的 classify 均值/最大值及 Consume wait。

## 不依赖 NPU/URMA 的回归

```bash
python3 -m unittest discover -s test -p test_remote_du_replay.py
```

新增 `test_flat_production_payload_and_state`，与扫描版共同覆盖 1/16/32 worker、
并发度 1/2、多层多轮、0/400 miss、随机 owners、空 cache、淘汰重载、128K/256K
容量末尾 token。逐项验证 miss token/slot、owners 和真实 656B payload。
旧 `remote_du_replay` 仍使用历史参考代码，其性能不是本次生产 flat 版性能。

- [x] 编译期 A/B 开关与生产 Session 接入。
- [x] 分类、slot 分配、Commit 与 payload 等价回归。
- [ ] 服务器相同输入下的 classify/Consume 性能对照。
