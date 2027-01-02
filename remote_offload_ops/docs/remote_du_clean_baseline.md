# Pool DU 无打点基线

默认仍保持无打点。后续增加了显式 opt-in 的组间时间线和两次时钟的 Classify 计时，
部署、CSV 解析及真实 Pool perf 见 [最小打点](remote_du_overlap.md)；不恢复其它算法选项。

当前生产已收敛为 [flat＋L2 预取＋sibling 并行](remote_du_merge_sibling.md)，
早期编译期扫描/预热/跨层预测开关已删除。以下内容及运行命令是历史清理记录，
不代表当前算法或绑核要求；最新部署请以上述生产文档为准。

## 1. 范围与回退

清理前版本：`e830cac57`，已发布 tag：
`pool-du-before-clean-baseline-20260908`。不包含其它线程尚未提交的修改。

本次仅清理 LISSend 对应的 Pool DU 生产热路径，不改 LI/LISSend、Consume、SFA、
Torch schema、GraphEx、AICPU，也不清理旧 AICPU/带宽 benchmark。

- [x] 唯一算法：原 `pairwise_unchecked + classify_prefetch=none`。
- [x] 删除 State、Session、Pump、DU 网络轮询的计时、汇总和逐命令 profile 日志。
- [x] 删除生产算法选择、TopK copy、worker first-touch、optimized、capture 和 pipeline 分支。
- [x] 删除热路径输入范围/顺序、重复请求、NoVictim 和 pending 合法性检查。
- [x] 保留归并结束条件、hit/victim 判断、G0/G1 所有权、APPLIED、worker acquire/release、CQE 顺序。
- [x] CPU 功能回归与 ASan/UBSan：算法对照、跨轮淘汰、零 miss/400 miss、串并行、656B payload。
- [ ] 服务器构建 Pool，检查多层、多 replay 的 NPU 正确性与 Consume/msprof 时长。
- [x] 后续最小打点方案独立 opt-in；不用开关仍是无打点基线。

“删除边界检查”不等于删除循环结束条件。仍使用原来基于长度的 pairwise merge 和
resident 扫描，没有切换到 sentinel 算法。前提：每请求四路、每路 2048 个严格递增
合法 token，无 padding；owners 合法且不重复；HBM slot 数足够容纳 union；
同命令没有重复请求。不满足前提可能越界或在 victim 查找中永久等待，
本版不提供热路径输入错误诊断。

控制面分配形状、绑核失败和 URMA API/CQE 错误处理仍保留。DU 热循环不再读时钟，
也删除原 WRITE 的逐轮 5 秒超时检查；退出时 DMA drain 超时仍保留，避免释放
仍被设备读取的注册区。若不返回 CQE，需从客户端/运维侧停止此次测试。

## 2. 执行路径与内存

```text
收到命令 → Prepare（两次 MergePair + 最终归并/residency 扫描 + 分配 miss slot）
         → Gather 全部 miss → payload WRITE/CQE → metadata WRITE/CQE
         → completion WRITE/CQE → Commit → 释放上下文
```

零 miss 不发送空 payload，也不启动 Gather；仍发布 metadata/completion。
G0/G1 分别持有原来的 Host reply 区间，一个网络线程独占 SQ/CQ。
回复源区直到 CQE 后才可复用；同 request/layer 的下一轮仍等待 Commit 和 APPLIED。
CPU Commit 不代表 NPU 已安装/消费。command/reply/completion 地址、GVA、线协议布局、
generation/ticket 和 FX 参数列表未修改，客户端无需重新构建。

owners/residents/marks/misses 由对应 worker 独占；控制线程通过 job 的
submitted/completed acquire/release 发布、回收任务，没有移除同步来加速。

线协议 `Response.duNs/gatherNs` 为兼容客户端保留，固定为 0，
**表示不采集，不表示零延迟**。不再输出 `REMOTE_DU_PROFILE`。
启动配置和绑核读回是初始化日志，不在请求热路径。
客户端已有 Consume profile/msprof 暂时保留，用于比较无 Pool 打点的端到端结果。

## 3. 构建、启动

仅重建、重启 Pool。A/B 时保持编译参数、绑核和客户端 workload 相同。
`PROFILE=1` 只增加调试符号/保留帧指针，不恢复源代码打点：

```bash
git pull --ff-only
PROFILE=1 bash test/urma_mock_pool/build.sh

numactl -N 0 ./test/urma_mock_pool/urma_mock_pool \
  --device udmac1d1e2 --eid-index 0 --jetty-count 1 \
  --blocks 16384 --hold-seconds 600 --control-port 19090 \
  --poll-threads 1 --poll-cpus 2 \
  --gather-threads 32 --gather-cpus "$(seq -s, 4 2 66)" \
  --du-concurrency 2 --du-workers 32 --pipeline-mib 0
```

设备名和 CPU 列表按服务器填写。如果此前未绑定 poll，先在旧版补齐相同绑定，
再比较清理前后，避免混入绑核收益。启动后应出现：

```text
REMOTE_DU_CONFIG concurrency=2 workers=32 baseline=clean classify_algorithm=pairwise_unchecked classify_prefetch=none profiling=off pipeline_mib=0
```

不要传 `--du-classify-algorithm`、`--du-optimized`、`--du-copy-topk`、
`--du-worker-first-touch`、`--du-commit-detail`、`--du-capture`：这些参数已移除，
不会静默接受。新 DU 只接受 `--pipeline-mib 0`；旧 benchmark 的 pipeline 不受影响。
`--gather-kernel`、`--no-topk-validate` 属于旧路径，不选择新 DU 的算法；
新 DU 仍沿用原来每 miss 一次 656B `std::memcpy`。

## 4. 单测与历史重放

```bash
c++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread \
  test/test_remote_du_clean.cpp -o /tmp/test_remote_du_clean
/tmp/test_remote_du_clean
python3 -m unittest discover -s test -p test_remote_du_replay.py
```

`test_remote_du_clean.cpp` 编译当前生产 State/Session/Pump，以清理前算法为参考，
检查全部 miss token/slot、最终 owners、真实 payload、CQ 前源区稳定、
completion 前数据写完，以及 Commit 后释放上下文。

旧算法、打点和多候选 Session/Pump 移到 `test/remote_du_reference/`，生产 Pool
不再包含。`remote_du_replay`、`test_remote_du_parallel`、`test_sorted_du` 继续测试
历史参考；其性能数字不能标记为当前无打点生产版。当前生产回归入口是
`test_remote_du_clean`。复现旧线上采样/capture 时使用清理前 tag 的独立 worktree，
不要在新生产路径重新塞回全部 A/B 开关。
