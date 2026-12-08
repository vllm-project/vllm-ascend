# Qwen3.8 W8A8 Decode 与混合批次融合实验

2026-12-07 在 A3、TP2 上优先验证用户关注的 `FULL_DECODE_ONLY`。
实际命中融合的 Full Decode 图中，MMRS、QKV AGMM、组合均未观察到性能收益：
并发 8/32 的 TPOT 分别增加约 12.5%–14.4%、4.2%–6.0%、13.8%–17.8%，
混合吞吐也下降。该性能对照统一设置 `compilation_config.mode=0`，保留 Full Decode 图；
默认编译路径的捕获图未实际命中这两类融合，不能将其请求成功当作融合收益证据。

另外完成 eager 对照，其中 AGMM 低并发和部分短混合负载有正收益，
不能直接外推到 Full Decode 图。下文分开保留各组结果。

后续按三类口径完成同机七组、3,171 个请求的补测，并从本节原始数据重算纯 decode
稳定窗口，见 [纯 prefill、纯 decode 与自然文本 E2E 报告](qwen38_w8a8_fusion_three_scenarios.md)。
新报告单独比较只放开 mixed 与全相位放开，避免把 Full Decode 的退化归因于 mixed。

**当前分支仍只对纯 prefill 选择融合。** 下文的 decode/mixed 融合来自独立实验容器，
临时放开相位判断，未修改分支的生产接线。算子可执行、性能收益和模型精度是分别验证的事项。

## 环境与控制变量

- 服务器 `199.203.1.2`；只使用逻辑设备 8、9，即同一物理 A3 NPU 4 的两个 die，TP=2。
  未验证跨物理卡、TP4/TP8 或 PD consumer；其他设备上的任务未停止。
- 官方 A3 Nightly 固定 digest：
  `sha256:5aeaf9ba3a04ac5f78781ba2b9ded776d731f46357774905260050e31c4536fa`。
  CANN `9.3.0.P253` / `V100R001C13SPC001B200`，torch `2.13.0+cpu`，
  torch_npu `2.13.0.post1`，宿主驱动 `25.5.1`。
- vLLM `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`，配套 Ascend base
  `6c6c551857ddd80f4ddd97126d03c4681cb275a3`。仅应用私仓 `b301c40d4` 相对
  `89a6a8e09` 的融合增量；补丁 SHA256 为
  `8a61f812a2d8f49b97076f1e3c749545a98db240130b99a4e446ba5de1330d5f`。
- 全量真实 `/mnt/weight/Qwen3.8-27B-w8a8`，64 层，W8A8 动态 per-token 激活、
  per-channel 权重，纯文本、BF16 输出、FlashComm dense SP、关闭 prefix cache、无 PD。
- `max_model_len=32768`、`max_num_batched_tokens=4096`、`max_num_seqs=32`、
  `gpu_memory_utilization=0.65`。不新增算子包、双缓冲、通信流或底层 kernel 修改。
- AGMM 仅覆盖 16 个 Full Attention QKV；MMRS 覆盖 64 个 FFN down 与
  16 个 Full Attention o；48 个 BF16 GDN out projection 保持原路径。

此前 `199.203.1.3` 的不完整 decode 实验已停止并单独归档，不纳入本报告统计。
[纯 prefill 性能](qwen38_w8a8_mmrs_prefill.md)是另一组实验。

## FULL_DECODE_ONLY 短输入完整请求对照

本节的吞吐包含初始 prefill 与整批完成时间，属于短输入完整请求指标，
不能直接称为纯 decode 吞吐。请求平均 TPOT 与排除首尾后的稳定窗口 ITL 分别报告，
后者见上述三类报告中的历史独立算子表。

所有模式使用相同 `FULL_DECODE_ONLY`、`compilation_config.mode=0`、
`enable_npugraph_ex=false`，捕获尺寸为 2/8/32；没有启用 `enforce-eager`。
纯 prefill 固定开启两类融合，只切换 decode/mixed 的实验策略。
按基线 A、MMRS、AGMM、组合、基线 B 顺序分别重启服务并重新捕获图，
策略在各服务的完整生命周期内固定。没有在已捕获图上热切换布尔开关。

两 rank 每模式共 6 张 Full 图均核验 kernel 内容：基线 AGMM/MMRS 各 0，
MMRS 组每图 80 个 MMRS，AGMM 组每图 16 个 AGMM，组合每图分别 16/80。
真实请求观察到 `v2_replay:decode:FULL`；混合批次在本模式下执行 eager，
metadata 与原生调用前日志确认相应融合实际命中 mixed。

短输入请求为输入 32、输出 128，并发 1/8/32，每点三轮种子 42/43/44，
每轮先做同 shape 的 8-token 请求预热。共 45 个正式批次、615 个请求。
混合负载使用下文长 anchor 定义：8 个输入 128/输出 256 的 anchor，
16 个输入 4096/输出 128 的到达请求，间隔 100ms。每模式先完整预热一轮，
再做三轮正式测量，共 360 个正式请求；120 个混合预热请求不计入统计。
所有正式请求成功并核验长度。客户端保存逐请求 TTFT、TPOT、ITL、用量与文本。

下表为三轮中位数。TPOT 为每轮请求平均 TPOT 再取中位数，单位 ms，越低越好。
吞吐单位 output tokens/s，包含有限批次的 TTFT 与完成耗时。

| 并发 | 指标 | 基线 A | MMRS | QKV AGMM | 组合 | 基线 B |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | TPOT | 21.529 | 24.546 | 22.239 | 24.924 | 21.690 |
| 1 | 吞吐 | 44.035 | 39.079 | 42.796 | 38.438 | 43.821 |
| 8 | TPOT | 24.424 | 27.476 | 25.847 | 27.790 | 24.392 |
| 8 | 吞吐 | 295.899 | 264.753 | 271.402 | 263.689 | 287.145 |
| 32 | TPOT | 31.494 | 35.964 | 32.823 | 37.038 | 31.441 |
| 32 | 吞吐 | 926.394 | 823.564 | 894.766 | 802.097 | 931.975 |

相对两个基线分别计算的 TPOT 变化范围如下；正值表示变慢，范围不是置信区间。

| 融合 | 并发 1 | 并发 8 | 并发 32 |
| --- | --- | --- | --- |
| MMRS | +13.17%–14.01% | +12.50%–12.65% | +14.19%–14.38% |
| QKV AGMM | +2.53%–3.30% | +5.83%–5.97% | +4.22%–4.39% |
| 组合 | +14.91%–15.77% | +13.78%–13.93% | +17.60%–17.80% |

基线 A/B 的 TPOT 漂移分别约 +0.75%/-0.13%/-0.17%。C8 总吞吐漂移约 -2.96%，
因此同时报告 TPOT，不能只看有限批次总吞吐。三个融合组相对两个基线均退化。

| 混合模式 | 吞吐 | 吞吐相对 A/B | Anchor TPOT ms | Arrival TTFT ms |
| --- | --- | --- | --- | --- |
| 基线 A | 280.521 | — | 55.861 | 3555.268 |
| MMRS | 268.915 | -4.14% / -4.26% | 58.286 | 3462.363 |
| QKV AGMM | 276.096 | -1.58% / -1.70% | 56.650 | 3535.664 |
| 组合 | 267.185 | -4.75% / -4.87% | 58.652 | 3434.476 |
| 基线 B | 280.866 | — | 55.787 | 3554.005 |

Arrival TTFT 有约 0.5%–3.4% 改善，但 anchor TPOT 和整组吞吐都退化。
本组同时放开 decode/mixed 没有吞吐收益；mixed 单独放开的结果见后续三类报告。
本结论不外推至跨卡或 TP4/8。
这些结果也不代表尚未接通融合的默认 torch.compile 路径的融合性能。

三组 8-token greedy smoke 中，基线 A/B 与 AGMM 生成 token 均一致；
MMRS/组合的匹配前缀分别为 8/1/2，第三个 prompt 的第三 token logprob 差约 0.23838，
超过 0.1378。首 token 的数值在所有策略间一致，符合 prefill 固定的设计。
这是有限 top-5 smoke 的结果，完整任务精度未验证。

## Eager 六组筛选

全关基线 A、放开相位的仅 MMRS、仅 AGMM、组合、生产纯 prefill 组合、全关基线 B
分别重启服务。六组均成功完成请求，但这不表示数值精度全部通过。

Decode 使用官方 `vllm bench serve`，输入 32、输出 128，`ignore_eos=true`，
并发 1/8/32；并发 1 为一轮筛选，并发 8/32 各三轮，种子 42/43/44。
每轮正式请求数等于并发数，额外预热 1 个请求。共 42 轮、726 个正式请求。
混合负载每模式三轮，共 432 个正式请求，调度定义见下文。

下表为每模式逐轮 output tokens/s 中位数，C1 只有单轮，不用于稳定收益判断。

| 模式 | C1 | C8 | C32 | 长混合负载 |
| --- | --- | --- | --- | --- |
| 全关基线 A | 7.449 | 57.074 | 230.387 | 98.897 |
| 全关基线 B | 7.607 | 56.323 | 228.085 | 99.156 |
| 生产纯 prefill 组合 | 7.318 | 58.338 | 227.390 | 96.621 |
| 放开 MMRS | 7.506 | 58.971 | 226.950 | 97.712 |
| 放开 QKV AGMM | 7.227 | 59.725 | 232.516 | 98.224 |
| 放开组合 | 7.660 | 58.278 | 230.274 | 97.407 |

全关基线 C8/C32 的首尾漂移约 -1.32%/-1.00%，单轮结果也有波动。
因此补充同实例交叉测试，固定 prefill 行为，隔离非 prefill 的选择。

## 同实例 Decode 对照

同一服务安装两类 custom op，**所有变体纯 prefill 都开启两类融合**。
只在上一批请求全部结束并静置 0.5 秒后切换非 prefill 的实验开关；
两个 TP worker 确认同一策略 epoch 后开始正式负载，每次先做目标 batch shape 预热。
CPU 观察与策略读取对所有变体相同，不在 NPU 上调用 `item()` 或加入同步。

输入 32、输出 64，并发 8/32，各三轮、同轮种子相同，按以下顺序轮换：

```text
fallback, MMRS, AGMM, both
both, AGMM, MMRS, fallback
MMRS, fallback, both, AGMM
```

共 24 批、480 个正式请求。原生调用日志确认放开后的算子实际命中
`num_prefills=0, num_decodes>0`，而非仅打印启动安装日志。

下表是**同轮相对 fallback 的百分比变化，再取三轮中位数**，不是两个中位数之比。
吞吐越高越好，TPOT 越低越好；总吞吐包含 TTFT 与整个有限批次耗时，
与请求平均 TPOT 并非严格倒数。

| 非 prefill 融合 | C8 吞吐变化 | C8 平均 TPOT 变化 | C32 吞吐变化 | C32 平均 TPOT 变化 |
| --- | --- | --- | --- | --- |
| MMRS | -0.28% | +0.46% | +0.04% | +0.05% |
| QKV AGMM | +2.33% | -3.40% | -0.76% | +0.79% |
| 组合 | +0.94% | +2.37% | -3.35% | +2.84% |

本配置下，MMRS 没有稳定 decode 收益，组合也没有普遍改善 TPOT。
AGMM 的低并发收益是观察结果，不能外推到更高并发或其他 TP 拓扑。
每点只有三轮，未建立统计显著性或生产稳态吞吐结论。

## 混合批次对照

先并发提交 8 个 anchor 请求，输入均为 128 token；等待它们全部收到首 token，
再每隔 100ms 提交一个 4096-token prefill 请求，共 16 个，后者输出均为 128。
每轮 24 个请求，关闭 EOS 提前结束。CPU metadata 记录确认真实
`num_prefills>0, num_decodes>0`，融合调用日志也记录该相位。
请求成功数与输出长度均校验，不能仅凭交错提交推断出现混合批次。

### 短 anchor：非 prefill 两类相位共同切换

Anchor 输出 128；与 decode 使用同一服务、同样三轮轮换。
此处开关同时控制纯 decode 和 mixed，不能将结果归因于 mixed 相位本身。
共 288 个正式请求。该阶段没有单独预热完整混合负载，首轮可能包含冷路径影响。

| 融合 | 同轮吞吐变化中位数 | 三轮吞吐变化范围 | Anchor TPOT 变化 | Arrival TTFT 变化 |
| --- | --- | --- | --- | --- |
| MMRS | +5.52% | +0.91% 至 +5.71% | -5.25% | -2.48% |
| QKV AGMM | +1.40% | -0.55% 至 +4.31% | -1.58% | -0.30% |
| 组合 | +6.33% | +4.53% 至 +10.09% | -6.26% | -3.43% |

这组负载确实观察到 MMRS/组合正收益。不能因另一组负载没有收益而删除或否定该结果。

### 长 anchor：只切换 mixed，纯 decode 始终回退

Anchor 输出改为 256，与六组筛选的混合负载一致。所有变体纯 prefill 仍开启组合，
**纯 decode 始终回退，只在 mixed 相位切换 MMRS/组合**。
正式测量前分别完整预热 fallback 与组合混合负载，预热不计入统计。
三轮顺序为 `[fallback, MMRS, both]`、`[MMRS, both, fallback]`、
`[both, fallback, MMRS]`，每轮种子相同，共 216 个正式请求。

| Mixed 融合 | 同轮吞吐变化中位数 | 三轮吞吐变化 | Anchor TPOT 变化 | Arrival TTFT 变化 |
| --- | --- | --- | --- | --- |
| MMRS | -1.33% | +16.34%, -1.33%, -1.49% | +1.44% | -2.99% |
| 组合 | +0.62% | +12.73%, -0.86%, +0.62% | -0.59% | -2.92% |

第一轮存在明显偏离，原始样本完整保留，未将其删除。其原因尚未确定。
这一补测同时改变 anchor 长度与非 prefill 相位策略，不能单独归因于其中一个因素。
它没有复现短 anchor 的 5%–6% 吞吐增量；arrival TTFT 有约 3% 改善，
整组吞吐与 anchor TPOT 的改善则不稳定。未单独测试长 anchor 的 mixed-only AGMM。

## 正确性与原生入图

原生算子测试在两 rank 上覆盖 AGMM、o MMRS、down MMRS，ND/NZ 两种权重布局，
M=1/2/8/32/128/257，共 36 个组合；包含动态量化和 TP2 padding。
Eager、capture/replay、修改输入后 replay 均通过 `rtol=0.02, atol=0.125` 比较。
这些使用合成输入和权重，不能代替真实模型精度或完整框架入图验证。

真实模型 smoke 暴露了数值限制：

- 六组筛选的基线 A/B 三个 64-token greedy smoke 完全一致；放开 decode 的 MMRS/组合
  出现生成序列差异。部分前 3 token 的 logprob 差超过现有 E2E helper 所用容差
  （prefill 0.0689，decode 0.1378）。例如合成 token prompt 的第三个 token
  差约 0.23838。不能报告“模型精度通过”。
- 同实例实验固定 prefill 后，三个 smoke 的首 token 与 logprob 一致；decode 的
  MMRS/组合仍出现上述差异。采集的是 top-5，部分分歧 token 不在 top-5 中，
  对这些点标记未验证；未声称运行并通过原 top-20 E2E 测试。
- Mixed-only 实验的三个 3-token 单请求 smoke 在各策略间一致，符合纯 decode 回退的预期；
  **这些单请求并未覆盖 mixed 相位的数值精度**。随机 token 吞吐请求不属于任务精度评测。

完整任务精度评测、实际运行峰值显存及计算通信重叠比例尚未测量。
原生 capture/replay 通过不能证明模型图实际包含融合算子。

## FULL_DECODE_ONLY 框架验证

用户关注的入图模式为 `FULL_DECODE_ONLY`。以下为单独的兼容性验证，
decode 输入 32、输出 16，并发 8/32，各一轮；三个 8-token smoke；
另有一轮上述长 anchor 混合负载。它们不替代三轮正式性能对照。

先用三个原生算子分别生成 reference/fused capture JSON，确认融合 kernel 名称为
`AllGatherMatmulV2` 与 `MatmulReduceScatterV2`。随后直接在 V2 graph manager
捕获后 dump 图，并在真实 replay 入口记录 CPU metadata，不在已编译模型内增加相位日志。

| FULL_DECODE_ONLY 配置 | 服务/请求执行 | 实际捕获内容与 replay |
| --- | --- | --- |
| 默认编译，生产纯 prefill 组合 | 成功 | 两 rank、2/8/32 共 6 张图，AGMM/MMRS 各 0，观察到真实 decode replay |
| 默认编译，实验放开组合 | 成功 | 补测 6 张图，AGMM/MMRS 各 0，观察到真实 decode replay |
| `compilation_config.mode=0`，非 prefill 全回退 | 成功 | 6 张图，AGMM/MMRS 各 0，观察到真实 decode replay |
| `compilation_config.mode=0`，实验放开组合 | 成功 | 每张图均有 16 个 AGMM、80 个 MMRS，观察到真实 decode replay |

这里 `mode=0` 关闭 torch.compile，保留 `cudagraph_mode="FULL_DECODE_ONLY"`，
并设置已有 `enable_npugraph_ex=false`；**并非 enforce eager**。
结果证明底层融合算子可以在完整模型的 Full Decode 图中捕获和 replay，
但默认编译路径仅放开相位判断没有实际命中融合。尚未修复默认编译接入，
也未将临时实验 guard 合入生产分支。

最初默认编译的全关/放开组合执行验证未挂到 V2 capture 观察点，
不将这两组成功执行当作 kernel 证据；上表使用之后补测的 V2 图内容。
此前另做的 PIECEWISE 三组执行/replay 均成功，但各组 520 份子图 dump
均无这两类融合 kernel，不能声称已验证 PIECEWISE 融合性能。

以上图模式结果属于执行与命中验证，尚未进行完整任务精度评测。
`FULL_DECODE_ONLY` 短输入完整请求对照见本文前部，所有对照使用相同编译配置。

## 原始证据与复现

完整启动命令、逐轮命令/JSON、服务日志、两个 TP worker 的策略确认、相位记录、
模型元数据、软件版本、实验脚本和实际运行源码均保存在：

```text
199.203.1.2:/home/ubuntu/qwen38-fusion-decode-graph-20261207-1p2/
```

以下归档已下载至本地并核对 SHA256；不包含模型权重。

| 归档 | SHA256 |
| --- | --- |
| `primary-eager-results.tar.gz` | `693e696cdd77519590f6eb11f2e5b9cd6a5f79e2801032ecc50778c44289c41d` |
| `paired-eager-results.tar.gz` | `10f2a10229d4f356a1b37f763b8a166412a2835e7d86b65c007aa8e84cd9f1a0` |
| `mixed-only-eager-results.tar.gz` | `5581cb3023d6cda1121ffa2187137a4231f3fbb2454bb95fb73472602e1aa837` |
| `decode-mixed-full-graph-results.tar.gz`（含完整 Full Decode 正式性能、图内容、全部阶段证据） | `1506387a999cf628363dbe2c045a79dd798fc8ab8053b873ca39a043ec85b961` |

各归档中的脚本保留当时的真实策略，不能用当前分支仅修改 CLI 布尔开关来复现
decode/mixed 融合。生产分支的相位限制保留，临时开关未作为产品配置提交。
实验容器已停止，物理 NPU 4 的两个 die 均确认没有进程；其他设备任务未改动。
