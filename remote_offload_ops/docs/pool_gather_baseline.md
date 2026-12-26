# Pool Gather 预触页前基线

## B0：session 3419106-1（2026-09-29 整理）

来源为当时上传的 `prof/summary.txt`、`diagnostics.txt`、`hotspot-classify.txt`、
`hotspot-gather.txt`、`roi-memory-compare.txt`、`roi-2.txt`。整理时仓库 HEAD 为
`a03a96da9`；**它不是已确认的远端 Pool 二进制构建版本**。
`roi-memory-compare.txt` 和 `roi-2.txt` 是同轮报告的互补片段，不是两轮独立实验；
后者末尾有截断。历史报告不覆盖，未来结果追加新节。

旧 `prof/` 临时报告已从当前版本清理，原始文件按历史提交追溯；本页保留整理后的
基线与原路径/hash作为来源记录。后续精简报告统一放在[`log/`](../log/README.md)。

可确认：采样 port=19090、worker=0，session=3419106-1，主/辅 TID=3650979/3650964；
有19090–19093四个端口的 overlap 汇总。ROI共13572条，SPE解码80935484个样本，
ROI外80878189个、ROI内57295个。报告 quality=CHECKED，时钟使用本轮固定
delta=7601870ns；预检与起点通过，不代表整网时钟漂移得到独立验证。

本次上传缺少可完整还原的命令/build ID：DP/TP、绑核、运行时THP实际覆盖、具体二进制
版本按未知处理，不把 profiling 脚本默认值当作实测配置。用户确认小IO桶对应后续decode。
旧代码没有DU reader预触页，Refresh会重新映射。**minor/major page-fault未采集，不能
由内核SPE样本推算。** 新版本off/read都复用映射，因此B0仅为历史参考；严格A/B须用新版本。

## 阶段基线（μs）

以下每行均n=377。Prepare包含Classify；不能相加。Classify exclusive已扣除嵌套等待，
helper在另一线程运行，不能与主线程时间相加。Commit列是当前`COMMIT_PREFETCH`口径，
不等价于整个系统的所有索引维护成本。

| full layer | Prepare p50/p95 | Prepare exclusive p50/p95 | Classify p50/p95 | Classify exclusive p50/p95 | Commit p50/p95 |
|---|---:|---:|---:|---:|---:|
| 3 | 28.92/34.99 | 0.53/0.99 | 28.38/34.27 | 27.39/33.47 | 0.27/0.75 |
| 7 | 29.36/37.26 | 0.59/1.29 | 28.78/36.34 | 27.84/35.38 | 0.31/1.05 |
| 11 | 32.75/41.08 | 0.69/1.55 | 32.09/39.92 | 31.24/39.02 | 0.38/1.35 |
| 15 | 28.91/36.62 | 0.53/1.03 | 28.32/35.84 | 27.40/34.72 | 0.25/0.82 |

Gather inclusive=exclusive；“到CQE”从该worker Gather结束计时，包含其他worker/回包等
剩余工作，**不是纯URMA传输时延**。这些值混合IO大小；优化对照必须另按IO分组。

| 操作/layer | Gather p50 | p95 | max | Gather结束到CQE p50/p95 |
|---|---:|---:|---:|---:|
| DU_AND_GATHER/3 | 8.76 | 65.08 | 1016.92 | 30.26/125.63 |
| DU_AND_GATHER/7 | 14.00 | 92.89 | 1112.93 | 38.87/170.20 |
| DU_AND_GATHER/11 | 18.19 | 99.06 | 1037.64 | 52.79/287.26 |
| DU_AND_GATHER/15 | 9.28 | 60.36 | 945.32 | 30.78/124.88 |
| GATHER_ONLY/4 | 8.85 | 62.32 | 1047.73 | 28.50/129.33 |
| GATHER_ONLY/5 | 8.68 | 61.06 | 1135.50 | 29.75/122.44 |
| GATHER_ONLY/8 | 14.07 | 88.13 | 1025.87 | 38.11/163.75 |
| GATHER_ONLY/9 | 13.85 | 89.04 | 1139.19 | 38.91/168.91 |
| GATHER_ONLY/12 | 17.85 | 95.01 | 1012.08 | 52.92/287.89 |
| GATHER_ONLY/13 | 17.96 | 102.16 | 1032.72 | 50.71/279.68 |
| GATHER_ONLY/16 | 8.83 | 57.27 | 955.85 | 见原报告 |
| GATHER_ONLY/17 | 8.47 | 62.46 | 940.88 | 见原报告 |

19090的1512条命令：total p50/p95=143.97/589.58、queue=27.22/251.33、
reply=102.87/346.50。它们是独立分位数，不能用p50相加还原total；本轮暂不优化queue。

## 内存样本证据与限制

- Gather共34217个SPE样本。两个libc源load PC：`0xffff83a29cf4`（988样本，DTLB miss364，
  weight p50/p95=254.5/775）及`0xffff83a29cfc`（960样本，miss309，254/717）。
  weight不是wall ns，不能求和作为函数时间；地址域仍需区分backing与未映射样本。
- layer5/IO0–99：fast/slow各89个ROI，wall p50=3.52/27.71μs，IO p50=17/21；
  用户态样本26/44，内核态0/651。该相关性不证明内核时间占比，也不证明是缺页。
- 同组backing源load：fast miss=5/8、miss weight p50=703；slow miss=2/2、p50=687。
  样本很少，slow并未显示明显更高的miss weight。
- layer12/IO100–199：fast/slow wall p50=19.55/64.36μs，IO p50=108/145。
  backing miss=10/14对6/10，miss weight p50=470对593.5；工作量不完全匹配。
- Classify layer7：fast/slow wall p50=26.06/33.39μs；token_slot样本全为TLB hit，
  weight p50=54/53；state_merge同为hit，p50=46/45。不能解释为统一的TLB长尾。

下一步证据链：同版本off/read → Gather软件minor faults是否下降 → Gather长尾是否下降
→ 剩余硬件DTLB miss及weight。预触可能改变短期cache状态；不是纯TLB控制实验。

## 来源 SHA256

```text
0420db45f5ce4c43cb02cc9dca1f7992a0083329b36738d1c4ced7d8d42bf6e2  prof/summary.txt
50b3f188e76843dd308a264ddf2a8ac9e0ef8e418ab8027372397cd2f9e0af7e  prof/diagnostics.txt
0a6c22a7eb35f06fdbbcbe98ade0f54731938aab08bd082866c006bbdeaa6289  prof/hotspot-classify.txt
c59250557789dacc1f4d0fb4d6875cbe6e2d5e2f56b1db91c00f2d0f112b9e00  prof/hotspot-gather.txt
f4e9f0a573b5aab29b6019118df34723a9cfa9d33d77685219994bc802d8ccb7  prof/roi-memory-compare.txt
1dce51d5b721a71cdceae490ddbc6204e4e7163e3639c53ee68f9543db9df6a3  prof/roi-2.txt
```
