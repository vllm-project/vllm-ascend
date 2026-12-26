# C2/C3 离线统计与论文图表

本工具读取已有结果包，核对覆盖率、汇总统计并绘图。输入目录保持不变。

## 统计范围

主矩阵见 [matrix.json](matrix.json)。

- C2：H32，BS=1/2/4/8/12/16/24/32。
- C3：同样八档 BS，固定 7 worker，原有 G16 并发策略。
- 两组均为每请求四路 union miss=100/200/300/400/500/1024/2048，各 56 点。
- 首轮统计使用 1 次运行、5 轮预热和 50 轮正式采样，随机种子为 41。

## 最小结果包与运行

每个输入目录需保留 `run.json`、`cases.json`、`commands.json`，以及已有的
`sfa_results.csv`、`cpu_session_results.csv`。建议同时带上 `source/hashes.json`。
不需要传 raw msprof、原始日志、巨型 trace 或输入 Tensor。


```bash
python -m pip install -r plot/requirements.txt
python plot/components.py --inputs tmp/old-run tmp/new-run --output tmp/c2c3-plot-v1

# 不装Matplotlib也可先看覆盖和 CSV。
python plot/components.py --inputs tmp/old-run --output tmp/c2c3-coverage --data-only
```

绘图默认force：可以反复使用同一个输出目录，本次生成的同名CSV、清单和PDF/PNG直接覆盖，
无需额外参数；不会递归清空目录。若输入分组或输出格式改变，旧文件可能保留，
本次有效图表以`manifest.json`的`figures`清单为准。待补点见 `coverage.csv`。

## 文件与口径

| 文件 | 含义 |
| --- | --- |
| `normalized_rows.csv`、`normalized/` | 带来源身份、原 repeat、资格和原因的逐运行数据；旧点及失败行保留 |
| `coverage.csv` | 每个兼容来源组的完整56格；成功、缺失、失败、短采样、样本不足、配置不符分别列出 |
| `aggregates.csv` | 有效点的等权均值、独立运行 n、样本标准差、派生比值 |
| `plot_points.csv` | 完整坐标网格与实际数值，缺失保持空白 |
| `native_drift.csv` | 两次子运行各自的 Native，以及有符号绝对/相对漂移；不自动校正 |
| `c2_tables.md` | C2按miss分节的完整Markdown表：绝对时延、各自Native参考、增量/比例、加速比、Native漂移及n/状态 |
| `summary.md` | 中文摘要、实际 n/56、未完成的 repeats、未知元数据及结论限制 |
| `manifest.json` | 输入文件hash、兼容来源组及配置、工具/样式/数值文件hash、图清单 |
| `<cohort>/` | 分组 PDF/PNG：C2时延/增量/比例/加速比、C3两种阶段图、覆盖矩阵 |

相同结果包的精确副本去重。不同目录的 `repeat_0` 是不同运行，保留来源身份；同一身份
内容冲突立即失败，不选最快值。静态参数、相关源码hash、设备、CPU绑定或worker数量不一致时，
分为不同 cohort 单独输出，不混成同一曲线。缺少信息标 `unknown`，不将文档默认值
当作实测配置；缺失hash不能证明源码一致，源码hash也不能证明部署的OPP一致。

正式点要求 status=ok、warmup5/iterations50/valid_samples50、seed41及主配置匹配。
warmup1/iterations2 等短 smoke 不能充正式覆盖。计划3次、只成功1次的点可以作为首轮
临时结果，但显示 `n=1/requested=3` 和 partial；不假装三次均已完成。

每行是一次进程内50轮的均值；多次独立运行等权聚合。n=1不画误差条，不能把50个迭代
当成50次独立实验。多次运行的绝对时延/配对增量误差条为运行均值的样本标准差；百分比
由聚合后的均值之比重算，不平均各次百分比，也不擅自构造比例误差条。负增量保留。

C2 的 Scatter 和 Resident 来自两个子运行，各保留自己的 Native 参考。
`Scatter/Resident` 是跨子运行的加速比，不是同进程配对的纯 Scatter 指令成本。
先逐配置计算，再取几何平均，明确观测子集 n/56；不完整时不能称全矩阵平均。
Native 漂移单列，不丢弃慢轮次或自动归一化。

C3 是 Prepare/Gather/Commit/Total 的整批墙钟；Prepare不是纯DU/Plan。
输入结果CSV已经对G0/G1去重，绘图不能再相加。Gather GB/s使用有效payload和Gather均值，
不是网络带宽；旧M0带宽保持空白。补充点只保留逐行数据，不混入主图/主几何均值。

C3默认展示两组图，不改变采集矩阵、有效点聚合与56格覆盖统计：

- `c3_stages.pdf/png`：固定miss=100/300/2048三个分面，横轴为八档BS。
- `c3_stages_by_bs.pdf/png`：固定BS=8/16/32三个分面，横轴miss=100/200/300/400/500。
- 两组均堆叠Prepare/Gather/Commit，并显示Total标记；缺失组合留空，不插值。

Prepare从本批第一个`Session::Start()`前，到全部group的`PollPrepare()`成功后：
包含命令校验/状态占用、任务发布、主/辅线程归并四路有序TopK、union hit/miss分类与
本地route生成、victim/slot分配、reply offsets和metadata布局计算，以及线程调度/轮询等待。
KV payload复制不在该区间；但records实际写入和routes打包也有一部分在Gather，
所以Gather也不是纯memcpy。fixture构造、内存/线程初始化与最终验证不在这两个阶段内。

## 只改样式，不改数据

[style.json](style.json) 管理全局和各图的标题、轴标签、图例、颜色、线型、字号、
画布大小、facet列数、DPI和输出格式。复制后传 `--style <自己的JSON>` 即可。
自定义JSON按字段递归覆盖默认样式，可只写要调整的键；数组整体替换。
两个C3图各自的`batches/misses`字段控制展示子集，不能用来改变数据资格或覆盖矩阵。
`tables.c2.precision/pct_precision`控制Markdown显示精度，`--data-only`也会输出表格。

- `data.py` 只用标准库做数据处理，不导入 Matplotlib、不读取 style。
- `render.py` 只消费已计算好的点；使用 Agg，无桌面环境要求。
- `tables.py`只将同一组聚合结果格式化为Markdown，不导入绘图库。
- `components.py` 组织完整流程，并保存样式快照和数据hash。
- 缺失BS使用完整轴位置与NaN断线，不跨缺口连线、不插值。
- 不同style运行的 `aggregates.csv`/`coverage.csv` 数值应完全相同。

旧采集器自动产出的 `figures/*.svg` 仍是诊断图，可能要求全部repeat完成；论文图以这里
明确记录 n 的结果为准。C1/C5–C8 暂未迁入本流程。
