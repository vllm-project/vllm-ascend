# 内部源码快照

## C8 MTP 算子

当前仓库中的下列目录来自内部仓库：

- 原仓库：`git@github.com:xiaohu9/nanovllm-DSA-offload.git`
- 原分支：`sfa_c8_mtp`
- 固定提交：`06be4016de2a6c68b004369b1eb58a6f3c993f5c`
- 提交说明：`补充文档说明`
- 快照日期：2026-08-17

该快照当前保留的 CANN 算子源码为：

- `A5KvcacheScatterCopyC8`
- `A5SparseTailAttentionMtpC8`

源码已经并入 `csrc/src/`，Torch adapter 已经并入 `torch_extension/csrc/`，不使用
Git submodule，也不在运行时依赖兄弟目录。当前仓库的构建、测试和接口适配可以在
vendor 快照之上继续演进；同步上游时应重新记录来源提交，并保留本仓库的 Hcomm、
AIV completion scatter 和统一 OPP 构建改动。

### ops_a5 性能优化版 MTP3 LIDU

矩阵使用的 `A5FusedLiManageMtpC8` 已替换为内部 `ops_a5` 性能基线：

- 原仓库：`git@github.com:xwLearnsLLM/nanovllm-DSA-offload.git`
- 原分支：`ops_a5`
- 固定提交：`2802bddfc895d6e0fffe8b4e9cdbe55190230d8d`
- 提交说明：`test: 增加 C8 综合组图用例`
- 快照日期：2026-08-31
- CANN 算子：`A5FusedLiManageMtpC8`

该版本固定服务 MTP3（每请求四路 query），使用四路 LI route、request-level union
和专用 workspace/payload，不再使用原 `sfa_c8_mtp` 快照中按 request 串行执行多路
query 的 correctness-first kernel。来源 CANN ABI 新增每路 `topk_source_ids` 和
`topk_miss_count` 输出；本仓库 `_out` 热路径要求调用方预分配这两个 buffer，同时
保留原有五返回值 Torch 接口，避免上层 Hcomm 和矩阵 mode 改名。

算子依赖的 `arch35_payload_c8/` 和 `a5_fused_li_manage_classify_vf.h` 在来源仓库中
位于 `fused_li_manage_c8/op_kernel/`。当前仓库将这组 header 一并复制到 MTP3
算子的 `op_kernel/` 下，使 `A5FusedLiManageMtpC8` 的构建不依赖是否同时启用另一
个算子，也不会误用本仓库旧快照中的 C8 LI payload。

来源仓库在 Ascend950DT_9581、BS=32、MTP3、N=32、序列长度 131072、C=12288、
每路 miss=100/union miss=300 下报告：官方 C8 LI 为 349.555 us，优化版
LIM-MTP3 为 479.857 us，额外 DU 开销 130.302 us。本仓库仍以相同机器上的 msprof
task-time 复测结果为准，不直接把来源 Event 数据作为当前准入结果。

## 已移除的历史算子

910B/910_93 标准 LIM（`ops_lim_standardization@876665fa`）、非 MTP C8 LIM/SFA
已从源码、Torch 接口、构建和单测中删除；历史实现可由 Git 恢复。
A5 保留 MTP3 LIDU、MTP SFA、LISSend/CopySFA 和 C8 Scatter。

## 全局有序 C8 QLI 原型

`A5QuantLightningIndexerSorted` 位于
`csrc/src/quant_lightning_indexer_sorted/`。它的 QLI device headers 来自 CANN 官方
`ops-transformer` 仓库：

- 原仓库：`https://gitcode.com/cann/ops-transformer.git`
- 原分支：`master`
- 固定提交：`03aaa5a141d3f3af22f5613d0030174a69044696`
- 快照日期：2026-09-04
- 原目录：`attention/quant_lightning_indexer/op_kernel`，以及其依赖的
  `attention/lightning_indexer/op_kernel/arch35/vf`
- 许可证快照：`op_kernel/vendor/LICENSE.ops-transformer`

官方 Cube、向量归约、直方图 TopK、分核与 workspace 流程保持不变。本仓库仅在
该快照的 A5 Vector `ProcessTopK` 写回前增加 2048 元素全排序，并使用原算子的
tiling 字段布局和全核调度。此前基于单路 `fused_li_manage_c8` service 自行扩展
MTP3 的实现已移除，因为它生成的 TopK 集合不能与官方
`aclnnQuantLightningIndexer` 保持一致。

排序先把 token ID 编成单调 float key，以 `Sort32` 生成 64 个有序段，再经过三层
`MrgSort4` 合并为单一升序段。实现只复用 QLI TopK 完成后的 UB buffer，不新增第二
个 kernel launch，也不改变 `QuantLightningIndexer` 和现有 LIDU 算子的 ABI 或
输出顺序。当前原型固定 MTP3（每请求四路 query）、N=32、FP8 E4M3、TopK=2048；
接入 Remote Offload 主链前，先由
`test/test_quant_lightning_indexer_sorted.py` 对照官方 QLI 验证逐行集合等价和全局
升序。
