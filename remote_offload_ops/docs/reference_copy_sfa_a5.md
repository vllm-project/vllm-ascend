# A5 Copy / split / fused 参考算子

## 来源和范围

来源仓库：[xwLearnsLLM/vLLM-ascend-DSA](https://github.com/xwLearnsLLM/vLLM-ascend-DSA)，
分支 `ops_lidu_scattercopy_sfa_a5`，固定提交
`0fc1c89e71fe6375512379cb86c7fbe190ab6f1d`。
入口是源分支的 `tests/test_fused_copy_sfa_c8.py`（目录名为 tests），调用关系在
`tests/_fused_cases.py::DeviceCase`。源代码已有的版权、LICENSE 和 UPSTREAM.md 保留。

| 测试路径 | 实际执行 | 是否掩盖搬运 |
| --- | --- | --- |
| `copy` | `VllmA5KvcacheScatterCopyC8` | 仅搬运，不计算 attention |
| `sfa` | 官方 `torch_npu.npu_kv_quant_sparse_flash_attention` | KV 已安装，无搬运 |
| `split` | 上述 Copy → 官方 SFA，两次 launch、同流 | 无；SFA 等待整个 Copy |
| `fused` | `VllmA5FusedCopySfaC8` | 源实现的 source-aware gather；大 plan 有先 copy 再 SFA 的回退 |
| `remote` | 本仓生产 `A5CopySfaMtpC8` | 预置 ready 回包，包含 miss plan、KV安装与mirror更新；不含网络等待 |

**split 不是一个融合算子。** 源融合实现的任一请求 union copy count 超过512时，
整次调用走 UnionCopy＋全核同步＋SFA；1000/2048 miss 的 fused 不能当作小 miss
融合流水的线性延伸。本次保留原算法，不调整该阈值、数学计算和设备流水。

文件对应关系：

- 源 `csrc/src/kvcache_scatter_copy_c8` → 本仓 `csrc/src/reference_kvcache_scatter_copy_c8`。
- 源 `csrc/src/fused_copy_sfa_c8` → 本仓同名目录；其内部依赖全部保留。
- C++ wrapper 改用本仓 `custom` namespace 的独立名称和 `EXEC_NPU_CMD_ORDERED`，
  不覆盖原有 KSC/远端 CopySFA。保持 caller-owned、返回 `()` 的 schema。
- 融合 wrapper 使用本仓普通 workspace 分配方式，**未引入源分支专用的
  per-stream workspace cache**；设备实现相同不等于 Host launch 开销完全相同。
- 本仓 `test/reference_copy_sfa_a5.py` 的逻辑 fixture、物理页表、golden、
  DeviceCase 改编自源 `tests/_fused_cases.py`，官方 SFA 调用来自 `tests/_attention.py`。
  新入口调用真实设备算子；没有引入源码抽取/stub 单测。
- 单测只提供 eager。没有搬入源分支的全部 first-fill、Graph、workspace 专项测试。
  数值验证严格失败，不继承源测试针对官方 padding 精度的 XFAIL 豁免。

## 接口

```python
torch.ops.custom.a5_reference_copy_c8(
    hbm_kv, source_kv, hbm_table, source_table,
    copy_src_ids, copy_dst_slots, copy_counts,
)  # -> None

torch.ops.custom.a5_reference_fused_copy_sfa_c8(
    query, hbm_kv, source_kv, hbm_table, source_table,
    slots, source_ids, query_miss_counts, actual_q, resident_lengths,
    copy_src_ids, copy_dst_slots, copy_counts, scale, attention_out,
)  # -> None
```

| 参数 | dtype / shape | 含义 |
| --- | --- | --- |
| query / attention_out | BF16（算子也支持FP16）/ `[T,H,576]`、`[T,H,512]` | 单测 T=4B；H=32/64/128 |
| hbm_kv / source_kv | INT8 / `[pages,128,1,656]` | FP8 latent＋RoPE＋scale 的原始字节，不是 INT8 数值 KV |
| hbm_table / source_table | INT32 / `[B,page_capacity]` | 每请求逻辑页→物理页 |
| slots / source_ids | INT32 / `[T,1,2308]`（兼容旧2304） | 配对 destination slot / source token；每 query miss 在前 |
| query_miss_counts | INT32 / `[T]` | 每 query 引用数，不是 union 数 |
| actual_q / resident_lengths | INT32 / `[B]` | TND累计 query 行数 / HBM逻辑可见范围 |
| copy_src_ids / copy_dst_slots | INT32 / `[B,1,16384]` | 每请求 union 去重的搬运 plan |
| copy_counts | INT32 / `[B]` | 本请求实际复制 token 数，单测精确取 --misses |

两种 source 都无需内存池：

- `--source ready`：预置普通 HBM 源，复制 HBM→HBM。
- `--source dram`：源使用 `empty_with_swapped_memory`，本地 DRAM→HBM；
  缺少 swapped 支持则报错，不静默换成 HBM。所有输入在脚本内生成，无需数据缓存文件。

## 编译与测试

沿用当前 C8 msopgen 工程，新增两个 VllmA5 ACLNN 名称。需要重编 **C8 OPP＋Torch extension**，
不需要重编 Pool/hcomm。先加载服务器对应的 CANN 环境，再在仓库根目录运行：

```bash
BUILD_JOBS=32 bash csrc/build_c8_ops.sh
(cd torch_extension && MAX_JOBS=32 python3 setup.py build_ext --inplace)

python3 test/test_fused_copy_sfa_c8.py --device npu:2 \
  --bs 32 --heads 32 --misses 0 100 300 500 1000 2048 \
  --source ready --warmup 1 --iterations 3

# 只测没有掩盖的 Copy→官方 SFA，以及各自独立的耗时
python3 test/test_fused_copy_sfa_c8.py --device npu:2 \
  --bs 24 --misses 400 --source ready --paths copy sfa split

# 改为本地 DRAM 数据源
python3 test/test_fused_copy_sfa_c8.py --device npu:2 \
  --bs 8 --misses 100 500 --source dram --paths copy sfa split fused

# 同一次进程比较官方SFA、vendor fused和生产远端CopySFA（不启动Pool）
python3 test/test_fused_copy_sfa_c8.py --device npu:2 \
  --bs 32 --heads 32 --misses 0 400 --source ready --paths sfa fused remote

# 仅采集一次生产CopySFA；先用上面的命令完成正确性验证
python3 test/test_fused_copy_sfa_c8.py --device npu:2 \
  --bs 32 --misses 400 --source ready --paths remote \
  --skip-verify --warmup 0 --iterations 1
```

BS允许正整数，unit矩阵取1/8/16/24/32。每请求 union miss 取0/100/300/500/1000/2048，
同时允许400等诊断值。实际搬运字节为 `B × misses × 656`，不乘四路 query。
每条路径、每轮计时前均恢复目标 HBM 的初始数据；SFA-only 则使用已经安装的正确数据。
验证检查整个 HBM、独立 CPU attention golden 和 plan 的 union；split 不会提前填好
fused 的输入。默认每路径先多一次验证调用，然后 warmup＋iterations；验证不开计时。

输出 `REFERENCE_COPY_SFA_RESULT` 和末尾汇总，报告各路径 Event 的 mean_us/p50_us。
split 的 Event 包含两个 kernel 及中间 launch gap，不是两项单测平均值相加。
Event不是最终性能验收口径；可由 msprof/msopprof 包住此脚本采集真实 kernel。
采集时用 `--skip-verify --warmup 0 --iterations 1 --paths split --misses 400`，
此时恰好一次 Copy＋一次官方 SFA，仍有输入生成/重置 kernel；按算子名筛选。
skip-verify 的结果明确记录 verified=false，不能代替前一次正确性测试。

默认ready、H32、BS<=32会额外运行remote；其它配置默认保留四条参考路径。
显式选择remote时要求上述配置，不静默替换算子。`--paths remote`的被测kernel名为
`A5CopySfaMtpC8`，不是`VllmA5FusedCopySfaC8`；初始化/重置仍有其它设备操作，需按名筛选。
末尾统一输出例如（数值为实际测量值）：

```text
bs=32 miss=400 source=ready path=remote tail_tokens=260 mean_us=... p50_us=...
```

## 与当前远端 CopySFA 的可比边界

五条路径使用同一query、随机物理页表、源KV、union miss和attention token集合。
按照远端算子的固定定义，**最后一路tail为260，四路分别257/258/259/260**；
不是64，也不是每query都260。为对齐此工作量，参考fused的host校验/tiling和两处
索引stride扩展为兼容2304/2308；不改远端CopySFA，不改vendor的数学流水与512阈值。
tail在HBM cache后连续放260条，不能对256取模；避免末四条覆盖最前四条。

参考copy/sfa/split/fused没有completion或mirror维护。remote使用CPU生成的生产v3
`records[token,slot,victim]`、payload和逐query routes，通过既有隐藏mock runtime预置
HBM回包及ready completion；不需要Pool/hcomm。负数prepared编码、随机victim、共享
miss唯一安装位均参与真实kernel验证，结果检查整个HBM、mirror、status和独立attention golden。
query中的miss顺序与routes对应；record自身按token排序。不同路径内部的attention顺序
可以不同，但参与softmax的token集合相同，按原精度容差比较。

预置只发生在计时外；同一固定工作量的多次launch复用ready generation和不可变回包，
每轮恢复HBM、mirror、ticket、status。没有在途kernel时才复用/释放mock；这不验证跨轮
网络可见性、DU吞吐或APPLIED。remote耗时包含本地读取已ready completion和回包的开销，
不能拿它代表真实内存池端到端延迟。此次需重编参考C8 OPP＋Torch extension，Pool/hcomm不变。

- [x] 引入原设备 Copy、fused 和独立 Torch 接口，接入 C8 构建。
- [x] ready/DRAM 两类真实算子测试及 copy/sfa/split/fused 时间输出。
- [ ] 服务器 CANN 编译、设备正确性与性能验证。
- [x] 同脚本加入ready remote；统一slots/tail/数据集合，明确mirror维护的功能差异。
- [ ] 服务器验证新增remote对照及参考fused的2308宽路径。
