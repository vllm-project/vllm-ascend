# GS32 底层运行时

生产路径使用标准 `torch.ops._C_ascend.mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz`，
源码位于 `csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz`，由 vLLM Ascend 常规扩展和 ACLNN 构建统一安装。
模型通过 `quantization=vq2a8` 选择量化方案；执行模式沿用上游 `enforce_eager` 和 `compilation_config`。
默认 decode 使用图回放，prefill eager；两者调用同一个完整 FFN 算子。

## 来源与接口

完整 FFN 在一次调用内完成 GateUp、SwiGLU、中间 MXFP8 量化和 Down，返回输出与中间量化 scale。
框架加载时将 source-v3 专家权重转换为算子要求的 NZ 布局，按专家顺序持有 Torch 张量。
算子注册、静态 shape/dtype、输出分配与工作区由标准 `_C_ascend` / ACLNN 接口管理，
不再加载独立 `.o`、桥接 `.so`、构建清单或 opaque FFN 计划。

当前支持 VQ2/VQ2、VQ2/MXFP4、MXFP4/MXFP4；MXFP4/VQ2 在加载时拒绝。
`swiglu_limit` 只支持 0（不裁剪）和 10；其他值明确报错。
VQ2 `out_dim_scale` 的 uint64 高 32 位须为零，低 32 位表示正有限 FP32，且该 FP32 低 13 位须为零。
加载器检查以上约束，不会截断 scale、改写 checkpoint 或静默切换后端。
格式本身的定义与运行时支持范围分开，详见[导出规范](vq2_mixed_gs32_export_spec_20261112.md)。

### 离线 scale repack

已有模型的 VQ2 `out_dim_scale` 若不满足低 13 位为零，按 [scale repack 命令](1.md)生成独立副本。
工具保留原模型，只清零 scale 低 13 位；现有加载限制保持不变。

## 完整 FFN 框架开销优化

使用上游 MoE token 分发、结果合并及并行通信接口。完整 FFN 的本地专家按逻辑编号递增存储，
设备计数检查负责拒绝缺席专家的非零计数，并生成安全计数和有效行范围。
已按专家分段的 token 直接进行激活量化，避免额外 gather/inverse 和归位复制。

激活准备仍保持自然输入列顺序、BF16 舍入、K32 E8M0 缩放和 FP8 字节语义；
只读取有效行，padding 的 FP8 字节为零、E8M0 为 127。输入非有限检查、路由检查、
中间 scale 和输出有限性检查汇总为每层设备状态，由 runner 在接受结果前统一消费。
标准算子的设备 tensor 参数不会逐值验证，因此不能仅凭算子注册成功取消这些检查。

暂不切换上游融合 route+quant：其 `is_mxfp` / prepare-finalize 分支同时改变输入 dtype、
scale 通信和权重方案，需要先独立验证量化字节、padding、非有限值与舍入顺序一致。
这不影响复用上游通信与 ACLNN 调用入口。每次 eager 输出及每个图捕获的存储独立，
不跨 layer、stream 或图桶共享可变工作区。

## 在目标主机上构建

在目标 Linux Ascend950 环境安装相互匹配的 CANN、Torch、TorchNPU、Triton 和 vLLM，
加载实际 CANN 环境后，在仓库根目录执行标准构建：

```bash
python -m pip install -e . --no-build-isolation -v
```

该命令同时构建 Torch 扩展与自定义 ACLNN 包。切换 CANN、宿主架构或算子源码后应重新构建，
不得复用其他架构的二进制或旧缓存。内网环境需提前准备标准构建的第三方依赖。

安装后可执行仅注册预检：

```bash
python tools/serve_vq2a8.py --model "$MODEL" --no-dspark --check-native-only
```

预检验证 `_C_ascend` 算子 schema，记录扩展和当前进程可见 OPP 库的路径、SHA256。
`schema_version=2` 启动记录包含 `quantization`、`operator`、`execution`、`artifacts`、
模型 config/index SHA256、代码版本与软件版本。`artifacts.opp` 在预检阶段可以为空，
`scope=registered_operator_and_visible_artifacts` 且 `device_execution_verified=false`；
这些记录不证明内核已执行或图回放已通过。

旧 `gs32_backend/fusion/execution/library/binary/runtime_dir` 参数全部拒绝。
现有 eager 开关为 `--enforce-eager`，图参数采用上游配置。

## DP-EP 通信与容量

启动器 `tools/serve_vq2a8.py` 默认保留 `--parallel-mode tp-ep`，`--ep-size 4` 表示 TP4+EP4、DP1。
选择 `--parallel-mode dp-ep --ep-size 4` 则表示 TP1+DP4+EP4，共使用四张卡。
DP 路径允许 MRV2、单节点、内部 MP 调度、DP2/DP4/DP8，保留原有 MRV1 的 TP/EP 路径。
外部或混合负载均衡、多节点、TP 与 DP 同时大于 1、EPLB、CP 和异步调度仍不开放。

DP 模式复制 Attention 和共享专家等普通层，路由专家按 EP rank 连续分片。
DP8+EP8 时 256 个路由专家每卡保存 32 个；普通层按八个 engine 复制。
source-v3 checkpoint 和原生投影格式不变。MoE 前按统一容量填充并收集各 DP engine 的 hidden states、
router logits 和 hash 路由 token IDs；每卡只计算本地专家，经 DP reduce-scatter 后恢复各 engine 的原始 token 顺序。
空闲 engine、不同长度请求和部分请求结束仍需要正确参与通信，不能跳过这些 rank 的 collective。

`--max-num-seqs`、`--max-num-batched-tokens` 均是每个 engine 的限制，默认序列上限仍为 1。
decode 图按本地序列上限生成图桶；专家运行时预留的路由容量为 `DP数 × 最大本地图桶 × top-k`，不除以 EP 数。
例如 DP4、本地 B16、top-k=6 时每个专家 bank 预留 384 行，服务全局活动序列上限为 64。
DP1 的原容量公式保持不变。prefill 使用实际调度 token 预算，不沿用 decode 图容量。

[吞吐测试](vq2a8_batch_throughput.md)默认四卡，可选 TP1/2/4/8 或 DP2/4/8。
下表列出部分拓扑的起始预算，实际容量及数值仍需对应硬件验证：

| 配置 | 服务端和客户端共同修改的参数 | 服务端 token 预算 |
| --- | --- | --- |
| TP4+EP4 | `--parallel-mode tp-ep --ep-size 4 --max-num-seqs 64` | `--max-num-batched-tokens 8192` |
| TP1+DP4+EP4 | `--parallel-mode dp-ep --ep-size 4 --max-num-seqs 16` | `--max-num-batched-tokens 2048` |
| TP8+EP8 | `--parallel-mode tp-ep --ep-size 8 --max-num-seqs 64` | `--max-num-batched-tokens 8192` |
| TP1+DP8+EP8 | `--parallel-mode dp-ep --ep-size 8 --max-num-seqs 8` | `--max-num-batched-tokens 1024` |

八卡使用 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`。
表中配置的全局活动序列上限均为 64，扫描并发 1～64，保持输入输出长度、请求数和重复次数一致，并更新测试备注。
DP8 每 engine B64 则对应全局配置上限 512；省略客户端 `--concurrency` 时会扫描到 512，默认每档请求数为当前并发的 4 倍，最高档为 2048 个。
这些是配置上限，实际容量和吞吐以测量为准。
停止前一套服务、释放显存后再启动另一套服务。
相同 KV 字节预算不保证相同有效 token 容量，DP 复制普通层后的权重与图内存也需重新测量。
DP8 已补齐 CPU 通信、容量和启动参数测试，尚未完成八卡 NPU 真权重验收；应先执行
[独立 DP 整模验收](vq2a8_npu_ci.md#dp-ep-整模型验收)，再测吞吐。该验收不加入默认一键 CI。

## 验证

CPU 接口与格式约定测试使用真实的 CPU Torch 运算，以及独立的 NumPy/`ml_dtypes` 参考计算。测试将选定模块与引擎初始化隔离，不以模拟执行代替 NPU 验证。

```bash
python -m pip install pytest torch "numpy==1.26.4" regex safetensors "ml_dtypes==0.5.4"
python -X utf8 tools/run_vq2a8_cpu_tests.py
```

在目标 NPU 上，以下测试覆盖初始激活量化、设备路由、真实专家完整 FFN 数值及图捕获回放。
`$MODEL` 必须指向 source-v3 混合 checkpoint；组件测试读取选定专家，不启动整模型服务。

```bash
ASCEND_RT_VISIBLE_DEVICES=4 python -m pytest -vv -s -x \
  tests/e2e/nightly/test_vq2a8_gs32_activation.py \
  tests/e2e/nightly/test_vq2a8_gs32_device_routes.py \
  tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py \
  tests/e2e/nightly/test_vq2a8_gs32_grouped_operator.py \
  --vq2a8-model "$MODEL"
```

完整 FFN 使用测试专用官方 GMM oracle；测试保留动态路由、热点、空 rank、无效输入恢复及多个图桶。
图验收还会输出 `VQ2A8_GS32_FULL_FFN_TIMING`：6/384 行各预热 3 次、测量 5 次，记录 eager 与 graph 的
NPUEvent 原始耗时和中位数，排除输入拷贝及 owner 状态读回。该数据用于同环境版本对比，不设固定时延阈值，
也不能替代整模型吞吐或端到端延迟。
完整 FFN 文件新增 `test_gs32_full_ffn_full_ep_inventory_profile`，在真实 checkpoint 中选择一个 EP4 rank 的完整本地专家库存，
测量 6/384 routed rows 的 eager/graph，以及 4096 rows 的 eager prefill。覆盖空路由、均匀路由、各精度组合热点与倾斜路由；
记录捕获耗时、已分配/保留/峰值显存、capture owner 存储、Host 提交与设备事件耗时，并交替回放两个图桶 100 次检查地址、所有权与活跃显存稳定。
输出 `full-ep-ffn-profile.json`，同一 JSON 以 `VQ2A8_GS32_FULL_EP_PROFILE=` 打印到测试日志。
一键 CI 校验报告与本轮模型、产物的关联后，将报告另存到结果目录，并在汇总中记录路径和 SHA256。
这是单卡上真实 EP 本地库存的测量，不包含 HCCL 和整模型延迟；独立数值 oracle 仍由三种真实精度组合用例承担。
比较优化前后时，固定服务器、卡、checkpoint、路由、图桶和 CANN，分别重建各版本产物并保留哈希；
随后按吞吐文档用相同配置重复测试 TTFT、TPOT 和吞吐，不能把减少 Host 检查直接等同于图回放提速。

整模型多卡、B64、答题精度和服务性能分别按 [NPU CI](vq2a8_npu_ci.md)、[精度](vq2a8_accuracy.md)
和[吞吐](vq2a8_batch_throughput.md)指南验证。CPU 测试和历史结果不能代替本次目标环境验收。
