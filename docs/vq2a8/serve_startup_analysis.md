# serve.md 启动失败分析与修改

分析日期：2026-11-29。日志：[serve.md](serve.md)，服务启动于 14:41:53，代码提交 `1ff0edf57`。

## 日志能确定的原因

服务在模型构造阶段创建 MC2 通信器时失败，尚未开始请求，也未安装 A/B 的 gather 替换。
用户已确认 0、1、2、3 号卡没有其他任务。本次不按同卡任务竞争处理。

完整日志中，四个 rank 都报告了相同的初始化错误：

| rank / Device | PID | serve.md 行号 | 错误 |
| --- | --- | --- | --- |
| 2 | 179457 | 294 | EI0009，network port down |
| 3 | 179458 | 381 | EI0009，network port down |
| 1 | 179456 | 467 | EI0009，network port down |
| 0 | 179455 | 553 | EI0009，network port down |

调用链是：

```text
DeepseekV4MoE.__init__
  → setup_moe_comm_method
  → MC2CommImpl
  → TokenDispatcherWithMC2
  → backend.get_hccl_comm_name(local_rank)
  → hcclCommInitRootInfoConfig
  → error code 19 / EI0009 / The network port is down
```

`get_hccl_comm_name` 不只是读取一个名称；当通信器尚未初始化时，它会触发底层 HCCL 初始化。
这一行为也可以在 [torch-npu v2.10.0 的实现](https://github.com/Ascend/pytorch/blob/v2.10.0/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp) 中确认。

前面的 Gloo 日志表示 CPU 侧进程连接成功，不能证明 NPU 参数面通信成功。
随后 `WorkerProc failed to start` 和 `EngineCore failed to start` 是上述异常的传播。
DeepSelect 缺失、Triton 弃用、Mamba 回退等警告不是本次 traceback 指向的失败原因。
日志没有证明光模块损坏，也没有给出足够证据确定是某个 HCCL 环境变量错误。

因此，本轮的直接原因可以定位到 MC2/HCCL 通信器初始化；所选网络端口为何不可用，仍需底层通信现场才能继续区分。
不能把 `EI0009` 改写成“内存不足”“卡被占用”或“量化计算算子出错”。

## 代码为什么会走到这里

当前 GS32 的 `gs32_mc2_enabled()` 根据硬件 ABI、模型形状和推测解码配置决定是否允许 MC2。
硬件提供 MC2 算子接口，不等于当前部署的 MC2 通信链路已经可用。
满足条件后，`setup_moe_comm_method()` 在加载模型时就实例化 MC2，尚未执行任何 decode 请求也会触发失败。

原先已有 GS32 AllGather 执行路径，但启动器没有明确选择它的选项。
`enable_fused_mc2=0` 也不是关闭所有 MC2：它关闭的是融合 MC2，与这里实例化的普通 `MC2CommImpl` 不同。

## 本次修改

增加 `--moe-comm-method auto|allgather`，通过 `additional_config.vq2a8_moe_comm_method` 传入：

- `auto`：保留原逻辑，符合条件时注册并选择 MC2。
- `allgather`：模型构造和运行时选择使用同一个条件，同时禁止 MC2 实例化和后续切入 MC2；EP4 继续生效。

没有捕获 HCCL 异常后临时回退。通信方式在启动前确定，所有 rank 使用同一配置，避免部分 rank 创建 MC2、部分 rank 改用 AllGather。
已有的 MC2 逻辑进程组仍可创建，但这个选项不会通过 MC2 dispatcher 请求初始化其原生通信器。

普通 `tools.serve_vq2a8` 默认保持 `auto`。
本次 `tools.compare_vq2a8_gather` 的两组默认一起改成 `allgather`，让原命令即可尝试绕过已确认的失败位置。
服务日志会输出 `VQ2A8 MoE uses AllGather with EP4; MC2 communicator initialization is disabled.`。
通信方式也会写入运行记录、总汇总和对照报告。

这是明确的 MC2 绕过措施，不是已经验证的链路修复。
AllGather 仍需要正常的 HCCL 通信；如果底层通用链路不可用，服务可能在后续普通通信中报错。
这时继续调小 token 预算或内存比例不能解决该问题，也不能把更换 HTTP 端口当作修复 NPU 网络端口。

## 执行命令

```bash
cd /home/g00872988/vllm-ascend-vq2a8
python -m tools.compare_vq2a8_gather
```

需要恢复原来的自动通信策略时：

```bash
python -m tools.compare_vq2a8_gather --moe-comm-method auto
```

新的 A/B 应在相同的 MoE 通信方式下比较。改变通信方式可能影响内存布局和执行时序；
若两组都通过，只能说明在该配置下未复现，不能认定旧的 gather 段错误消失。

## 验证范围

CPU 回归覆盖 TP4/DP4 的 AllGather 选择、禁止 MC2 构造、普通 auto 行为、参数校验，以及 A/B 参数和报告一致性。
三个相关测试文件合计 208 项通过、1 项跳过；另外补充了平台配置接纳该选项的 UT，该项需要 vLLM 测试环境，本地未执行。
没有在本地执行 950DT 启动或真实权重请求；能否通过本次通信初始化和后续推理，需以服务器运行结果为准。
