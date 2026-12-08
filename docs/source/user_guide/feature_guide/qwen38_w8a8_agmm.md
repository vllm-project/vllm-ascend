# Qwen3.8-27B W8A8 QKV AGMM

为 dense `qwen3_5_text` 的 Full Attention `qkv_proj` 接入动态 INT8
AllGather + MatMul，使用 `torch_npu.npu_all_gather_base_mm`，显式选择
`comm_mode="aiv"`。FFN gate/up 和 GDN 输入投影保留独立 AllGather。
35B/397B MoE 不在本次 PR 范围。

## 配置与适用范围

在 `--additional-config` 中设置：

```json
{
  "enable_flashcomm1": true
}
```

启用 FlashComm1 后，符合条件的 QKV AGMM 和输出 MMRS 自动生效，
无需单独的融合开关。FlashComm1 提供 dense SP 布局。无需额外融合算子包，
需配套 torch_npu 导出带量化 scale 参数的原生接口。

模型接线限定 TP2/TP4、PP1、动态 per-token 激活量化与 per-channel INT8
权重量化，无 bias、LoRA、PCP/DCP、layer scaling 或其他投影 custom op。
运行时还检查硬件能力和原生接口；原有 A2/A3 能力检查保留，本次性能验证仅覆盖 A3。
TP8 不安装量化融合。

27B dense 的 QKV AGMM、FFN down MMRS 和 Full Attention o MMRS 统一使用
**全局算子 M≥2048** 的门槛。AGMM 的 M 为本地 SP 行数乘 TP，包含 padding，
与单条请求的上下文长度不同。阶段不参与判断，大 M prefill 和混合批次可使用融合，
较小 M 使用 AllGather 后的原量化投影。已测 C8/C32 纯 decode 的 M 小于门槛，
使用普通路径；本 PR 不声明纯 decode 性能收益。

## 数据布局与通信归属

每个 SP 分片持有完整 hidden 行，先在本地执行 per-token 动态量化。
AGMM 聚合 INT8 行及对应 token scale，与本 rank 的 `[K, N_local]` INT8
权重和 per-channel scale 相乘。直接使用已加载的 ND/NZ 权重，每次读取
当前 weight scale，不维护额外的转换权重副本。

投影在融合和回退时都接管 AllGather，decoder 跳过对应外层通信。
QKV 结果按 `positions` 裁掉尾部 padding 后再进入 RoPE/Attention。
AGMM 和 MMRS 分别管理自己的 collective；collective 失败时直接传播异常。

分支由 tensor shape 决定，图捕获与回放使用相同路径。启动 profile 的大 M
也可能触发一次性的 `Layer W8A8 AGMM fused path active for ...` 日志，
该日志只能说明某次投影选择了融合分支。

## 性能与验证

2026-12-08 在真实 Qwen3.8-27B W8A8、A3 TP2/TP4 上验证两项融合组合：

| TP | Prefill TTFT 加速比，M=2048–8192 | 正常 E2E output tokens/s 增益 |
| --- | ---: | ---: |
| TP2 | +1.97%–+3.53% | +2.33% |
| TP4 | +2.37%–+4.46% | +1.77% |

Prefill 为 C1、输出 1 token；E2E 为 C32、自然文本 2K/4K/8K 长度桶，
对应输出 64/128/256 token。以上为同 seed 配对后三轮增益的中位数，
属于 AGMM+MMRS 组合结果，不拆分为单项算子贡献。
完整启动参数、指标定义与限制见 [Prefill 与端到端报告](qwen38_w8a8_dense_m_threshold.md)。

自动接入版本通过 489 项相关 Linux CPU UT；此前测量版本通过 10 项双卡 NPU 数值测试。
NPU 数值测试覆盖 ND/NZ、rank-local 输入/scale 和 padding，使用
`rtol=0.02, atol=0.125`。完整任务精度评测仍待完成。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
  tests/ut/ops/test_agmm.py tests/ut/ops/test_mmrs.py \
  tests/ut/patch/worker/test_patch_qwen3_5_sp.py \
  tests/ut/device/test_device_op.py tests/ut/device/test_hardware_profile.py \
  tests/ut/test_ascend_config.py

pytest -q -s tests/e2e/pull_request/two_card/ops/test_agmm.py \
  tests/e2e/pull_request/two_card/ops/test_mmrs.py
```
