# MXFP4 SIMD Hadamard

## 功能说明

在 Ascend 950 上对每组 256 个 BF16 元素执行快速 Hadamard 变换。蝶形计算使用 FP32，结果写入调用者提供的 BF16 `out`。设 `R = diag(signs) @ H256 / 16`，`inverse=False` 计算 `x @ R`，`inverse=True` 计算 `x @ R.T`。可用于 Q/K/V 正向旋转或 Attention 输出逆旋转。

## 参数说明

| 参数 | 方向 | 类型 | 约束 |
| --- | --- | --- | --- |
| `value` | 输入 | BF16 | 至少一维，最后一维为 256 的正整数倍，支持非连续输入 |
| `signs` | 输入 | FP32 | 连续 `[256]`，对应旋转矩阵首列乘以 16，元素为 `+1` 或 `-1` |
| `inverse` | 属性 | `bool` | `False` 为正向旋转，`True` 为逆旋转 |
| `out` | 原地输出 | BF16 | 连续，形状、dtype 和设备与 `value` 相同 |

## 约束说明

- 所有张量位于同一个 NPU，`signs` 和 `out` 的首地址按 32 字节对齐。适配层会连续化非连续的 `value`，并复制首地址未对齐的连续切片。
- 支持 `value` 和 `out` 完全别名的原地调用。设备实际读入的输入视图与 `out` 只能完全别名或互不重叠，`signs` 与 `out` 必须互不重叠。
- 算子按 256 个元素展平为一行，行数上限为 `uint32` 的最大值。输入零行时直接返回。PyTorch 接口返回 `None`，结果从 `out` 读取。

## 调用说明

PyTorch 调用需要已构建并安装 Ascend 950 自定义算子包的 vLLM Ascend 环境。

| 调用方式 | 入口 | 样例 |
| --- | --- | --- |
| PyTorch | `torch.ops._C_ascend.mxfp4_fwht_simd_out` | [调用示例](#调用示例) |
| ACLNN | `aclnnMxfp4FwhtSimdOutGetWorkspaceSize`、`aclnnMxfp4FwhtSimdOut` | [Torch 适配层](mxfp4_fwht_simd_out_torch_adpt.h) |

直接调用 ACLNN 时，使用算子包生成的 `aclnn_mxfp4_fwht_simd_out.h`。`value` 和 `out` 使用二维 `[rows, 256]` 描述符。第一阶段接收 `value`、`signs`、`inverse` 和 `out`，得到 workspace 大小和执行器。第二阶段用执行器在指定 NPU stream 上提交。

### 调用示例

```python
import torch
import torch_npu

from tests.mxfp4_test_utils import signed_hadamard
from vllm_ascend.utils import enable_custom_op

assert enable_custom_op()
rotation = signed_hadamard(256)
signs = (rotation[:, 0] * 16).contiguous().npu()
value = torch.randn((64, 256), dtype=torch.bfloat16, device="npu")
out = torch.empty_like(value)
torch.ops._C_ascend.mxfp4_fwht_simd_out(value, signs, True, out)
```
