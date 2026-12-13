# QKV Rotate Quant Cache

## 功能说明

在 Ascend 950 上融合执行 BF16 旋转、MXFP4 量化和分页 KV 缓存写入。算子返回量化后的 Q 和 Q scale，并按 `slots` 原地写入 K、V 和 K scale，默认还写入分页 V scale。

- Q 和 K 共用 `qk_rotation_t`，旋转后沿每个头的通道维度每 32 个元素动态量化一次，使用 `scale_alg=2` 和 `dst_type_max=7.25`。
- V 使用独立的 `v_rotation_t`。传入 `None` 时只跳过 V 旋转。V 始终按 KV 头和通道使用静态 scale 的倒数 `reciprocal` 量化。
- 旋转矩阵均以转置形式传入。对于矩阵 `R`，传入 `R.T`，算子按行计算 `x @ R`。

## 参数说明

`T` 为 token 数，`Hq`、`Hkv` 为本卡的 Q/KV head 数，`G = Hq / Hkv`，`P` 为缓存页数，`B` 为每页 token 数。每两个 FP4 E2M1 值打包成一个字节，scale 用 E8M0 编码。

| 参数 | 方向 | 类型 | 形状或取值 |
| --- | --- | --- | --- |
| `q` | 输入 | BF16 | `[T, Hq, 256]` |
| `k`、`v` | 输入 | BF16 | `[T, Hkv, 256]` |
| `qk_rotation_t` | 输入 | BF16 | 连续 `[256, 256]` |
| `reciprocal` | 输入 | BF16 | 连续 `Hkv * 256` 个元素，按 `[Hkv, 256]` 存储 V scale 的倒数 |
| `v_scales` | 写出时必传 | `uint8` | 连续 `Hkv * 256` 个 E8M0 元素，按 `[Hkv, 256]` 存储 |
| `slots` | 输入 | `int32` 或 `int64` | 连续 `[T]`，每项为 `页号 * B + 页内位置` |
| `k_cache`、`v_cache` | 原地输出 | `uint8` | 分页 FP4 数据，形状随 `kv_layout` 变化 |
| `k_scale_cache` | 原地输出 | `uint8` | 分页 K scale |
| `v_scale_cache` | 写出时必传的原地输出 | `uint8` | 分页 V scale |
| `n2tgd` | 属性 | `bool` | `True` 时按 KV head 分组返回 Q scale |
| `kv_layout` | 可选属性 | `str` | `PA_NZ`、`PA_BBND` 或 `PA_BNBD`，默认 `PA_NZ` |
| `v_rotation_t` | 关键字输入 | BF16 | 连续 `[256, 256]`，默认为 `None` |
| `write_v_scale` | 关键字属性 | `bool` | 默认 `True`。设为 `False` 时忽略 `v_scales` 和 `v_scale_cache`，两者均可传 `None` |
| `q_packed` | 返回 | `uint8` | `[T, Hq, 128]` |
| `q_scales` | 返回 | `uint8` | `n2tgd=False` 为 `[T, Hq, 4, 2]`，`True` 为 `[Hkv, T, G, 4, 2]` |

| `kv_layout` | `k_cache`、`v_cache` | `k_scale_cache` | `v_scale_cache` |
| --- | --- | --- | --- |
| `PA_NZ` | `[P, Hkv, 4, B, 32]` | `[P, Hkv, B/16, 4, 16, 2]` | `[P, Hkv, 16, B/64, 16, 2]` |
| `PA_BBND` | `[P, B, Hkv, 128]` | `[P, B, Hkv, 4, 2]` | `[P, B/64, Hkv, 256, 2]` |
| `PA_BNBD` | `[P, Hkv, B, 128]` | `[P, Hkv, B, 4, 2]` | `[P, Hkv, B/64, 256, 2]` |

### 参数约束

- 张量位于同一 NPU，`1 <= Hkv <= 64`，`Hq` 是 `Hkv` 的正整数倍，`T * Hq` 不超过 `uint32` 范围。Q/K/V 的非连续输入由适配层转为连续。
- `P >= 1`，`B` 支持 `128`、`256`、`512`、`1024`。各缓存视图页内连续，页步长相同且至少为 `B * Hkv * 128` 字节。缓存首地址、页步长和使用的 `v_scales` 首地址均按 32 字节对齐。各视图可以共享存储，但各页的有效数据区不能重叠。
- 每次调用中，有效的 `slots` 必须互不重复。小于 0 或大于等于 `P * B` 的项跳过 KV 写入，对应 Q 仍会计算。
- `T=0` 时，PyTorch 适配层返回空的 `q_packed` 和 `q_scales`，不启动内核。直接调用 ACLNN 时要求 `T > 0`。
- `write_v_scale=True` 时，`v_scales` 和 `reciprocal` 应来自同一份 V 校准结果。分页 V scale 每 64 个 token 一组，只写入有效 slot 所在的组。

## 调用示例

在已安装 Ascend 950 自定义算子包和配套 PyTorch 扩展的环境中，从仓库根目录运行。

```python
import torch
import torch_npu

from vllm_ascend.attention.attention_c4_mxfp import mxfp4_packet_section_sizes, mxfp4_paged_cache_views
from vllm_ascend.utils import enable_custom_op

assert enable_custom_op()
tokens, q_heads, kv_heads, dim, page_tokens = 64, 16, 2, 256, 128
q, k, v = [
    torch.randn((tokens, heads, dim), dtype=torch.bfloat16, device="npu")
    for heads in (q_heads, kv_heads, kv_heads)
]
matrix, _ = torch.linalg.qr(torch.randn(dim, dim))
qk_rotation_t = matrix.T.contiguous().to(device="npu", dtype=torch.bfloat16)
v_rotation_t = matrix.roll(1, dims=1).T.contiguous().to(device="npu", dtype=torch.bfloat16)
# 示例使用单位 V scale。模型推理使用权重中加载的校准值。
reciprocal = torch.ones((kv_heads, dim), dtype=torch.bfloat16, device="npu")
v_scales = torch.full((kv_heads, dim), 127, dtype=torch.uint8, device="npu")
slots = torch.arange(tokens, dtype=torch.int64, device="npu")
page_bytes = sum(mxfp4_packet_section_sizes(kv_heads, page_tokens, dim, dim))
raw = torch.zeros(page_bytes, dtype=torch.int8, device="npu")
cache = mxfp4_paged_cache_views(raw, 1, kv_heads, dim, dim, page_tokens, layout="PA_NZ")
q_packed, q_scales = torch.ops._C_ascend.qkv_rotate_quant_cache(
    q, k, v, qk_rotation_t, reciprocal, v_scales, slots, *cache, False, "PA_NZ",
    v_rotation_t=v_rotation_t,
)

# 下游直接读取静态 V scale 时，Prepare 只需要前三个缓存视图。
q_packed, q_scales = torch.ops._C_ascend.qkv_rotate_quant_cache(
    q, k, v, qk_rotation_t, reciprocal, None, slots, *cache[:3], None, False, "PA_NZ",
    v_rotation_t=v_rotation_t, write_v_scale=False,
)
```

## 精度验证

[精度用例](../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_ascendc_qkv_rotate_quant_cache.py#L115) 将 Q、Q scale 和分页缓存与参考结果逐字节比较，覆盖三种缓存布局、开启和关闭 V scale 写入，以及图回放。可在仓库根目录单独运行该用例。

```bash
python3 -B -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_ascendc_qkv_rotate_quant_cache.py::test_qkv_rotate_quant_cache_accuracy
```
