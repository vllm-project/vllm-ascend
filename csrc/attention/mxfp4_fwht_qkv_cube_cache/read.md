# MXFP4 QKV Cube Cache

## 功能说明

在 Ascend 950 上融合执行 BF16 旋转、MXFP4 量化和分页 KV 缓存写入。Q/K 共用必选矩阵 `qk_rotation_t`。V 使用可选矩阵 `v_rotation_t`，省略时直接量化输入 V，适用于已将旋转折叠进 V 投影的权重。两个矩阵均为旋转矩阵 `R` 的转置，算子对每行计算 `x @ R`。Q/K 每 32 个元素动态量化，使用 `scale_alg=2`、`dst_type_max=7.25`。V 使用逐 KV head、逐通道静态 scale。算子返回 Q 数据和 Q scale，并原地更新 K/V 数据与 K scale 缓存。默认还写出分页 V scale，可通过关键字参数 `write_v_scale=False` 关闭。

## 参数说明

`T` 为 token 数，`Hq`、`Hkv` 为本卡的 Q/KV head 数，`G = Hq / Hkv`，`P` 为缓存页数，`B` 为每页 token 数。每两个 FP4 E2M1 值打包成一个字节，scale 用 E8M0 编码。

| 参数 | 方向 | 类型 | 形状或取值 |
| --- | --- | --- | --- |
| `q` | 输入 | BF16 | `[T, Hq, 256]` |
| `k`、`v` | 输入 | BF16 | `[T, Hkv, 256]` |
| `qk_rotation_t` | 输入 | BF16 | 连续 `[256, 256]` |
| `v_rotation_t` | 可选输入 | BF16 | 连续 `[256, 256]` 或 `None`，默认为 `None` |
| `reciprocal` | 输入 | BF16 | 连续 `Hkv * 256` 个元素，按 `[Hkv, 256]` 存储 V scale 的倒数 |
| `v_scales` | 写出时必传 | `uint8` | 连续 `Hkv * 256` 个 E8M0 元素，按 `[Hkv, 256]` 存储 |
| `slots` | 输入 | `int32` 或 `int64` | 连续 `[T]`，每项为 `页号 * B + 页内位置` |
| `k_cache`、`v_cache` | 原地输出 | `uint8` | 分页 FP4 数据，形状随 `kv_layout` 变化 |
| `k_scale_cache` | 原地输出 | `uint8` | 分页 K scale |
| `v_scale_cache` | 写出时必传的原地输出 | `uint8` | 分页 V scale |
| `write_v_scale` | 关键字属性 | `bool` | 默认 `True`。设为 `False` 时忽略 `v_scales` 和 `v_scale_cache`，两者均可传 `None` |
| `n2tgd` | 属性 | `bool` | `True` 时按 KV head 分组返回 Q scale |
| `kv_layout` | 可选属性 | `str` | `PA_NZ`、`PA_BBND` 或 `PA_BNBD`，默认 `PA_NZ` |
| `q_packed` | 返回 | `uint8` | `[T, Hq, 128]` |
| `q_scales` | 返回 | `uint8` | `n2tgd=False` 为 `[T, Hq, 4, 2]`，`True` 为 `[Hkv, T, G, 4, 2]` |

| `kv_layout` | `k_cache`、`v_cache` | `k_scale_cache` | `v_scale_cache` |
| --- | --- | --- | --- |
| `PA_NZ` | `[P, Hkv, 4, B, 32]` | `[P, Hkv, B/16, 4, 16, 2]` | `[P, Hkv, 16, B/64, 16, 2]` |
| `PA_BBND` | `[P, B, Hkv, 128]` | `[P, B, Hkv, 4, 2]` | `[P, B/64, Hkv, 256, 2]` |
| `PA_BNBD` | `[P, Hkv, B, 128]` | `[P, Hkv, B, 4, 2]` | `[P, Hkv, B/64, 256, 2]` |

## 约束说明

- 张量位于同一 NPU，`1 <= Hkv <= 64`，`Hq` 是 `Hkv` 的正整数倍，`T * Hq` 不超过 `uint32` 范围。Q/K/V 的非连续输入由适配层转为连续。
- `B` 支持 `128`、`256`、`512`、`1024`。实际写入的缓存视图页内连续，页步长相同。缓存首地址、页步长和使用的 `v_scales` 首地址均按 32 字节对齐。各视图可以来自同一个分配，只要实际写入的字节区间互不重叠。
- `slots` 中小于 0 或大于等于 `P * B` 的项跳过 KV 写入，对应 Q 仍会计算。每次调用为有效 token 分配不同 slot。`T=0` 时返回空 Q 输出，不启动设备内核。
- V 量化始终需要 BF16 `reciprocal`。关闭写出时，`WriteVScale=false` 模板跳过 E8M0 的读取、复制、去重和分页写回。下游 QFA 需要用 `v_descale_mode="static"` 读取对应的逐头逐通道 E8M0 乘数，或由调用方另行保证分页 scale 有效。
- 开启写出时，`v_scales` 与 `reciprocal` 应由同一份 V 校准结果生成，并对应实际进入量化的 V。

## 调用说明

新增属性改变了 ACLNN 参数列表，需配套重编并加载 Ascend 950 自定义算子包和 Torch 扩展。

| 调用方式 | 入口 | 样例 |
| --- | --- | --- |
| PyTorch | `torch.ops._C_ascend.mxfp4_fwht_qkv_cube_cache` | [真机测试](../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_mxfp4_fwht.py) |
| ACLNN | `aclnnMxfp4FwhtQkvCubeCacheGetWorkspaceSize`、`aclnnMxfp4FwhtQkvCubeCache` | [Torch 适配层](mxfp4_fwht_qkv_cube_cache_torch_adpt.h) |

直接调用 ACLNN 时，使用算子包生成的 `aclnn_mxfp4_fwht_qkv_cube_cache.h`。布局属性依次用 `0`、`1`、`2` 对应 `PA_NZ`、`PA_BBND`、`PA_BNBD`。调用者传入 `n2tgd`、布局、页长、页数、页步长和 `write_v_scale`，预分配两个 Q 输出，并将每个缓存视图转成保留原存储偏移的一维 `uint8` 描述符。长度为 `(P - 1) * pitch + page_payload_bytes`。第一阶段取得 workspace 大小和执行器，第二阶段在指定 NPU stream 上提交。

```python
import torch
import torch_npu

from tests.mxfp4_test_utils import signed_hadamard
from vllm_ascend.attention.attention_c4_mxfp import mxfp4_packet_section_sizes, mxfp4_paged_cache_views
from vllm_ascend.utils import enable_custom_op

assert enable_custom_op()
tokens, q_heads, kv_heads, dim, page_tokens = 64, 16, 2, 256, 128
q, k, v = [
    torch.randn((tokens, heads, dim), dtype=torch.bfloat16, device="npu")
    for heads in (q_heads, kv_heads, kv_heads)
]
qk_rotation_t = signed_hadamard(dim).T.contiguous().to(device="npu", dtype=torch.bfloat16)
# 示例使用单位 V scale。模型推理使用权重中加载的校准值。
reciprocal = torch.ones((kv_heads, dim), dtype=torch.bfloat16, device="npu")
v_scales = torch.full((kv_heads, dim), 127, dtype=torch.uint8, device="npu")
slots = torch.arange(tokens, dtype=torch.int64, device="npu")
page_bytes = sum(mxfp4_packet_section_sizes(kv_heads, page_tokens, dim, dim))
raw = torch.zeros(page_bytes, dtype=torch.int8, device="npu")
cache = mxfp4_paged_cache_views(raw, 1, kv_heads, dim, dim, page_tokens, layout="PA_NZ")
q_packed, q_scales = torch.ops._C_ascend.mxfp4_fwht_qkv_cube_cache(
    q, k, v, qk_rotation_t, reciprocal, v_scales, slots, *cache, False, "PA_NZ",
    v_rotation_t=qk_rotation_t,
)

# 下游直接读取静态 V scale 时，Prepare 只需要前三个缓存视图。
q_packed, q_scales = torch.ops._C_ascend.mxfp4_fwht_qkv_cube_cache(
    q, k, v, qk_rotation_t, reciprocal, None, slots, *cache[:3], None, False, "PA_NZ",
    v_rotation_t=qk_rotation_t, write_v_scale=False,
)
```

## 性能验证

在仓库根目录运行性能测试。用例使用 PA_NZ 和 512 token/page，覆盖 8K 至 128K prefill，以及每路带 128K 历史的长上下文 decode。计时使用 ACLGraph 回放和 NPU Event，单位为微秒每次调用。

```bash
python3 -B -m pytest -s tests/e2e/nightly/single_node/ops/singlecard_ops/test_mxfp4_fwht.py -k test_mxfp4_qkv_cube_performance
```
