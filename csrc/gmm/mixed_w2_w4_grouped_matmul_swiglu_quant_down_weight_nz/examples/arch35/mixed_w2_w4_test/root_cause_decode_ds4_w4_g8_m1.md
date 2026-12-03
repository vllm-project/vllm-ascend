# 根因分析：decode_ds4_up_gate_w4_g8_m1 精度 FAIL

**用例**：E/M/K/N/D = 8/32/4096/4096/4096，全部 W4+W4，swiglu_variant=1 (ds4)
**现象**：整体匹配率 99.71%，仅 expert 3 失败（97.68%），380/16384 元素超差，全部集中在 token 15

## 一、对照实验结果（步骤 1-3）

复用完全相同的 input + golden（manifest SHA256 校验通过，17 个文件一致）：

| 版本 | overall | expert 3 | 输出 SHA256 |
|---|---:|---:|---|
| V0（pkg/custom_transformer） | 99.710083% | 97.680664% | `6d465fe4…` |
| V2-B32（pkg_b32/flat） | 99.710083% | 97.680664% | `6d465fe4…` |
| V2-B28（pkg_b28/flat） | 99.710083% | 97.680664% | `6d465fe4…` |
| V2-B36（pkg_final/flat） | 99.710083% | 97.680664% | `6d465fe4…` |

- **四个版本 output.bin 逐位完全一致**（cmp 确认，SHA256 相同）
- **确定性**：V2-B28 重复运行 5 次，SHA256 全部相同 → 输出完全确定
- **结论：与 V2 无关、与 Block 数无关、非非确定性问题**；V0（优化前基线）同样 FAIL

## 二、逐 Token 统计（步骤 4）

- **380 个超差元素 100% 集中在 token 15**（expert 3 的最后一行，全局行号 15）
- 其余 31 个 token 匹配率全部 100%；token 12-14（同专家、同权重）仅 3-4 个元素有 ≤1 ULP 差
- token 15：bitwise 相同仅 2714/4096，超差元素 ULP 距离 2~609，含 2 个符号翻转

## 三、逐级定位（步骤 5）

用 golden 中间结果 + 重建专家 3 的 down W4 权重（自洽性校验残差为 0）做最小二乘反解：

```
输出偏差 Δ = hw[15] − golden_fp32[15]    （4096 维）
分解：Δ ≈ δh @ W.T + ε     （δh: hidden 行扰动, ε: down GEMF 累加噪声, 与兄弟 token 同级）
```

- token 15 的多余能量**全部可由 hidden 行差异解释**（in-subspace 151 vs 兄弟 93，正交分量 88 与兄弟一致）
- 差异**只来自一个元素**：`h[15, 1076]`（第 33 组，scale code=125 即 scale=0.25）
  - golden：swiglu 输出 = **-46.0**，×4 = **-184.0**
  - **-184.0 恰好是 E4M3 相邻两格 -176/-192 的精确中点（tie）**
  - golden 按 RNE（ties-to-even）取 -192 → h = -48；硬件取 -176 → h = -44（差 1 个 fp8 量子 = 4.0）
  - ±1 BF16 ULP 即可翻转该舍入方向（已数值验证）

**决定性验证**：仅把 golden 的 `h[15,1076]` 从 -48 改成 -44，token 15 超差数 360 → **0**（其余 token 不受影响，全部保持 0）。

## 四、Tie 普查——排除"硬件 tie 规则不同"

- 全 case 精确 tie 共 **19,445 个**（每个 token 约 600 个，占 30%）
- 硬件与 golden 在 **19,444 个 tie 上舍入完全一致**，仅 token 15/1076 这 1 个翻转
- 若硬件 tie 规则与 golden 不同（如 ties-away），应大面积翻转 → 排除
- **结论**：是上游（gate_up GEMM 累加顺序 / swiglu exp 近似）~1 BF16-ULP 的正常数值差，恰好落在这个 E4M3 舍入中点上

## 五、根因结论

```
gate_up/swiglu 阶段 ~1 ULP 差（硬件 vs CPU golden 的固有数值路径差）
        ↓ 恰好落在 h[15,1076] 的 E4M3 舍入中点
hidden 该元素差 1 个 fp8 量子（-48 vs -44，绝对差 4.0）
        ↓ 经 down GEMM（K=2048）扩散到 token 15 全部 4096 个输出
380/4096 输出超差 → expert 3 匹配率 97.68% < 99.9% → FAIL
```

**定性**：不是算子缺陷，是**量化边界敏感**问题——随机数据命中 fp8 舍入中点，1 ULP 输入噪声被放大为整个 fp8 量子。属于 golden（CPU fp32 参考实现）与硬件（NPU 累加路径）数值不完全逐位一致的必然结果。

**建议**（择一）：
1. **换 seed 重生成该用例**（最简单）——该 tie 是数据不幸命中，换种子即消失
2. 验收判据增加豁免：对命中 E4M3 精确 tie 的 hidden 元素（可离线判定），允许其 ±1 量子两种量化结果
3. 维持现状并标注为已知数值路径差异（本次 FAIL 不反映算子正确性问题）

## 分析脚本

- `dec_case_cmp.sh`：四版本对照 + 确定性实验
- `dec_token_analysis.py`：逐 Token 统计
- `dec_stage_localize.py` / `dec_stage_localize2.py`：权重重建、自洽校验、最小二乘反解
- `dec_final_test.py`：单元素翻转决定性验证 + tie 边界分析
- `dec_tie_census2.py`：全 case 精确 tie 普查
