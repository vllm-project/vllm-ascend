# opt1 (5945299) 验证记录 — 2026-11-27

## 1. 默认核数字节级回归比对（35/35 IDENTICAL）

基线: c0c4fda（BLOCK_DIM=32 硬编码）
opt1:  5945299（blockDim = min(aicNum, aivNum/2)）

命令: 基线与 opt1 包各跑 3 套件（main / opt2_opt3 / w4），
逐 case `cmp` output.bin。

```
opt1_main  12 cases: IDENTICAL   (decode_ds41/ds4/glm53/kimi_k3_up_gate_g8_m1,
                                  prefill_ds41_m95/96, ds4_rnd/rnd2,
                                  glm53_m95/96, kimi_k3_m64/65)
opt1_o23  11 cases: IDENTICAL   (opt2_e257/e512/e513, opt3 ×8)
opt1_w4   12 cases: IDENTICAL   (decode ×4, prefill ×8)
```

套件整体结论与基线完全一致：main/w4 套件各含 1 个已知精度噪声
FAIL case（与本次改动无关，基线同样 FAIL），opt2_opt3 套件全 PASS。

## 2. G3 强制核数字节级比对（6 档 × 35 case 全部 IDENTICAL）

host 侧 scratch 补丁 `SetBlockDim(常数)`（不提交，验后恢复源码并重建），
每个 B 档与基线输出逐字节比对：

| B | main | opt2_opt3 | w4 |
|---|------|-----------|-----|
| 28 | 12 IDENTICAL | — | — |
| 16 | 12 IDENTICAL | — | — |
| 8  | 12 IDENTICAL | — | — |
| 2  | 12 IDENTICAL | 11 IDENTICAL | 12 IDENTICAL |
| 1  | 12 IDENTICAL | 11 IDENTICAL | 12 IDENTICAL |
| 27 | 12 IDENTICAL | 11 IDENTICAL | 12 IDENTICAL |

结论: 任意核数（含奇数、极小值）下任务调度不重不漏，输出与 B=32
基线逐字节一致。核数限制（原固定 32）已解除。

## 3. 调度单元测试（test_opt1_scheduling.py, ALL PASS）

镜像 kernel 轮转游标逻辑的纯逻辑测试:
- 穷举: B ∈ {1,2,8,16,27,28,32} × count ∈ {0,1,2,3,B-1,B,B+1,2B,2B±1} × 4 段序列
- 随机: 2000 组随机 expert 序列（含宽模式偶数任务数）
- 断言: 每个任务恰好分配给 1 个核（不重不漏），first_task ∈ [0,B)

```
$ python3 test_opt1_scheduling.py
unit tests: ALL PASS (2000 random + 280 exhaustive)
```

## 4. G1 语义前置（实测 + 静态双确认）
- AIC: GetBlockIdx()=b, GetBlockNum()=B, GetSubBlockNum()=1
- AIV: GetBlockIdx()=2b+s (展平), GetBlockNum()=B (非展平), GetSubBlockNum()=2
- 探针输出（950PR, B=32 启动）:
  - AIC b=3: [3, 32, 0, 1]; AIC b=9/13/14/15/18/23/26/29 同构
  - AIV b=0: sub0 [0,32,0,2], sub1 [1,32,1,2]; AIV b=8: [16,32,0,2]/[17,32,1,2]
- 静态来源: dav_3510/kernel_operator_sys_var_impl.h L65-83

## 5. G2 前置（静态确认）
SyncAll<false> 在 3510 用硬件 flag 11/12/13 (+16 阴影 28/29)，
与算子自身 event 0..7/16..23 预算不冲突
(dav_3510/kernel_operator_sync_impl.h L98-100, L138-182)。

## 遗留（终验处理）
- aicNum/aivNum 具体数值未记录（OP_LOGI 被 plog 级别过滤），
  随终验 perf 对比一并确认实际生效 B。
- 3 方 perf 对比（103837f 基线 / opt2+3 / opt1）按用户要求推迟到终验。
