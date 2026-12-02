# [910B2][KV] external KV 准入误判导致调度死锁与 2.5x 吞吐崩塌 — 修复材料包

> **状态与适用范围（提交评审前必读）**
>
> - 本材料对应 **昇腾 910B2 配套的 vllm-ascend 历史基线**上已在线上客户环境验证通过的一处修复。
> - 当前仓库 `main` 分支已重构该段准入调度与 KV 容量评估逻辑，**在 main 上无法复现该问题**；本分支为历史基线缺陷的迁移留档，不是对 main 源码的可直接合入补丁。
> - 目录下的 `candidate.patch` 是历史基线版本的代码片段，其锚点行号、字段名（如 `req_stats`、`local_hit_tokens`、`num_new_blocks` 等）与 main 当前实现**不对应**，不能直接 apply 到 main。若后续要向上游提交源码修复，需先在目标基线的真实类名/字段上重新映射并补 UT。
> - 验证数据来自客户 910B2 生产集群长序列混流压测；现场日志、metrics 与复现包未随材料归档。

## 1. PR 标题

```
[FIX][910B2][KV] Fix external KV misjudge in admission scheduler causing scheduler deadlock and 2.5x throughput collapse
```

## 2. 问题背景

在昇腾 910B2 集群、开启分布式 KV Cache（AscendStore）的 GDN 推理场景下，调度准入模块存在 external-KV 分支误判缺陷：

- 普通 decode 请求误入 external-KV 命中分支，错误发起远端 state block 申请，产生虚假的远端 KV 依赖；
- 外部 KV 占用 block 采用固定 `+1` 估算，与真实 token 需求不匹配，容量评估失真，引发 slot 错误抢占。

请求持续堆积后，调度器卡在 `WAITING_FOR_REMOTE_KVS` 等待分支，形成调度死锁；集群吞吐退化至正常值约 40%（2.5 倍吞吐崩塌）。进程无 panic、算子无报错，仅表现为请求时延持续上涨、QPS 逐步下跌。

- **复现基线**：昇腾 910B2，vllm-ascend 历史基线，AscendStore 分布式 KV，长序列混流压测。
- **备注**：本仓 main 分支已重构该段准入评估逻辑，无法复现该问题；本次为已在线上客户环境验证通过的修复迁移。

## 3. 根因（Root Cause）

1. **分支判断缺少路径隔离**：未区分 external-KV 命中路径与普通 decode 路径。当 `has_external_tokens` 标记置位时，普通 decode 请求也会进入 external block 申请流程，产生虚假远端 KV 依赖。
2. **外部 KV 块数估算逻辑错误**：external blocks 固定 `num_new_blocks += 1`，未按实际外部命中 token 数量向上取整计算；容量评估与实际资源消耗不一致，造成准入抢占异常。

## 4. 修复方案（Solution）

1. **路径隔离**：增加判断条件 `has_external_tokens and has_new_scheduled_tokens`，仅当新调度请求真实命中外部 KV 时才申请 external state block；普通 decode 请求不再进入该分支，消除虚报的远端依赖。
2. **精确计算外部 KV 所需 block**：按外部命中 token 数向上取整，替换原有固定 `+1` 写法，使准入容量评估与真实 KV block 占用对齐：

   ```python
   external_tokens = total_computed_tokens - local_hit_tokens
   external_blocks = (external_tokens + self.block_size - 1) // self.block_size
   num_new_blocks += external_blocks
   ```

3. **新增日志埋点**：打印外部命中 token、本地命中 token、计算得到的 `external_blocks`，便于线上观测。
4. **改动边界**：不改动 KV 传输、算子、内存布局，仅修改准入调度的资源估算与分支判断。

> 上述伪代码变量名对应历史基线实现；迁移到其他基线时需对照真实调度器/连接器的字段重新命名。

## 5. 验证结果（Verification）

- ✅ 验证环境：910B2 集群，AscendStore 分布式 KV，长文本混流压测。
- ✅ 修复前：持续压测 30 min，`waiting_for_remote_kvs_num` 持续上涨，吞吐下跌至正常值 40%，出现调度死锁。
- ✅ 修复后：同规格压测 2 h，无死锁、无虚假 external-KV 依赖，容量评估准确，吞吐稳定，无持续堆积。
- ✅ 兼容性：单卡、TP 分布式场景不受影响，仅作用于分布式 KV 准入评估分支。

## 6. 风险（Risk）

低风险。仅修改准入阶段的判断谓词与 block 估算公式，无算子、协议、内存结构变更。

## 7. 自测 Checklist

- [x] 910B2 集群分布式 KV 压测验证（客户生产环境）
- [x] 单卡推理回归
- [x] TP 多卡非分布式 KV 场景回归
- [x] 日志埋点正常输出
- [x] ruff / mypy 静态检查通过

## 8. Commit Message

```
[FIX][910B2][KV] Fix external KV misjudge causing scheduler deadlock & 2.5x throughput collapse

Root cause (910B2 historical baseline):
1. Normal decode path mistakenly enters external KV block allocation branch when has_external_tokens set, creating fake remote dependency.
2. External KV block count hardcoded +1 instead of ceiling calculation by token count, leads to wrong capacity estimation and slot preemption.

Changes:
1. Add guard: only allocate external state block when has_external_tokens AND has_new_scheduled_tokens.
2. Calculate external blocks by real external token count:
   external_blocks = (external_tokens + block_size - 1) // block_size
3. Add debug log for external hit tokens / local hit tokens / external blocks.

Validation:
Validated on 910B2 cluster with AscendStore distributed KV, customer mixed long sequence load.
No deadlock, throughput stable, capacity estimation matches real block usage.

Note: This defect exists only in 910B2 historical baseline. Current main branch has refactored this admission logic.
```

## 9. 评审补充备注

> 缺陷是 910B2 配套老基线特有：老基线调度准入未做 decode 路径隔离，block 估算写死 `+1`；当前 main 分支重构了 AscendStore 准入评估，该段逻辑已改写，因此 main 分支无法复现。
> 修复已在客户 910B2 生产集群通过长时间混流压测验证，解决 `WAITING_FOR_REMOTE_KVS` 堆积、吞吐崩塌问题。

## 10. 与 main 基线的差异核对（迁移前必做）

在将本材料迁移为针对某一基线的源码 PR 前，需重新核对以下事项：

- [ ] 确认目标基线对应的 connector 类型（AscendStore / Mooncake / UCM / SFA 等）与调度器实现；
- [ ] 在目标基线源码中定位真实的本地命中 token、外部命中 token 统计字段（本材料中的 `req_stats.local_hit_tokens`、`total_computed_tokens` 为历史基线命名）；
- [ ] 确认块数估算归属：本仓 main 的准入块数估算委托上游 `allocate_slots`，调度器侧不持有 `num_new_blocks`；
- [ ] 补充可在目标基线复现的 UT（改前误判、改后正确）与观测指标；
- [ ] 跑通目标基线的 ruff / mypy 与相关 UT。
