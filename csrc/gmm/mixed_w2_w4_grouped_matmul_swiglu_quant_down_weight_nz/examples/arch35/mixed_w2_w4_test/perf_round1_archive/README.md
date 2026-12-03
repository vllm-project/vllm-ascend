# Round 1 性能测试归档记录（2026-11-28）

## 测试内容
12 业务场景（ds4/ds41/glm53/kimi_k3 × decode/prefill1/prefill2，全 W2，E=8），
四个版本对比：V0（优化前基线 B32）、V2-B28、V2-B32、V2-default(B36)。
warmup=10，test_iters=100，msprof TASK 计时，四版本共用同一输入缓存。

## 文件清单

| 文件 | 内容 |
|---|---|
| v0_biz12_r1_perf_summary.json | V0 基线 12 用例结果（mean/median/min/p95/std + DB 路径） |
| v2_biz12_r1_perf_summary.json | V2-default(B36) 12 用例结果 |
| v2b32_biz12_r1_perf_summary.json | V2-B32 12 用例结果 |
| v2b28_biz12_r1_perf_summary.json | V2-B28 12 用例结果 |
| input_sha256_biz12.json | 12+3 用例全部输入文件的 SHA256（四版本共享，证明输入一致） |
| pkg_sha256.txt | 四个版本包的 kernel .o 与 tiling .so SHA256 |
| blocknum_check.txt | 48 个 msprof DB 的实际 blockNum 核验（v0=32 / v2=36 / b32=32 / b28=28） |
| w2a8_probe_log_evidence.log | 核数探针原始日志（aicNum=36 aivNum=72 blockDim=36） |
| w2a8_worktree_diff_ce247e5.patch | V2 生产源码完整 diff 备份（opt1 未提交修改） |
| round1_evidence.tar.gz | 以上全部的 tar 打包 |

## 关键结论（详见 ../perf_report_round1_biz12.md）
- V2-default(B36) 相对 V0：12 场景平均 +6.1%，无回退；与历史表口径一致（V0 复测偏差 ≤1.1%）
- 核数扩展：28→32 prefill 平均 +20~29%；32→36 prefill 平均 +6~6.5%
- 轮转调度：decode 平均 +3.8%（ds41 decode +12.4%），prefill ≈0
- B28 特有回退：prefill 比 B32/B36 慢 17~31%，比 V0 慢 19~31%

## 服务器端原始数据（未清理）
- /dev/shm/perf_runs/{v0,v2,v2b32,v2b28}_biz12_r1/（msprof 原始 DB + summary）
- /dev/shm/perf_runs/round1_manifest/（本归档的服务器副本）
- /home/gsh/ops-transformer/{pkg,pkg_final,pkg_b32,pkg_b28}（四个版本包）
- /dev/shm/w2a8_scratch_b28/（B28 scratch 备份：tiling.cpp.orig + 补丁副本）
