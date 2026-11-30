#!/usr/bin/env python3
"""调度单元测试: 模拟 opt1 的跨 expert 轮转任务分配。

镜像 kernel 逻辑 (8 个 Process() 相同模式):
  first_task = (coreid + block_num - task_base_mod) % block_num
  task_base_mod = (task_base_mod + task_count % block_num) % block_num
  任务循环: for t = first_task; t < task_count; t += block_num
窄模式 task_count = nb, 宽模式 task_count = 2*nb。
验证: 任意 B、任意 expert 序列下, 每个任务恰好分配给一个核 (不重不漏),
且 first_task 始终落在 [0, B)。
"""
import random

def simulate(B, counts):
    """返回 (ok, msg)。counts: 每个(被处理的)expert 的任务数序列。"""
    task_base_mod = 0
    for ei, count in enumerate(counts):
        seen = {}
        for coreid in range(B):
            first_task = (coreid + B - task_base_mod) % B
            assert 0 <= first_task < B, f"B={B} first_task out of range"
            t = first_task
            while t < count:
                if t in seen:
                    return False, f"B={B} expert#{ei}: task {t} dup (cores {seen[t]},{coreid})"
                seen[t] = coreid
                t += B
        # 不漏
        for t in range(count):
            if t not in seen:
                return False, f"B={B} expert#{ei}: task {t} uncovered"
        # 不重
        if len(seen) != count:
            return False, f"B={B} expert#{ei}: seen {len(seen)} != count {count}"
        task_base_mod = (task_base_mod + count % B) % B
    return True, ""

def main():
    fails = 0
    # 穷举小规模: B × counts 组合
    for B in (1, 2, 8, 16, 27, 28, 32):
        for count in (0, 1, 2, 3, B - 1, B, B + 1, 2 * B, 2 * B + 3, 2 * B - 1):
            ok, msg = simulate(B, [count, count + 1, 2 * count, 1])
            if not ok:
                print(f"FAIL {msg}"); fails += 1
    # 随机序列
    rng = random.Random(42)
    for trial in range(2000):
        B = rng.choice((1, 2, 8, 16, 27, 28, 32))
        counts = [rng.randint(0, 4 * B) for _ in range(rng.randint(1, 12))]
        # 宽模式任务数 = 2*nb, 偶数; 窄模式任意 — 都测
        if trial % 2 == 0:
            counts = [2 * c for c in counts]
        ok, msg = simulate(B, counts)
        if not ok:
            print(f"FAIL {msg}"); fails += 1
    print(f"unit tests: {'ALL PASS (2000 random + 280 exhaustive)' if fails == 0 else f'{fails} FAILURES'}")
    return fails

if __name__ == "__main__":
    raise SystemExit(main())
