#!/usr/bin/env python3
"""按Pool/server PID调整全部现存线程的nice或SCHED_RR，保存原调度属性并支持恢复。"""
import argparse
import json
import os
from pathlib import Path
import sys


def thread_state(pid, tid):
    # comm可包含空格或括号；后续字段从state（/proc stat第3列）开始。
    fields = Path(f"/proc/{pid}/task/{tid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[19]), int(fields[16])  # starttime、nice


def check_pool(pid):
    if Path(f"/proc/{pid}/comm").read_text().strip() != "urma_mock_pool":
        raise ValueError(f"PID {pid}不是urma_mock_pool；请传DU子进程，不是wrapper/vLLM")


def server_pools(pid):
    if pid <= 0 or Path(os.readlink(f"/proc/{pid}/exe")).name.removesuffix(' (deleted)') != 'urma_pool_server':
        raise ValueError('--server-pid必须指向urma_pool_server')
    start = thread_state(pid, pid)[0]
    pending, visited, pools = [pid], set(), []
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        try:
            process = Path(f'/proc/{current}')
            if current != pid and process.joinpath('comm').read_text().strip() == 'urma_mock_pool':
                pools.append(current)
            # 包括非主线程创建的子进程；只遍历指定server的后代。
            for task in process.joinpath('task').iterdir():
                try:
                    pending.extend(int(child) for child in task.joinpath('children').read_text().split())
                except (FileNotFoundError, ProcessLookupError):
                    continue
        except (FileNotFoundError, ProcessLookupError):
            continue
    if thread_state(pid, pid)[0] != start or not pools:
        raise ValueError('server已变化或尚无urma_mock_pool子进程；启动DU服务并建链后重试')
    pools.sort()
    print(f'POOL_NICE_DISCOVER server_pid={pid} pool_pids={pools}', flush=True)
    return pools


def snapshot(pids):
    processes = []
    for pid in pids:
        check_pool(pid)
        start, _ = thread_state(pid, pid)
        threads = []
        for task in sorted(Path(f"/proc/{pid}/task").iterdir(), key=lambda p: int(p.name)):
            tid = int(task.name)
            try:
                born, nice = thread_state(pid, tid)
                policy = os.sched_getscheduler(tid)
                if policy & ~os.SCHED_RESET_ON_FORK not in (
                    os.SCHED_OTHER, os.SCHED_BATCH, os.SCHED_IDLE, os.SCHED_FIFO, os.SCHED_RR
                ):
                    raise ValueError(f"PID={pid} TID={tid}调度策略不支持保存/恢复：{policy}")
                threads.append(dict(tid=tid, start=born, nice=nice, policy=policy,
                                    priority=os.sched_getparam(tid).sched_priority))
            except (FileNotFoundError, ProcessLookupError):
                continue
        processes.append(dict(pid=pid, start=start, threads=threads))
    return dict(version=2, boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                processes=processes)


def update(state, target, dry_run, policy=None):
    if state['version'] not in (1, 2) or state['boot_id'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip():
        raise ValueError("恢复文件版本或boot ID不匹配，不修改任何线程")
    if target is None and state['version'] == 1:
        print('POOL_NICE_WARNING 旧版快照只恢复nice，不恢复调度策略', file=sys.stderr)
    errors = 0
    for process in state['processes']:
        pid = process['pid']
        try:
            if thread_state(pid, pid)[0] != process['start']:
                print(f"POOL_NICE_SKIP pid={pid} reason=pid_reused")
                continue
            check_pool(pid)
        except (FileNotFoundError, ProcessLookupError):
            print(f"POOL_NICE_SKIP pid={pid} reason=process_exited")
            continue
        changed = skipped = 0
        values, schedulers = set(), set()
        for thread in process['threads']:
            tid = thread['tid']
            try:
                born, current = thread_state(pid, tid)
                if born != thread['start']:
                    skipped += 1
                    continue
                current_policy = os.sched_getscheduler(tid)
                current_priority = os.sched_getparam(tid).sched_priority
                desired = thread['nice'] if target is None else (target if policy is None else current)
                desired_policy = thread.get('policy', current_policy) if target is None else (
                    current_policy if policy is None else policy)
                desired_priority = thread.get('priority', current_priority) if target is None else (
                    current_priority if policy is None else target)
                if not dry_run:
                    if current != desired:
                        os.setpriority(os.PRIO_PROCESS, tid, desired)
                    if (current_policy, current_priority) != (desired_policy, desired_priority):
                        os.sched_setscheduler(tid, desired_policy, os.sched_param(desired_priority))
                    actual = (os.getpriority(os.PRIO_PROCESS, tid), os.sched_getscheduler(tid),
                              os.sched_getparam(tid).sched_priority)
                    if actual != (desired, desired_policy, desired_priority):
                        raise RuntimeError(f"调度属性读回不一致：actual={actual}")
                changed += (current, current_policy, current_priority) != (desired, desired_policy, desired_priority)
                values.add(desired)
                schedulers.add((desired_policy, desired_priority))
            except (FileNotFoundError, ProcessLookupError):
                skipped += 1
            except (OSError, RuntimeError) as exc:
                errors += 1
                print(f"POOL_NICE_ERROR pid={pid} tid={tid} error={exc}", file=sys.stderr)
        known = {t['tid']: t['start'] for t in process['threads']}
        new = []
        for task in Path(f"/proc/{pid}/task").iterdir():
            try:
                tid = int(task.name)
                if known.get(tid) != thread_state(pid, tid)[0]:
                    new.append(tid)
            except (FileNotFoundError, ProcessLookupError):
                continue
        if new:
            errors += 1
            print(f"POOL_NICE_WARNING pid={pid} untracked_tids={new}; 新线程未处理，请勿在实验期间重连",
                  file=sys.stderr)
        print(f"POOL_NICE pid={pid} mode={'restore' if target is None else 'set'} "
              f"dry_run={int(dry_run)} tracked={len(known)} changed={changed} skipped={skipped} "
              f"target_nice={sorted(values)} target_policy_priority={sorted(schedulers)}", flush=True)
    return bool(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pid', type=int, nargs='+', help='明确指定一个或多个urma_mock_pool子进程PID')
    mode.add_argument('--server-pid', type=int, help='自动选择此urma_pool_server下的全部urma_mock_pool子进程')
    mode.add_argument('--restore', type=Path, help='恢复原始逐线程nice、调度策略和实时优先级')
    parser.add_argument('--policy', choices=('nice', 'rr'), help='默认nice；rr显式启用实时轮转调度')
    parser.add_argument('--priority', type=int, help='rr实时优先级，默认1；Linux通常为1..99')
    parser.add_argument('--nice', type=int, default=None, help='目标nice，默认-5；范围-20..19')
    parser.add_argument('--state', type=Path, help='调整前保存原值的JSON文件，拒绝覆盖已有文件')
    parser.add_argument('--dry-run', action='store_true', help='只检查和显示，不改优先级或写文件')
    args = parser.parse_args()
    if not sys.platform.startswith('linux'):
        parser.error('此工具需要Linux /proc，建议以root运行')
    if args.restore:
        if any(value is not None for value in (args.state, args.nice, args.policy, args.priority)):
            parser.error('--restore不能同时指定--state/--nice/--policy/--priority')
        return update(json.loads(args.restore.read_text()), None, args.dry_run)
    policy = os.SCHED_RR if args.policy == 'rr' else None
    if not args.dry_run and args.state is None:
        parser.error('执行调整必须指定--state')
    if policy is not None:
        if args.nice is not None:
            parser.error('--policy rr不接受--nice，保留原nice值')
        target = 1 if args.priority is None else args.priority
        if not os.sched_get_priority_min(policy) <= target <= os.sched_get_priority_max(policy):
            parser.error('实时优先级超出系统支持范围')
        print('POOL_RT_WARNING 所有选中DU线程将使用SCHED_RR；需独立CPU及备用管理终端，'
              '不自动关闭RT限流，不改变绑核；可能饿住普通任务或加重共核长尾', file=sys.stderr)
    else:
        if args.priority is not None:
            parser.error('--priority需要--policy rr')
        target = -5 if args.nice is None else args.nice
        if not -20 <= target <= 19:
            parser.error('nice范围为-20..19')
    pids = server_pools(args.server_pid) if args.server_pid is not None else args.pid
    if any(pid <= 0 for pid in pids) or len(set(pids)) != len(pids):
        parser.error('PID必须为不重复的正整数')
    state = snapshot(pids)
    if policy is None and any(t['policy'] & ~os.SCHED_RESET_ON_FORK not in (os.SCHED_OTHER, os.SCHED_BATCH)
                              for p in state['processes'] for t in p['threads']):
        parser.error('nice模式只支持普通/批处理线程；请先--restore恢复实时调度实验')
    if not args.dry_run:
        # 在任何调度修改之前保存；即使部分失败也能恢复，不覆盖旧实验的原值。
        with args.state.open('x') as output:
            json.dump(state, output, indent=2)
            output.write('\n')
        print(f"POOL_NICE_SAVED state={args.state}", flush=True)
    return update(state, target, args.dry_run, policy)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f"POOL_NICE_ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
