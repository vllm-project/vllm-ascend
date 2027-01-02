#!/usr/bin/env bash
# unit.md §3.2：预置ready的CopySFA与原生SFA；不建Pool、不生成输入缓存。
# bash copy-sfa-profile.sh [run|collect] [npu:2] [输出目录]
# 可用 BATCHES="8 24" MISSES="0 300" WARMUP=1 ITERATIONS=3 缩小矩阵。
set -euo pipefail
SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:-run}"
device="${2:-npu:2}"
output="${3:-copy_sfa_profile}"
python_bin="${PYTHON:-python3}"
warmup="${WARMUP:-1}"
iterations="${ITERATIONS:-3}"
read -r -a batches <<< "${BATCHES:-1 8 16 24 32}"
read -r -a misses <<< "${MISSES:-0 100 300 500 1000 2048}"
run() { printf '+ '; printf '%q ' "$@"; printf '\n'; "$@"; }
if [[ "$mode" != run && "$mode" != collect ]]; then
    echo "用法：bash copy-sfa-profile.sh [run|collect] [npu:2] [输出目录]" >&2
    exit 2
fi
# 使用绝对输出路径，避免被测脚本切换cwd后落到另一目录。
if [[ "$output" != /* ]]; then output="$PWD/$output"; fi
failed=0
if [[ "$mode" == run ]]; then
    if [[ -e "$output" ]]; then
        echo "输出目录已存在：$output；换新目录采集，或使用collect汇总。" >&2
        exit 2
    fi
    run mkdir -p "$output"
    for bs in "${batches[@]}"; do
        for miss in "${misses[@]}"; do
            if ! run "$python_bin" "$SCRIPT_ROOT/test/test_copy_sfa_mtp_c8.py" \
                --device "$device" --bs "$bs" --misses "$miss" \
                --source-capacity 131072 --layers 1 --execution eager \
                --miss-pattern contiguous --index-slots contiguous --record-order sorted \
                --delay-us 0 --perf --warmup "$warmup" --iterations "$iterations" \
                --with-msprof --profile-dir "$output/b${bs}_m${miss}"; then
                echo "CASE_FAILED bs=$bs miss=$miss；继续下一配置。" >&2
                failed=1
            fi
        done
    done
fi
# 第二段只打印性能汇总；CSV不包含命令。原始msprof及单case日志保留在case目录。
if ! run "$python_bin" "$SCRIPT_ROOT/test/analyze_copy_sfa_msprof.py" "$output" \
    --collect --batches "${batches[@]}" --miss-list "${misses[@]}"; then
    failed=1
fi
exit "$failed"
