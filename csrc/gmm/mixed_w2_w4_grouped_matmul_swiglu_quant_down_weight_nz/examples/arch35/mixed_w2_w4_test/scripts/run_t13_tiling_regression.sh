#!/usr/bin/env bash
# T13: tiling 回归测试（仅依赖 g++ 与 git，无需 NPU/CANN）。
#
# 阶段 1（回归）：基线提交与 HEAD 各自编译 tiling_dump，在旧形状范围内
#   逐字节对比 builder 输出，并区分两类对齐：
#   - API 对齐：gate N=128..6144 step 128；down N=32..8192 step 32。
#     （gate builder 仅要求 N%64；down builder 与 API 一致，均要求 N%32。）
#   - builder 对齐但非 API 对齐（仅 gate 存在此类）：N%128==64。
#   每类分别统计 success / THROW 次数（两侧一致的比较结果才有意义）。
#
# 阶段 2（新形状可行性，仅 HEAD）：超出旧上限的 API 对齐形状，
#   gate N=6272..12800 step 128；down N=8224..16384 step 32，要求全部成功。
#
# K 覆盖：64 128 192 256 320 512 576 1024 2048 4096 8192。
#
# 用法： bash run_t13_tiling_regression.sh [baseline_commit]   # 默认 103837f
# 判定： 阶段 1 全部 cmp 一致、阶段 2 无 THROW => "T13 ALL PASS"，退出码 0。

set -euo pipefail

BASELINE_COMMIT="${1:-103837f}"
OP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
DUMP_SRC="$OP_ROOT/examples/arch35/mixed_w2_w4_test/scripts/tiling_dump.cpp"
WORK="$(mktemp -d)"

cleanup() {
    git -C "$OP_ROOT" worktree remove --force "$WORK/baseline" >/dev/null 2>&1 || true
    rm -rf "$WORK"
}
trap cleanup EXIT

git -C "$OP_ROOT" worktree add "$WORK/baseline" "$BASELINE_COMMIT"

KS="64 128 192 256 320 512 576 1024 2048 4096 8192"
declare -A MAX_OLD=( [gate_w2]=6144 [gate_w4]=6144 [down_w2]=8192 [down_w4]=8192 )
declare -A MAX_NEW=( [gate_w2]=12800 [gate_w4]=12800 [down_w2]=16384 [down_w4]=16384 )
# API 对齐步长：gate %128（builder 允许 %64，由 builder_only 扫描补充），down %32。
declare -A STEP=( [gate_w2]=128 [gate_w4]=128 [down_w2]=32 [down_w4]=32 )

build_dump() { # build_dump <include_root> <tag> <builder>
    g++ -std=c++17 -O1 -I "$1" \
        -DBUILDER_HEADER="\"op_kernel/arch35/components/$3/$3_tiling_builder.h\"" \
        -o "$WORK/bin/$3.$2" "$DUMP_SRC"
}

sweep() { # sweep <bin> <min_n> <max_n> <step> <out> <api|builder_only>
    local bin="$1" min_n="$2" max_n="$3" step="$4" out="$5" filter="$6" k n
    : > "$out"
    for k in $KS; do
        n=$min_n
        while [ "$n" -le "$max_n" ]; do
            if [ "$filter" = "builder_only" ] && [ $((n % (step * 2))) -ne "$step" ]; then
                n=$((n + step))
                continue
            fi
            printf 'k=%s n=%s\n' "$k" "$n" >> "$out"
            "$bin" "$k" "$n" >> "$out"
            n=$((n + step))
        done
    done
}

stats() { # stats <file>
    local runs throw
    runs=$(grep -c '^k=' "$1" || true)
    throw=$(grep -c '^THROW ' "$1" || true)
    echo "runs=$runs success=$((runs - throw)) throw=$throw"
}

compare() { # compare <builder> <label> <head_file> <baseline_file>
    if cmp -s "$3" "$4"; then
        echo "T13 phase1 PASS $builder/$2  head: $(stats "$3")  (baseline identical)"
    else
        overall=1
        echo "T13 phase1 FAIL $builder/$2"
        echo "  head:     $(stats "$3")"
        echo "  baseline: $(stats "$4")"
        diff "$4" "$3" | head -20
    fi
}

overall=0
for builder in gate_w2 gate_w4 down_w2 down_w4; do
    step="${STEP[$builder]}"
    mkdir -p "$WORK/bin" "$WORK/out"

    build_dump "$OP_ROOT" head "$builder"
    build_dump "$WORK/baseline" baseline "$builder"

    # 阶段 1a：API 对齐形状
    sweep "$WORK/bin/$builder.head" "$step" "${MAX_OLD[$builder]}" "$step" \
        "$WORK/out/${builder}.api.head" api
    sweep "$WORK/bin/$builder.baseline" "$step" "${MAX_OLD[$builder]}" "$step" \
        "$WORK/out/${builder}.api.baseline" api
    compare "$builder" "api" "$WORK/out/${builder}.api.head" "$WORK/out/${builder}.api.baseline"

    # 阶段 1b：builder 对齐但非 API 对齐（仅 gate：N%128==64；down 两类对齐一致）
    if [ "${builder#gate}" != "$builder" ]; then
        sweep "$WORK/bin/$builder.head" 64 "${MAX_OLD[$builder]}" 64 \
            "$WORK/out/${builder}.bo.head" builder_only
        sweep "$WORK/bin/$builder.baseline" 64 "${MAX_OLD[$builder]}" 64 \
            "$WORK/out/${builder}.bo.baseline" builder_only
        compare "$builder" "builder_only" "$WORK/out/${builder}.bo.head" "$WORK/out/${builder}.bo.baseline"
    fi

    # 阶段 2：新形状可行性（仅 HEAD）
    sweep "$WORK/bin/$builder.head" "$((MAX_OLD[$builder] + step))" "${MAX_NEW[$builder]}" "$step" \
        "$WORK/out/${builder}.new" api
    if grep -q '^THROW ' "$WORK/out/${builder}.new"; then
        overall=1
        echo "T13 phase2 FAIL $builder：新形状存在 THROW："
        grep -B1 '^THROW ' "$WORK/out/${builder}.new" | head -20
    else
        echo "T13 phase2 PASS $builder  $(stats "$WORK/out/${builder}.new")"
    fi
done

if [ "$overall" -eq 0 ]; then
    echo "T13 ALL PASS"
else
    echo "T13 FAILED"
fi
exit "$overall"
