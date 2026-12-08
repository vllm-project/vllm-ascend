#!/usr/bin/env bash
set -euo pipefail

enable_coverage=false
if [ "${ENABLE_COVERAGE:-}" = "true" ]; then
  enable_coverage=true
fi

# Set to true temporarily to run all selected targets before reporting failure.
continue_on_error=false

while [ "$#" -gt 0 ]; do
  case "$1" in
    --enable-coverage)
      enable_coverage=true
      shift
      ;;
    *)
      break
      ;;
  esac
done

if [ "$#" -lt 4 ]; then
  echo "Usage: $0 [--enable-coverage] <npu_type> <num_npus> <with-device|without-device> [--timing] <test> [test ...]"
  exit 1
fi

npu_type="$1"
num_npus="$2"
mode="$3"
shift 3

record_timing=false
if [ "$1" = "--timing" ]; then
  record_timing=true
  shift
fi

targets=("$@")

if [ "${mode}" != "with-device" ] && [ "${mode}" != "without-device" ]; then
  echo "Invalid mode: ${mode}"
  exit 1
fi

test_results=()
failed_logs=()
timing_entries=()
test_index=0
overall_status=0
pytest_log_dir="${RUNNER_TEMP:-/tmp}/selected-tests-${npu_type}-${num_npus}card"
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

mkdir -p "${pytest_log_dir}"

setup_coverage() {
  local target="$1"
  local test_basename="${target%.py}"
  test_basename="${test_basename//\//__}"
  test_basename="${test_basename//::/--}"
  local covdata_dir="${project_root}/tests/outputs/${test_basename}/covdata"
  mkdir -p "${covdata_dir}"
  export COVERAGE_FILE="${covdata_dir}/coverage"
  export COVERAGE_CORE=sysmon
  echo -e "  \033[33mCOVERAGE_FILE:\033[0m ${COVERAGE_FILE}"
  echo -e "  \033[33mCOVERAGE_CORE:\033[0m ${COVERAGE_CORE}"
}

setup_vllm_cache_root() {
  if [ "${CI:-}" != "true" ]; then
    return
  fi
  export VLLM_CACHE_ROOT
  VLLM_CACHE_ROOT="$(mktemp -d "${RUNNER_TEMP:-/tmp}/vllm-cache-${npu_type}-${num_npus}card.XXXXXX")"
  echo "Using vLLM cache root: ${VLLM_CACHE_ROOT}"

  # torch.utils.cpp_extension uses a file baton in its build directory.
  # A cancelled self-hosted job can leave that baton behind and make every
  # later NPU job sharing the default cache wait forever before ninja starts.
  export TORCH_EXTENSIONS_DIR
  TORCH_EXTENSIONS_DIR="$(mktemp -d "${RUNNER_TEMP:-/tmp}/torch-extensions-${npu_type}-${num_npus}card.XXXXXX")"
  echo "Using Torch extensions directory: ${TORCH_EXTENSIONS_DIR}"
}

ensure_a5_cannbot_ops() {
  if [ "${npu_type}" != "a5" ] || [ "${mode}" != "with-device" ]; then
    return
  fi
  if python -c "import ops.mixed_quant_sparse_flash_mla_metadata" >/dev/null 2>&1; then
    echo "CannBot DSL ops already available"
    return
  fi
  echo "Installing CannBot DSL ops for A5"
  PIP_EXTRA_INDEX_URL="https://mirrors.huaweicloud.com/ascend/repos/pypi https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly" \
    python -m pip install "cannbotdsl===0.8.2" "cannbot-arena-net-ops===0.3.0"
  if ! python -c "import ops.mixed_quant_sparse_flash_mla_metadata" >/dev/null 2>&1; then
    echo "::error::CannBot DSL ops installation did not provide ops.mixed_quant_sparse_flash_mla_metadata"
    exit 1
  fi
}

terminate_process_group() {
  local process_group="$1"
  if ! kill -0 -- "-${process_group}" 2>/dev/null; then
    return
  fi

  echo "Cleaning up processes left by pytest (process group ${process_group})"
  kill -TERM -- "-${process_group}" 2>/dev/null || true
  for _ in {1..10}; do
    if ! kill -0 -- "-${process_group}" 2>/dev/null; then
      return
    fi
    sleep 0.5
  done
  kill -KILL -- "-${process_group}" 2>/dev/null || true
}

run_logged_command() {
  local log_file="$1"
  shift
  local command_pid
  local process_group=""
  local tail_pid

  : > "${log_file}"
  if command -v setsid >/dev/null 2>&1; then
    # Keep each pytest target in its own process group. EngineCore and HCCL
    # workers can outlive pytest after a forced shutdown; without this cleanup
    # they retain NPU memory, port 16666, and the stdout pipe used by tee.
    setsid "$@" > "${log_file}" 2>&1 &
    command_pid=$!
    process_group="${command_pid}"
  else
    echo "Warning: setsid is unavailable; descendant cleanup is disabled"
    "$@" > "${log_file}" 2>&1 &
    command_pid=$!
  fi

  # Redirecting pytest to a regular file prevents leaked descendants from
  # keeping a tee pipeline open forever. Stream that file while pytest runs so
  # the Actions log still has live output.
  tail --pid="${command_pid}" -n +1 -f "${log_file}" &
  tail_pid=$!
  wait "${command_pid}"
  local status=$?

  if [ -n "${process_group}" ]; then
    terminate_process_group "${process_group}"
  fi
  wait "${tail_pid}" || true
  return "${status}"
}

print_test_info() {
  echo -e "\033[1;34m=== TEST INFO ===\033[0m"
  echo -e "  \033[33mDevice:\033[0m ${npu_type}"
  if [ "${npu_type}" != "cpu" ]; then
    echo -e "  \033[33mNPU count:\033[0m ${num_npus}"
  fi
  echo -e "  \033[33mCoverage:\033[0m ${enable_coverage}"
  echo -e "  \033[33mContinue after failure:\033[0m ${continue_on_error}"
  echo -e "  \033[33mTargets:\033[0m"
  for target in "${targets[@]}"; do
    echo -e "    \033[32m-\033[0m ${target}"
  done
  echo -e "\033[1;34m====================\033[0m"
}

print_summary() {
  local result target status log_file failed
  echo -e "\033[1;34m=== TEST SUMMARY ===\033[0m"
  for result in "${test_results[@]}"; do
    IFS='|' read -r target status log_file <<< "${result}"
    echo -e "  ${status}: ${target}"
    echo -e "    log: ${log_file}"
  done
  if [ "${npu_type}" != "cpu" ] && [ "${#failed_logs[@]}" -gt 0 ]; then
    echo -e "\033[1;31m=== FAILED TEST LOGS ===\033[0m"
    for failed in "${failed_logs[@]}"; do
      IFS='|' read -r target log_file <<< "${failed}"
      echo "::group::${target} failure log"
      cat "${log_file}"
      echo "::endgroup::"
    done
  fi
}

all_tests_skipped() {
  local log_file="$1"
  local summary
  summary=$(grep -E '=+ .*(passed|skipped|error|failed).* in [0-9.]+s' "${log_file}" | tail -1)
  [ -n "${summary}" ] &&
    echo "${summary}" | grep -Eq '[0-9]+ skipped' &&
    ! echo "${summary}" | grep -Eq '[0-9]+ (passed|failed|errors?)'
}

environment_gate_skip() {
  # Only an environment gate (e.g. the pool memcache transfer probe) must fail
  # when every test skips; hardware/feature skips (FA3 on A2, A5-only files
  # selected for a full-suite run) are expected and must stay green. Gates
  # announce themselves through _skip_gate as "[<name>_gate] <reason>".
  local log_file="$1"
  grep -Eq '\[[a-z_]+_gate\]' "${log_file}"
}

run_pytest_target() {
  local target="$1"
  test_index=$((test_index + 1))
  local log_name="${target}"
  log_name="${log_name#tests/}"
  log_name="${log_name%.py}"
  log_name="${log_name//[^a-zA-Z0-9_.-]/_}"
  local log_file="${pytest_log_dir}/${test_index}-${log_name}.log"
  echo "::group::${target}"
  echo -e "\033[1;34m=== Running target: ${target} ===\033[0m"
  local start_time=0
  if [ "${record_timing}" = true ]; then
    start_time=$(date +%s%N)
  fi
  if [ "${enable_coverage}" = "true" ]; then
    setup_coverage "${target}"
    set +e
    run_logged_command "${log_file}" python -m coverage run --rcfile="${project_root}/tests/coveragerc" -m pytest -sv --color=yes "${target}"
  else
    set +e
    if [ "${npu_type}" = "cpu" ]; then
      run_logged_command "${log_file}" python -m slipcover --source="${project_root}/vllm_ascend" --omit="*/tests/*,*/ops/triton/*" --json --out "${project_root}/tests/coverage.json" -m pytest -n 8 -sv --color=yes "${target}"
    else
      run_logged_command "${log_file}" pytest -sv --color=yes "${target}"
    fi
  fi
  local status=$?
  set -e
  # When a target fails, mark its covdata dir so the downstream coverage
  # assembler treats it as unusable and backfills from the OBS history
  # instead of shipping the failed run's partial coverage.
  if [ "${status}" -ne 0 ] && [ "${enable_coverage}" = "true" ]; then
    echo "1" > "$(dirname "${COVERAGE_FILE}")/FAILED"
  fi
  if [ "${record_timing}" = true ]; then
    local elapsed_ns=$(( $(date +%s%N) - start_time ))
    local elapsed=$(( elapsed_ns / 1000000000 )).$(( (elapsed_ns % 1000000000) / 100000000 ))
    timing_entries+=("{\"name\":\"${target}\",\"passed\":$([ ${status} -eq 0 ] && echo true || echo false),\"elapsed\":${elapsed}}")
  fi
  echo "::endgroup::"
  if [ "${status}" -eq 0 ]; then
    if all_tests_skipped "${log_file}" && environment_gate_skip "${log_file}"; then
      # pytest exits 0 when every test is skipped. A target skipped by an
      # environment gate must not report a green job; other skips are expected.
      test_results+=("${target}|SKIPPED|${log_file}")
      echo "::error title=No tests executed::${target} was skipped by an environment gate; see ${log_file}"
      if [ "${overall_status}" -eq 0 ]; then
        overall_status=6
      fi
    else
      test_results+=("${target}|PASSED|${log_file}")
    fi
  elif [ "${status}" -eq 5 ] && grep -Eq 'collected 0 items / [1-9][0-9]* skipped[[:space:]]*$' "${log_file}"; then
    # A collection skip can yield exit 5 even when the target is valid.
    test_results+=("${target}|SKIPPED|${log_file}")
  else
    test_results+=("${target}|FAILED|${log_file}")
    failed_logs+=("${target}|${log_file}")
    if [ "${overall_status}" -eq 0 ]; then
      overall_status="${status}"
    fi
    if [ "${record_timing}" != true ] && [ "${continue_on_error}" != true ]; then
      print_summary
      exit "${status}"
    fi
  fi
}

run_pytest_batch() {
  local target="$1"
  shift
  local batch_targets=("$@")
  test_index=$((test_index + 1))
  local log_file="${pytest_log_dir}/${test_index}-cpu-ut.log"

  echo -e "\033[1;34m=== Running target: ${target} ===\033[0m"
  local start_time=0
  if [ "${record_timing}" = true ]; then
    start_time=$(date +%s%N)
  fi
  if [ "${enable_coverage}" = "true" ]; then
    echo "DEBUG: Go to the [Coverage Branch] page."
    setup_coverage "cpu-ut"
    set +e
    run_logged_command "${log_file}" python -m coverage run --rcfile="${project_root}/tests/coveragerc" -m pytest -sv --color=yes "${batch_targets[@]}"
  else
    set +e
    if [ "${npu_type}" = "cpu" ]; then
      run_logged_command "${log_file}" python -m slipcover --source="${project_root}/vllm_ascend" --omit="*/tests/*,*/ops/triton/*" --json --out "${project_root}/tests/coverage.json" -m pytest -n 8 -sv --color=yes "${batch_targets[@]}"
    else
      run_logged_command "${log_file}" pytest -sv --color=yes "${batch_targets[@]}"
    fi
  fi
  local status=$?
  set -e
  if [ "${status}" -ne 0 ] && [ "${enable_coverage}" = "true" ]; then
    echo "1" > "$(dirname "${COVERAGE_FILE}")/FAILED"
  fi
  if [ "${record_timing}" = true ]; then
    local elapsed_ns=$(( $(date +%s%N) - start_time ))
    local elapsed=$(( elapsed_ns / 1000000000 )).$(( (elapsed_ns % 1000000000) / 100000000 ))
    timing_entries+=("{\"name\":\"${target}\",\"passed\":$([ ${status} -eq 0 ] && echo true || echo false),\"elapsed\":${elapsed}}")
  fi
  if [ "${status}" -eq 0 ]; then
    test_results+=("${target}|PASSED|${log_file}")
  else
    test_results+=("${target}|FAILED|${log_file}")
    failed_logs+=("${target}|${log_file}")
    if [ "${overall_status}" -eq 0 ]; then
      overall_status="${status}"
    fi
    if [ "${record_timing}" != true ] && [ "${continue_on_error}" != true ]; then
      print_summary
      exit "${status}"
    fi
  fi
}

print_timing_json() {
  if [ "${#timing_entries[@]}" -eq 0 ]; then
    return
  fi
  local json="["
  local i=0
  for entry in "${timing_entries[@]}"; do
    if [ "${i}" -gt 0 ]; then
      json+=","
    fi
    json+="${entry}"
    i=$((i + 1))
  done
  json+="]"
  echo "${json}" > "${pytest_log_dir}/test_timing_data.json"
  echo -e "\033[1;34m=== Timing data written to ${pytest_log_dir}/test_timing_data.json ===\033[0m"
}

print_test_info
setup_vllm_cache_root
ensure_a5_cannbot_ops

if [ "${npu_type}" = "cpu" ]; then
  run_pytest_batch "cpu-ut (${#targets[@]} targets)" "${targets[@]}"
elif [ "${mode}" = "with-device" ]; then
  aclgraph_capture_replay="tests/e2e/pull_request/two_card/aclgraph/test_aclgraph_capture_replay.py"
  run_aclgraph_capture_replay=0
  for target in "${targets[@]}"; do
    if [ "${target}" = "${aclgraph_capture_replay}" ]; then
      run_aclgraph_capture_replay=1
      continue
    fi
    run_pytest_target "${target}"
  done
  if [ "${run_aclgraph_capture_replay}" = "1" ]; then
    pip uninstall -y triton-ascend triton
    run_pytest_target "${aclgraph_capture_replay}"
  fi
else
  for target in "${targets[@]}"; do
    run_pytest_target "${target}"
  done
fi

print_timing_json
print_summary
exit "${overall_status}"
