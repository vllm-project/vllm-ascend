# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the stream resource helper without requiring CANN or an NPU."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def stream_resource_helper(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++ compiler is required for the stream resource regression")
    header = Path(__file__).resolve().parents[3] / "csrc/aclnn_torch_adapter/op_api_common.h"
    source = header.read_text()
    helper = source.split("inline void SyncStreamResInCurrentThread", 1)[1].split("#define EXEC_NPU_CMD", 1)[0]
    directory = tmp_path_factory.mktemp("stream-resource-helper")
    harness = directory / "helper.cpp"
    harness.write_text(
        r"""
#include <cassert>
#include <stdexcept>
#include <string>
using aclError = int;
using aclrtStream = void *;
constexpr int ACL_SUCCESS = 0;
#define RTLD_DEFAULT nullptr
template <typename... Args> void fail(Args... args) { ((void)args, ...); throw std::runtime_error("ACL failure"); }
#define TORCH_CHECK(condition, ...) \
  do { if (!(condition)) fail(__VA_ARGS__); } while (false)
int mode, lookups = 0, loads = 0, calls = 0, error_reads = 0;
void *stream = reinterpret_cast<void *>(42);
aclError use_stream(aclrtStream received) {
  assert(received == stream);
  ++calls;
  return mode == 4 || mode == 5 ? 1 : ACL_SUCCESS;
}
void *dlsym(void *handle, const char *name) {
  assert(std::string(name) == "aclrtUseStreamResInCurrentThread");
  ++lookups;
  if (mode == 0 || mode == 1 || (mode == 2 && !handle)) return nullptr;
  return reinterpret_cast<void *>(&use_stream);
}
void *GetOpApiLibHandler(const char *name) {
  assert(std::string(name) == "libascendcl.so");
  ++loads;
  return mode == 0 ? nullptr : reinterpret_cast<void *>(1);
}
const char *aclGetRecentErrMsg() {
  ++error_reads;
  return mode == 5 ? nullptr : "resource error";
}
"""
        + "inline void SyncStreamResInCurrentThread"
        + helper
        + r"""
int main(int argc, char **argv) {
  assert(argc == 2);
  mode = std::stoi(argv[1]);
  for (int i = 0; i < 2; ++i) {
    bool threw = false;
    try { SyncStreamResInCurrentThread(stream); }
    catch (const std::runtime_error &) { threw = true; }
    assert(threw == (mode >= 4));
  }
  assert(calls == (mode >= 2 ? 2 : 0));
  assert(error_reads == (mode >= 4 ? 2 : 0));
  assert(loads == (mode <= 2 ? 1 : 0));
  assert(lookups == (mode == 1 || mode == 2 ? 2 : 1));
}
"""
    )
    executable = directory / "helper"
    subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", str(harness), "-o", str(executable)], check=True
    )
    return executable


@pytest.mark.parametrize(
    "mode", range(6), ids=["missing-library", "missing-symbol", "library-fallback", "success", "error", "null-error"]
)
def test_stream_resource_sync(stream_resource_helper, mode):
    subprocess.run([str(stream_resource_helper), str(mode)], check=True)
