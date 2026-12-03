# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Select the host C++ standard required by Torch 2.14 in Triton Ascend post2."""

from importlib.metadata import distribution


def main() -> None:
    # Triton Ascend #1411 tracks the launcher building Torch headers with C++17.
    wheel = distribution("triton-ascend")
    if wheel.version != "3.6.0.post2":
        raise SystemExit(f"Review the Triton Ascend C++20 compatibility patch for {wheel.version}")

    launcher = wheel.locate_file("triton/backends/ascend/utils.py")
    original = launcher.read_text(encoding="utf-8")
    old_flags = 'cc_cmd += ["-std=c++17", "-shared", "-fPIC", "-o", so_path]'
    new_flags = old_flags.replace("c++17", "c++20")
    if original.count(old_flags) == 1 and new_flags not in original:
        launcher.write_text(original.replace(old_flags, new_flags), encoding="utf-8")
    elif old_flags in original or original.count(new_flags) != 1:
        raise SystemExit("Unexpected Triton Ascend host compiler flags")


if __name__ == "__main__":
    main()
