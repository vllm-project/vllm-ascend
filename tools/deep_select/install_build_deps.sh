#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
# Install the host C++20 toolchain used by the DeepSelect custom builder.
# The host translation unit uses std::format, so GCC 13+ is required; the
# AscendC kernels continue to use the bisheng shipped with CANN.
set -euo pipefail

# shellcheck source=/dev/null
source /etc/os-release

case "${ID:-}" in
    ubuntu)
        apt-get update -y
        if ! command -v g++-14 >/dev/null 2>&1 && ! command -v g++-13 >/dev/null 2>&1; then
            apt-get install -y --no-install-recommends software-properties-common gpg-agent
            add-apt-repository -y ppa:ubuntu-toolchain-r/test
            apt-get update -y
            apt-get install -y --no-install-recommends g++-13
        fi
        ;;
    openEuler|openeuler)
        toolset_root=/opt/openEuler/gcc-toolset-14/root/usr
        if ! command -v g++-14 >/dev/null 2>&1 && [[ ! -x "${toolset_root}/bin/g++" ]]; then
            yum install -y gcc-toolset-14-gcc-c++ gcc-toolset-14-libgcc
        elif [[ ! -e "${toolset_root}/lib64/libgcc_s.so.1" ]]; then
            # gcc-toolset-14-gcc-c++ only requires the system libgcc, but its
            # g++ driver still links against the toolset's own libgcc_s; install
            # it explicitly or shared-library links fail with "cannot find
            # .../gcc-toolset-14/root/usr/lib64/libgcc_s.so.1".
            yum install -y gcc-toolset-14-libgcc
        fi
        ;;
    *)
        echo "Unsupported DeepSelect build distribution: ${ID:-unknown}" >&2
        exit 1
        ;;
esac
