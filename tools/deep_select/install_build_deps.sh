#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
# Install the C++20 <format> toolchain required by DeepSelect's upstream
# csrc/api.cpp. bisheng ships with CANN but uses the host C++ library, so the
# A5 images and CI must provide GCC 13+ (or an equivalent libstdc++).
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
        if ! command -v g++-14 >/dev/null 2>&1 && [[ ! -x /opt/openEuler/gcc-toolset-14/root/usr/bin/g++ ]]; then
            yum install -y gcc-toolset-14-gcc-c++
        fi
        ;;
    *)
        echo "Unsupported DeepSelect build distribution: ${ID:-unknown}" >&2
        exit 1
        ;;
esac
