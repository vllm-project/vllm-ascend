# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project


def pytest_addoption(parser):
    parser.addoption("--qwen4-av-target", default="Eco-Tech/Qwen4-35B-A3B-w4a8c8")
    parser.addoption("--qwen4-av-draft", default="RadixArk/Qwen4-35B-A3B-Dflash2")
