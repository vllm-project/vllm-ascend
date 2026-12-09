# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


def pytest_addoption(parser):
    parser.addoption(
        "--dsv41-model-config",
        type=str,
        default=None,
        help="Path to the deployed DeepSeek V4.1 config.json for fusion acceptance tests",
    )
