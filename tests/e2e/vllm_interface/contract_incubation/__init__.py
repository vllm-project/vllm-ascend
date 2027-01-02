# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Incubating vendor-neutral contract tests for the vLLM interface channel.

Pure-CPU tests pinning vLLM contract invariants. They accumulate a real-run
track record in the Ascend NPU job, then graduate to vLLM upstream ``tests/``
(with the ``cpu_test`` marker), after which the copy here is removed.
"""
