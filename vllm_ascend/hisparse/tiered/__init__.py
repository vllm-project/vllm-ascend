# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Role-tiered HiSparse residency on Ascend.

Core lays out, schedules and resolves one residency class per index group.
This package keeps leaders (the layers producing an index group's top-k) and
followers (the layers reusing it) apart on Ascend, through Core's extension
points only: the KV cache config builder lays the groups out, the HiSparse
backend assigns the classes when the caches are bound, and the connector
selects the scheduler-side coordinator and the worker.
"""
