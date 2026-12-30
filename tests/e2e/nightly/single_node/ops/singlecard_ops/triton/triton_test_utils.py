# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def assert_same_kernel(kernel, launches: int):
    """Check the compiled artifact hash across launches, including warm-cache hits."""
    run = kernel.run
    hashes = []

    def record(*args, **kwargs):
        result = run(*args, **kwargs)
        assert result is not None and result.hash
        hashes.append(result.hash)
        return result

    with patch.object(kernel, "run", record):
        yield
    # Different grids can return distinct objects backed by the same compiled artifact.
    assert len(hashes) == launches
    assert len(set(hashes)) == 1, f"{kernel.__name__} selected multiple compiled artifacts: {hashes}"
