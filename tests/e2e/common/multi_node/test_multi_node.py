"""Common pytest entry for internal and external DP multi-node cases."""

import pytest

from tests.e2e.common.multi_node.dp_mode import resolve_dp_load_balancing


@pytest.mark.asyncio
async def test_multi_node() -> None:
    mode = resolve_dp_load_balancing()

    # Load only the dependencies required by the selected DP mode.
    if mode == "external":
        from tests.e2e.common.multi_node.external_dp.runner import run_external_dp

        await run_external_dp()
        return

    from tests.e2e.common.multi_node.internal_dp.runner import run_internal_dp

    await run_internal_dp()
