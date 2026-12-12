from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group, is_v1_kv_transfer_group


def submit_early_tail_save() -> None:
    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
        return

    def submit(connector: Any) -> None:
        callback = getattr(connector, "submit_early_tail_save", None)
        if callback is not None:
            callback()
        for child in getattr(connector, "sub_connectors", ()):
            submit(child)

    submit(get_kv_transfer_group())


@contextmanager
def attention_transfer_window() -> Iterator[None]:
    """Submit eligible tail saves after KV writes and before attention reads."""
    submit_early_tail_save()
    yield
