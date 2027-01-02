import pytest

from vllm_ascend.patch.platform import patch_fast_add_compat as compat


def test_drop_unsupported_kv_hints_removes_when_unsupported(monkeypatch):
    monkeypatch.setattr(
        compat,
        "fast_add_capabilities",
        lambda force=False: compat.FastAddCaps(False, "missing kv_hints", "0.30.0"),
    )
    out = compat.drop_unsupported_kv_hints({"kv_hints": object(), "external_req_id": "r1", "priority": 1})
    assert "kv_hints" not in out
    assert out["external_req_id"] == "r1"
    assert out["priority"] == 1


def test_drop_unsupported_kv_hints_keeps_when_supported(monkeypatch):
    monkeypatch.setattr(
        compat,
        "fast_add_capabilities",
        lambda force=False: compat.FastAddCaps(True, "ok", "0.34.0"),
    )
    hint = object()
    out = compat.drop_unsupported_kv_hints({"kv_hints": hint, "priority": 1})
    assert out["kv_hints"] is hint


@pytest.mark.parametrize(
    "engine,env,expected",
    [
        ("TextStaticEngine", "1", True),
        ("TextStaticEngine", "0", False),
        ("TextStaticEngine", True, True),
        ("TextStaticEngine", False, False),
        ("VllmBatchingEngine", "1", False),
        ("TextStaticEngine", "", False),
    ],
)
def test_resolve_owner_loop_enabled(engine, env, expected):
    assert compat.resolve_owner_loop_enabled(engine, env) is expected
