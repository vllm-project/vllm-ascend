"""Unit tests for the DSML orphan-closer guard used by the PD proxy.

The guard is pure logic: it consumes per-chunk ``token_ids`` and decides whether an
orphan DSML closer was emitted at block depth 0.  No NPU / PD cluster is needed, so
these tests run anywhere pytest is available.

Run: pytest tests/ut/dsml/test_dsml_guard.py -v
"""

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
PROXY = ROOT / "examples" / "disaggregated_prefill_v1" / "load_balance_proxy_server_example.py"


@pytest.fixture(scope="module")
def proxy():
    assert PROXY.is_file(), f"proxy example not found at {PROXY}"
    spec = importlib.util.spec_from_file_location("lbp_under_test", PROXY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _open_block(m):
    """Tokens of `<DSML calls>`: '<' + marker + ' calls' + '>'."""
    return [m.DSML_OPEN, m.DSML_TK, 10699, 1018]


def _close_block(m):
    """Tokens of `</DSML calls>`: '</' + marker + ' calls' + '>'."""
    return [m.DSML_CLOSE, m.DSML_TK, 10699, 32]


def test_normal_block_is_not_a_leak(proxy):
    m = proxy
    guard = m.DsmlGuard()
    ids = (
        _open_block(m)
        + [m.DSML_OPEN, m.DSML_TK, 34756, 2329, 1234]  # invoke + name
        + [m.DSML_OPEN, m.DSML_TK, 10767, 2329, 5678]  # parameter + name
        + [m.DSML_CLOSE, m.DSML_TK, 10767, 1018]
        + [m.DSML_CLOSE, m.DSML_TK, 34756, 1018]
        + _close_block(m)
    )
    assert guard.feed(ids) is None
    assert guard.depth == 0


@pytest.mark.parametrize(
    "closer_ids, expected",
    [
        ([1718, 128825, 10767, 1018], "parameter"),
        ([1718, 128825, 34756, 1018], "invoke"),
        ([1718, 128825, 10699, 32], "calls"),
    ],
)
def test_orphan_closers_at_depth_zero_are_reported(proxy, closer_ids, expected):
    guard = proxy.DsmlGuard()
    assert guard.feed(closer_ids) == expected
    assert guard.depth == 0, "an orphan closer must not move the depth"


def test_opener_split_across_chunks_is_still_counted(proxy):
    m = proxy
    guard = m.DsmlGuard()
    assert guard.feed([m.DSML_OPEN]) is None  # '<' arrives alone
    assert guard.depth == 0
    assert guard.feed([m.DSML_TK, 10699, 1018]) is None  # rest of the opener
    assert guard.depth == 1


def test_closer_split_across_chunks_is_still_detected(proxy):
    m = proxy
    guard = m.DsmlGuard()
    assert guard.feed([m.DSML_CLOSE]) is None  # '</' arrives alone
    assert guard.feed([m.DSML_TK, 10767, 1018]) == "parameter"


def test_plain_text_slash_is_not_mistaken_for_dsml(proxy):
    """`</div>`-like ids never carry the dedicated marker token."""
    guard = proxy.DsmlGuard()
    assert guard.feed([1718, 1000, 2000, 3000]) is None


def test_nested_close_after_open_is_accepted(proxy):
    m = proxy
    guard = m.DsmlGuard()
    guard.feed(_open_block(m))
    guard.feed([m.DSML_OPEN, m.DSML_TK, 34756])  # invoke open
    assert guard.feed([m.DSML_CLOSE, m.DSML_TK, 34756, 1018]) is None
    assert guard.depth == 1
    assert guard.feed(_close_block(m)) is None
    assert guard.depth == 0


def test_reset_clears_carry_and_depth(proxy):
    m = proxy
    guard = m.DsmlGuard()
    guard.feed(_open_block(m))
    assert guard.depth == 1
    guard.reset()
    assert guard.depth == 0
    # after reset the stale '<' carry must be gone, so a bare closer is a leak
    assert guard.feed([m.DSML_CLOSE, m.DSML_TK, 10767, 1018]) == "parameter"


@pytest.mark.parametrize("depth, keyword", [(0, "calls"), (1, "invoke"), (2, "parameter")])
def test_opener_matches_depth(proxy, depth, keyword):
    guard = proxy.DsmlGuard()
    guard.depth = depth
    opener = guard.opener()
    assert opener.startswith("<")
    assert keyword in opener


def test_tail_messages_keep_system_and_recent(proxy):
    m = proxy
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "a" * 100},
        {"role": "assistant", "content": "b" * 100},
        {"role": "user", "content": "latest"},
    ]
    kept = m.dsml_tail_messages(msgs, 50)
    assert kept[0] == msgs[0], "system prompt must be preserved"
    assert kept[-1]["content"] == "latest", "most recent message must be preserved"
    assert len(kept) < len(msgs), "budget must drop older messages"


def test_tail_messages_without_system(proxy):
    m = proxy
    msgs = [{"role": "user", "content": "x" * 40}, {"role": "user", "content": "y" * 40}]
    kept = m.dsml_tail_messages(msgs, 50)
    assert kept == msgs[-1:], "only the most recent message fits the budget"
