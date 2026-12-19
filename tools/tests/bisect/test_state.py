import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.bisect.state import BisectState

# Captured before any test patches the module attribute, so the helper can still create a real file.
_NAMED_TEMPORARY_FILE = tempfile.NamedTemporaryFile


@contextmanager
def _temporary_file_that_fails_to_write(*args, **kwargs):
    """A real temporary file whose ``write()`` raises, like a full or read-only disk."""
    with (
        _NAMED_TEMPORARY_FILE(*args, **kwargs) as temp_file,
        patch.object(temp_file, "write", side_effect=OSError("disk full")),
    ):
        yield temp_file


def test_bisect_state_save_and_load_round_trips(tmp_path: Path):
    path = tmp_path / "state.json"
    state = BisectState(
        good="a" * 40,
        bad="b" * 40,
        lo=2,
        hi=5,
        round_idx=3,
        verdicts={"c" * 40: "PASS", "d" * 40: "SKIP"},
    )

    state.save(path)

    assert BisectState.load(path, good="a" * 40, bad="b" * 40) == state


def test_bisect_state_load_ignores_stale_good_bad_range(tmp_path: Path):
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps(
            {
                "good": "old-good",
                "bad": "old-bad",
                "lo": 1,
                "hi": 2,
                "round_idx": 3,
                "verdicts": {},
            }
        ),
        encoding="utf-8",
    )

    assert BisectState.load(path, good="new-good", bad="new-bad") is None


def test_bisect_state_load_missing_file_returns_none(tmp_path: Path):
    assert BisectState.load(tmp_path / "missing.json", good="good", bad="bad") is None


@pytest.mark.parametrize("published_checkpoint", [True, False])
def test_save_write_failure_keeps_the_published_checkpoint(tmp_path: Path, published_checkpoint: bool):
    """A failed save must leave the previous checkpoint (or no file) intact and readable."""
    path = tmp_path / "state.json"
    if published_checkpoint:
        BisectState(good="a" * 40, bad="b" * 40, lo=2, hi=5).save(path)
        previous_bytes = path.read_bytes()

    state = BisectState(good="a" * 40, bad="b" * 40, lo=2, hi=4)
    with (
        patch.object(tempfile, "NamedTemporaryFile", _temporary_file_that_fails_to_write),
        pytest.raises(OSError),
    ):
        state.save(path)

    if published_checkpoint:
        # A truncated file would make load() raise JSONDecodeError and lose the whole search.
        assert path.read_bytes() == previous_bytes
        assert BisectState.load(path, good="a" * 40, bad="b" * 40) is not None
    else:
        assert not path.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_save_replace_failure_keeps_the_published_checkpoint(tmp_path: Path):
    path = tmp_path / "state.json"
    BisectState(good="a" * 40, bad="b" * 40, lo=2, hi=5).save(path)
    previous_bytes = path.read_bytes()

    with (
        patch.object(Path, "replace", side_effect=OSError("replace failed")),
        pytest.raises(OSError),
    ):
        BisectState(good="a" * 40, bad="b" * 40, lo=2, hi=4).save(path)

    assert path.read_bytes() == previous_bytes
    assert list(tmp_path.glob("*.tmp")) == []
