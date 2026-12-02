# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point. The replay tools now live under replay/."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    run_path(str(Path(__file__).resolve().parents[1] / "replay" / "extract_whole.py"), run_name="__main__")
