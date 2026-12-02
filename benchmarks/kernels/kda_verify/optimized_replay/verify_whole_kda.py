# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point. The replay tools now live under replay/."""

import sys
from pathlib import Path

if __package__:
    from ..replay.verify_whole_kda import main
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from replay.verify_whole_kda import main

if __name__ == "__main__":
    main()
