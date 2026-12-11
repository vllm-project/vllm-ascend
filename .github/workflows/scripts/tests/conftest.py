"""Make the workflow scripts next to this directory importable.

The gate modules under ``.github/workflows/scripts/`` are plain scripts
without a package ``__init__.py``, so the tests import them by adding that
directory to ``sys.path`` here once instead of in every module.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
