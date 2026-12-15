"""Static fixtures shared by E2E tests.

Import ``ASSETS_ROOT`` instead of building a relative path from the test file:
tests move between directories, the assets do not.
"""

from pathlib import Path

ASSETS_ROOT = Path(__file__).parent
