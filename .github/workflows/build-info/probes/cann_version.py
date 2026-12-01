# SPDX-License-Identifier: Apache-2.0
"""Print the installed CANN Toolkit version."""

import argparse
import platform
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("toolkit_dir", type=Path)
    toolkit_dir = parser.parse_args().toolkit_dir
    latest = toolkit_dir / "latest"
    paths = (
        latest / f"{platform.machine()}-linux" / "ascend_toolkit_install.info",
        latest / "version.info",
        toolkit_dir / "version.info",
    )
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            key, _, value = line.partition("=")
            if key.strip().lower() == "version" and value.strip():
                print(value.strip())
                return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
