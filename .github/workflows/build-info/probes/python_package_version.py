# SPDX-License-Identifier: Apache-2.0
"""Print the version of an installed Python distribution."""

import argparse
import sys
from importlib.metadata import PackageNotFoundError, version

NOT_INSTALLED = 3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution")
    args = parser.parse_args()
    try:
        print(version(args.distribution))
    except PackageNotFoundError:
        return NOT_INSTALLED
    return 0


if __name__ == "__main__":
    sys.exit(main())
