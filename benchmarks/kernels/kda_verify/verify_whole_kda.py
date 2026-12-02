# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for the three-buffer verification benchmark."""

if __package__:
    from .replay.verify_whole_kda import main
else:
    from replay.verify_whole_kda import main


if __name__ == "__main__":
    main(default_workspace="three-buffer")
