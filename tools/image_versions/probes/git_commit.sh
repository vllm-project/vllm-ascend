#!/bin/sh
# SPDX-License-Identifier: Apache-2.0

set -eu

NOT_FOUND=3
checkout=$1
[ -e "$checkout/.git" ] || exit "$NOT_FOUND"
exec git -C "$checkout" rev-parse --verify HEAD
