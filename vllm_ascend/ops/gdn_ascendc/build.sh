#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source the Ascend CANN environment before building}"
cd "$(dirname "$0")"
tmpdir=$(mktemp -d .build-XXXXXX)
trap 'rm -f "$tmpdir/libgdn_verify.so" "$tmpdir/libgdn_commit.so"; rmdir "$tmpdir"' EXIT
for op in verify commit; do
    bisheng -O3 -fPIC --shared -x asc --npu-arch=dav-3510 "$op.asc" -o "$tmpdir/libgdn_$op.so" \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl
done
mv "$tmpdir"/libgdn_*.so .
