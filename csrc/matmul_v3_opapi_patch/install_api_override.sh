#!/bin/bash
set -euo pipefail
source_dir=$(realpath "${1:?Provide the configured ops-nn source directory}")
repo=$(cd "$(dirname "$0")/../.." && pwd)
patch="$repo/csrc/matmul_v3_opapi_patch/ops_nn_9908.diff"
# Accept the exact PR head or its pinned base with the patch applied.
revision=$(git -C "$source_dir" rev-parse HEAD)
if [[ "$revision" != b73295b37d0fbcb37be0c824f7163313152f0ca8 ]]; then
    test "$revision" = a452f1cfc5ed268cecd714673845e0dcafe3130f
    git -C "$source_dir" apply --reverse --check "$patch"
fi
library="$source_dir/build/libcust_opapi.so"
test -f "$library"
nm -D --defined-only "$library" | grep ' T aclnnMatmulGetWorkspaceSize$' > /dev/null
vendor="$repo/vllm_ascend/_cann_ops_matmul_v3/vendors/custom_matmulv3"
mkdir -p "$vendor/op_api/lib"
cp "$library" "$vendor/op_api/lib/libcust_opapi.so"
rpath_script=$(mktemp)
trap 'rm -f "$rpath_script"' EXIT
printf 'file(RPATH_REMOVE FILE "%s")\n' "$vendor/op_api/lib/libcust_opapi.so" > "$rpath_script"
cmake -P "$rpath_script"
resolved=$(ldd "$vendor/op_api/lib/libcust_opapi.so")
if grep -E 'not found|/stub/' <<< "$resolved"; then
    echo 'API library must resolve real SDK dependencies' >&2
    exit 1
fi
printf '%s\n' "$resolved"
sha256sum "$vendor/op_api/lib/libcust_opapi.so"
# The API search path is cached during torch_npu import, before utils bootstrap.
# Install a stdlib-only Python startup hook, as used by the existing FLA OPP.
python - "$repo" "$vendor" <<'PYHOOK'
import shutil
import sys
import sysconfig
from pathlib import Path
repo, vendor = sys.argv[1:]
purelib = Path(sysconfig.get_path("purelib"))
shutil.copyfile(Path(repo) / "csrc/matmul_v3_opapi_patch/early_opp_env.py",
                purelib / "vllm_ascend_matmul_v3_env.py")
(purelib / "000_vllm_ascend_matmul_v3.pth").write_text(
    "import vllm_ascend_matmul_v3_env; vllm_ascend_matmul_v3_env.bootstrap("
    + repr(vendor) + ")\n")
print("Installed early OPP hook in", purelib)
PYHOOK
