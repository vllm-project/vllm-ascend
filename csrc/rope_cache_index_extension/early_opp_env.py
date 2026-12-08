"""Publish the optional RopeCacheIndex vendor before torch_npu imports."""

import os


def bootstrap(vendor_path):
    """Keep other vendors intact and do nothing when the override is absent."""
    if not os.path.isfile(os.path.join(vendor_path, "op_api", "lib", "libcust_opapi.so")):
        return
    paths = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(
        [vendor_path] + [path for path in paths if path and path != vendor_path]
    )
