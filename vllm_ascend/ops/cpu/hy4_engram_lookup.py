# SPDX-License-Identifier: Apache-2.0
import ctypes
from functools import lru_cache
from pathlib import Path

from vllm.logger import logger as graph_logger


@lru_cache(maxsize=1)
def _lookup_library():
    """Retain one library handle for this worker process; CDLL calls release the GIL."""
    try:
        library = ctypes.CDLL(str(Path(__file__).with_name("engram_row_lookup_cpu.so")))
        fn = library.hy4_engram_rows
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_void_p,
            *([ctypes.c_int64] * 5),
        ]
        fn.restype = ctypes.c_int
        return library, fn
    except (OSError, AttributeError) as exc:
        graph_logger.warning_once("HYV4 row preparation native library unavailable; retaining original path: %s", exc)
        return None
