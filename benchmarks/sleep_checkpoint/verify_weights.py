# SPDX-License-Identifier: Apache-2.0
"""Read settings on real workers after the model has warmed up."""

import ctypes
import os


class Verify:
    def runtime_settings(self):
        lib = ctypes.CDLL("libtorch_npu.so")
        fn = lib._ZN7c10_npu6option14OptionsManager18GetTaskQueueEnableEv
        fn.restype = ctypes.c_uint32
        fn.argtypes = []
        api = ctypes.CDLL("libnnopbase.so")
        # Pinned libnnopbase.so only. This exported getter reads the configured
        # limit. It does not measure occupancy or actual cache hits.
        limit = api._ZN2op8internal18OpExecCacheManager17GetCacheSizeLimitEv
        limit.argtypes = []
        limit.restype = ctypes.c_size_t
        return {
            "rank": self.rank,
            "pid": os.getpid(),
            "task_queue_env": os.getenv("TASK_QUEUE_ENABLE"),
            "queue": fn(),
            "cache_env": os.getenv("ACLNN_CACHE_LIMIT"),
            "limit": limit(),
        }
