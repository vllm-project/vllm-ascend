# Optional 3FS bridge

Build against the vnext KVCache SDK. Use the SDK's matching runtime libraries.

```sh
cmake -S csrc/threefs -B build/threefs -DTHREEFS_SDK_ROOT="$SDK_PREFIX"
cmake --build build/threefs --target threefs
```

Set `threefs_library` in `kv_connector_extra_config` to the absolute path of
`libthreefs.so`. The stock SDK uses registered RDMA buffers. No additional
build flag is required for the experimental Linux ELF extension proposed in
[3FS RFC 498](https://github.com/deepseek-ai/3FS/issues/498).

## Local SHM

Only use this in an isolated single-host deployment with one trusted client,
one IB device, a private tmpfs mount and the same effective UID. Address and
rkey matching does not authenticate callers. Never enable it on shared or
externally accessible clusters. IB is still required.

1. Build the matching 3FS storage service and extended SDK. Start both
   storage and the worker with the same fresh absolute path, for example
   `export HF3FS_LOCAL_SHM_FILE="$(mktemp -d /dev/shm/hf3fs.XXXXXXXX)/buffer"`.
   Run the command once and propagate the resulting value to both processes.
2. Allow at least 256 MiB plus 64 KiB of tmpfs space and enough memlock.
   The first allocation reserves at least 256 MiB for a full 16-slot wave,
   even with a smaller configured depth. Larger first requests require more
   space. The mapping cannot grow after publication.
3. Check the SDK's LOCAL_SHM GET and PUT counters on clean shutdown. Verify
   the payload against a control run with the variable unset. Use a fresh
   directory after stopping both processes on failure.

With the variable unset the bridge always uses standard registration. With
the variable set and the optional SDK symbol absent it warns and falls back
to standard registration. A failed allocation on a capable SDK raises an
error. Storage may still use RDMA for individual nonmatching descriptors.
This option covers CPU-side payload movement only. H2D still uses ACL memcpy.
