# Native CPU MoE dispatch on Model Runner V2

The optional dispatcher runs inside a single Ascend worker. The V2 weight loader
prepares the NZ host bytes and resident NPU slots. The CPU kernel and DMA
registration borrow the same host addresses, including each scale's physical
stride. The expert offload manager owns them until the NPU stream is drained
and the C++ threads have stopped.

Eager execution publishes the active row count and a sequence number after
staging hidden states, expert IDs, weights, and the current residency map.
During ACL graph capture each site gets its own sequence and completion flags.
Replaying the captured writes submits a fresh native task. The NPU waits for
the weight-ready signal before reading slots and for the output-ready signal
before combining the CPU result. Native dispatch uses the companion CPU
backend's versioned `kt.native_dispatch_api.v1` capsule.

See [expert offload configuration](../../docs/source/user_guide/configuration/additional_config.md#expert_offload_config)
for the supported model, build commands, graph capacity and DSpark routing.
