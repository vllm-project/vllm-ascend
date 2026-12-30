# GDN tree FP32 preprocessing candidate

Status: dated operator validation evidence; model integration remains opt-in and requires scenario validation.

The existing `vllm_ascend.ops.gdn_tree_triton.tree_recurrent` wrapper retains its nine positional arguments. Three keyword-only flags default to False: `use_qk_l2norm_in_kernel`, `use_gate_in_kernel`, `use_beta_sigmoid_in_kernel`. The shared MTP tree caller can explicitly enable all three flags; its default is disabled. This extends the existing tree kernel rather than moving or duplicating its page/parent recurrence.

With norm enabled, Q/K are raw post-convolution BF16 projections; a positive finite `norm_epsilon` is mandatory. The candidate computes FP32 squared-sum, reciprocal square root, normalization, then Q scaling. Epsilon is explicit because installed native Python ABI does not document its value. With gate enabled, `g` carries raw a and contiguous FP32 per-V-head `A_log`/`dt_bias` on the input device are mandatory. Candidate FP32 gate formula is `exp(-exp(A_log) * softplus(a + dt_bias))`, with explicit `softplus_beta` (default 1) and `softplus_threshold` (default 20). With beta sigmoid enabled, `beta` carries raw b and sigmoid remains FP32 in registers. These formulas do not establish native numerical equivalence: reduction order, transcendental approximation, epsilon and compiler contraction require operator comparison.

Fused candidate scope: BF16 QKV and FP32 temporal state, existing packed contiguous query inputs, fixed-width contiguous column tables, native page stride preserved. Output remains V dtype. Only selected temporal pages are mutated; all other pages/padding and metadata remain untouched. No normalization or sigmoid intermediate is stored as BF16. `000` retains original preprocessing and recurrence semantics. No CPU fallback, host tensor reads, or new environment variable is introduced. The caller exposes an explicit configuration opt-in.

## Mapping and masks

Existing grid `(ceil(DV/BLOCK_V), NV, requests)` and parent-page reload remain unchanged. Raw Q/K use existing DK mask with zero padding, sum identity zero; normalized padded lanes remain zero. Gate reads are scalar per valid V head/token and bias/A_log index the same V head. State/output stores retain their original V/K masks. Root accepted-column and child-parent selection are unchanged.

Each program already holds FP32 state tile BLOCK_V*BLOCK_K (32 KiB for 64x128), plus recurrence products/reductions. Added live values are two FP32 DK vectors and scalar gates, without new state-sized buffers. Compiler allocation/liveness and actual UB requirement remain to be measured; no core count or UB size is hard-coded. Normalization is duplicated across V tiles and GQA heads in this first candidate. Optimization is deferred until correctness passes.

## Validation handoff

The standalone five-variant probe uses actual installed native recurrent ABI and fixed predeclared output/state tolerances. Compare E000, norm-only N100, beta-only B001, gate-only G010, and F111 on K1B1 incoming accepted1/2 plus K1B2 sibling paths. Native flags are independent and input meanings switch independently. Preserve strict metadata/input/unwritten-page/padding immutability and exact selected-path commit. E000 crosschecks original behavior after candidate source changes. Full outputs and full FP32 pages are checked, not summaries. Native epsilon is recorded as unknown; the candidate epsilon is recorded separately.

Final ordinary-MTP performance baseline must retain original native fused configuration. An unfused diagnostic is not a replacement baseline. The isolated 15-case managed NPU matrix passed the original fixed tolerances and strict input/state protection checks; this does not establish bitwise native equality or whole-model correctness. CPU wrapper tests are separate interface evidence. Model integration defaults to disabled; no performance result is asserted here.
