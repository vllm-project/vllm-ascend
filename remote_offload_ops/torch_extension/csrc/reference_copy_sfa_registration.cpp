#include <torch/library.h>
// 保留来源算子的 caller-owned ABI；不覆盖现有 remote CopySFA/KSC。
TORCH_LIBRARY_FRAGMENT(custom, m) {
  m.def("a5_reference_copy_c8(Tensor(a!) hbm_kv, Tensor source_kv, "
        "Tensor hbm_table, Tensor source_table, Tensor copy_src_ids, "
        "Tensor copy_dst_slots, Tensor copy_counts) -> ()");
  m.def("a5_reference_fused_copy_sfa_c8(Tensor query, Tensor(a!) hbm_kv, "
        "Tensor source_kv, Tensor hbm_table, Tensor source_table, "
        "Tensor slots, Tensor source_ids, Tensor query_miss_counts, "
        "Tensor actual_q, Tensor resident_lengths, Tensor copy_src_ids, "
        "Tensor copy_dst_slots, Tensor copy_counts, float scale, "
        "Tensor(b!) attention_out) -> ()");
}
