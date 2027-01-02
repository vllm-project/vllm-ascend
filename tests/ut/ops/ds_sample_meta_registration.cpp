// SPDX-License-Identifier: Apache-2.0

#include <torch/library.h>
#include "ds_sample_meta.h"

TORCH_LIBRARY(_ds_sample_meta_test, m) { m.def("ds_sample(Tensor logits, bool out_int64) -> (Tensor, Tensor)"); }

TORCH_LIBRARY_IMPL(_ds_sample_meta_test, Meta, m) { m.impl("ds_sample", &vllm_ascend::meta::ds_sample_output_meta); }
