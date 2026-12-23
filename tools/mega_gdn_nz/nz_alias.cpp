// SPDX-License-Identifier: Apache-2.0
// Read-only INT8 NZ alias for static A3 inference weights.
#include <torch/library.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/aten/common/from_blob.h>

namespace {
at::Tensor nz_int8_as_nd(const at::Tensor& src) {
  namespace npu = at_npu::native::custom_ops;
  TORCH_CHECK(src.device().type() == c10::DeviceType::PrivateUse1 && src.scalar_type() == at::kChar,
              "Expected an NPU INT8 weight");
  TORCH_CHECK(src.dim() == 2 && src.storage_offset() == 0 && src.is_contiguous() && npu::get_npu_format(src) == 29,
              "Expected an offset-zero FRACTAL_NZ matrix");
  const auto i = src.size(0), o = src.size(1);
  TORCH_CHECK((i == 5120 && (o == 48 || o == 8192)) || (i == 3072 && o == 5120), "Unsupported A3 TP2 projection");
  const auto blocks = (o + 31) / 32;
  const auto size = i * blocks * 32;
  auto storage = src.storage();
  TORCH_CHECK(npu::get_storage_size(src) == size && storage.nbytes() == static_cast<size_t>(size),
              "Unexpected FRACTAL_NZ physical size");
  TORCH_CHECK(src.data_ptr() == storage.data() && reinterpret_cast<uintptr_t>(src.data_ptr()) % 32 == 0,
              "NZ weight must own its aligned storage");
  // Make a 1-D ND base first so the four-dimensional view keeps format ND (not NCHW).
  // Hold a strong reference to the original NPU storage even if its Parameter is replaced.
  auto raw = at_npu::native::from_blob(
      src.data_ptr(), {size}, [owner = std::move(storage)](void*) {}, src.options(), src.device());
  auto view = raw.view({blocks, i / 16, 16, 32});
  TORCH_CHECK(view.data_ptr() == src.data_ptr() && npu::get_npu_format(view) == 2 && npu::get_npu_format(src) == 29,
              "Unexpected alias pointer or format");
  return view;
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(mega_gdn_a3, m) {
  m.def("nz_int8_as_nd(Tensor(a) src) -> Tensor(a)");
  m.impl("nz_int8_as_nd", c10::DispatchKey::PrivateUse1, &nz_int8_as_nd);
}
