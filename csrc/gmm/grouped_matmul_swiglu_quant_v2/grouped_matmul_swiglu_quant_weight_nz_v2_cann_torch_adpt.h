/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef GROUPED_MATMUL_SWIGLU_QUANT_WEIGHT_NZ_V2_CANN_TORCH_ADPT_H
#define GROUPED_MATMUL_SWIGLU_QUANT_WEIGHT_NZ_V2_CANN_TORCH_ADPT_H

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <tuple>
#include <type_traits>
#include <unistd.h>

#include <ATen/Tensor.h>
#include <c10/util/Exception.h>
#include <c10/util/Optional.h>

#include <aclnn/aclnn_base.h>
#include <aclnn/opdev/common_types.h>

#include "../../aclnn_torch_adapter/NPUBridge.h"
#include "../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {

namespace detail {

using Cann17GetWorkspaceSizeFn = aclnnStatus (*)(
    const aclTensor *, const aclTensorList *, const aclTensorList *,
    const aclTensorList *, const aclTensor *, const aclTensor *,
    const aclTensor *, const aclTensor *, int64_t, int64_t, int64_t, int64_t,
    const aclIntArray *, aclTensor *, aclTensor *, uint64_t *,
    aclOpExecutor **);

using Cann17ExecuteFn = aclnnStatus (*)(void *, uint64_t, aclOpExecutor *,
                                        aclrtStream);

template <typename T>
struct Cann17FunctionTraits;

template <typename R, typename... Args>
struct Cann17FunctionTraits<R (*)(Args...)> {
  static constexpr std::size_t kArity = sizeof...(Args);
  using ArgsTuple = std::tuple<Args...>;
};

static_assert(
    Cann17FunctionTraits<Cann17GetWorkspaceSizeFn>::kArity == 17,
    "aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize must take 17 parameters");
static_assert(
    std::tuple_size<
        Cann17FunctionTraits<Cann17GetWorkspaceSizeFn>::ArgsTuple>::value == 17,
    "CANN-17 GetWorkspaceSize argument tuple size must be 17");
static_assert(
    std::is_same_v<
        Cann17FunctionTraits<Cann17GetWorkspaceSizeFn>::ArgsTuple,
        std::tuple<const aclTensor *, const aclTensorList *,
                   const aclTensorList *, const aclTensorList *,
                   const aclTensor *, const aclTensor *, const aclTensor *,
                   const aclTensor *, int64_t, int64_t, int64_t, int64_t,
                   const aclIntArray *, aclTensor *, aclTensor *, uint64_t *,
                   aclOpExecutor **>>,
    "CANN-17 GetWorkspaceSize parameter types and const qualifiers must match "
    "the official 17-parameter ABI");
static_assert(
    Cann17FunctionTraits<Cann17ExecuteFn>::kArity == 4,
    "aclnnGroupedMatmulSwigluQuantWeightNzV2 must take 4 parameters");
static_assert(
    std::is_same_v<
        Cann17FunctionTraits<Cann17ExecuteFn>::ArgsTuple,
        std::tuple<void *, uint64_t, aclOpExecutor *, aclrtStream>>,
    "CANN-17 Execute parameter types must match the official 4-parameter ABI");

inline const char *PathBasename(const char *path) noexcept {
  if (path == nullptr) {
    return nullptr;
  }
  const char *slash = std::strrchr(path, '/');
  return slash != nullptr ? (slash + 1) : path;
}

inline bool IsCustOpApiPath(const char *path) noexcept {
  const char *base = PathBasename(path);
  return base != nullptr && std::strcmp(base, "libcust_opapi.so") == 0;
}

inline bool IsOfficialOpApiTransformerPath(const char *path) noexcept {
  const char *base = PathBasename(path);
  if (base == nullptr) {
    return false;
  }
  constexpr const char kExactName[] = "libopapi_transformer.so";
  if (std::strcmp(base, kExactName) == 0) {
    return true;
  }
  constexpr const char kVersionPrefix[] = "libopapi_transformer.so.";
  constexpr std::size_t kPrefixLen = sizeof(kVersionPrefix) - 1;
  return std::strncmp(base, kVersionPrefix, kPrefixLen) == 0 &&
         base[kPrefixLen] != '\0';
}

inline void CopyStringTrunc(char *dst, std::size_t dst_size,
                            const char *src) noexcept {
  if (dst == nullptr || dst_size == 0) {
    return;
  }
  if (src == nullptr) {
    dst[0] = '\0';
    return;
  }
  std::snprintf(dst, dst_size, "%s", src);
}

class ScopedDlHandle {
 public:
  explicit ScopedDlHandle(void *handle) noexcept : handle_(handle) {}
  ScopedDlHandle(const ScopedDlHandle &) = delete;
  ScopedDlHandle &operator=(const ScopedDlHandle &) = delete;
  ScopedDlHandle(ScopedDlHandle &&) = delete;
  ScopedDlHandle &operator=(ScopedDlHandle &&) = delete;

  ~ScopedDlHandle() noexcept {
    if (handle_ != nullptr) {
      dlclose(handle_);
    }
  }

  void *get() const noexcept { return handle_; }

  void *release() noexcept {
    void *released = handle_;
    handle_ = nullptr;
    return released;
  }

 private:
  void *handle_ = nullptr;
};

class Cann17WeightNzV2Registry {
 public:
  static const Cann17WeightNzV2Registry &Instance() noexcept {
    static const Cann17WeightNzV2Registry instance;
    return instance;
  }

  Cann17WeightNzV2Registry(const Cann17WeightNzV2Registry &) = delete;
  Cann17WeightNzV2Registry &operator=(const Cann17WeightNzV2Registry &) = delete;
  Cann17WeightNzV2Registry(Cann17WeightNzV2Registry &&) = delete;
  Cann17WeightNzV2Registry &operator=(Cann17WeightNzV2Registry &&) = delete;

  bool available() const noexcept {
    return get_ws_fn_ != nullptr && exec_fn_ != nullptr;
  }

  Cann17GetWorkspaceSizeFn get_ws_fn() const noexcept { return get_ws_fn_; }
  Cann17ExecuteFn exec_fn() const noexcept { return exec_fn_; }
  const char *error() const noexcept { return err_; }
  const char *loaded_path() const noexcept { return loaded_path_; }

 private:
  static constexpr const char *kWsSymbol =
      "aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize";
  static constexpr const char *kExecSymbol =
      "aclnnGroupedMatmulSwigluQuantWeightNzV2";

  // Constructor is strictly noexcept and resident for the process lifetime:
  // loaded handles are never dlclose()'d so ACLGraph replay always sees valid
  // function pointers.
  Cann17WeightNzV2Registry() noexcept {
    const char *override_lib = std::getenv("VLLM_ASCEND_WEIGHT_NZ_V2_LIB");
    if (override_lib != nullptr && override_lib[0] != '\0') {
      LoadStrictOverride(override_lib);
      return;
    }

    const char *ascend_home = std::getenv("ASCEND_HOME_PATH");
    if (ascend_home != nullptr && ascend_home[0] != '\0') {
      char candidate[PATH_MAX]{};
      const int n = std::snprintf(candidate, sizeof(candidate),
                                  "%s/lib64/libopapi_transformer.so",
                                  ascend_home);
      if (n > 0 && static_cast<std::size_t>(n) < sizeof(candidate)) {
        if (TryLoadOfficialLibrary(candidate)) {
          return;
        }
      }
    }

    if (TryLoadOfficialLibrary("libopapi_transformer.so")) {
      return;
    }

    if (err_[0] == '\0') {
      CopyStringTrunc(
          err_, sizeof(err_),
          "Failed to load CANN 17-param aclnnGroupedMatmulSwigluQuantWeightNzV2 "
          "from libopapi_transformer.so");
    }
  }

  ~Cann17WeightNzV2Registry() noexcept = default;

  void LoadStrictOverride(const char *override_lib) noexcept {
    if (override_lib[0] != '/') {
      std::snprintf(err_, sizeof(err_),
                    "VLLM_ASCEND_WEIGHT_NZ_V2_LIB must be an absolute path "
                    "starting with '/': %s",
                    override_lib);
      return;
    }

    char expected_real[PATH_MAX]{};
    if (realpath(override_lib, expected_real) == nullptr) {
      std::snprintf(err_, sizeof(err_),
                    "realpath() failed for VLLM_ASCEND_WEIGHT_NZ_V2_LIB: %s",
                    override_lib);
      return;
    }

    ScopedDlHandle handle_guard(dlopen(expected_real, RTLD_NOW | RTLD_LOCAL));
    if (handle_guard.get() == nullptr) {
      const char *dl_err = dlerror();
      std::snprintf(err_, sizeof(err_),
                    "dlopen() failed for VLLM_ASCEND_WEIGHT_NZ_V2_LIB (%s): %s",
                    expected_real, dl_err ? dl_err : "unknown error");
      return;
    }

    void *ws_sym = dlsym(handle_guard.get(), kWsSymbol);
    void *exec_sym = dlsym(handle_guard.get(), kExecSymbol);
    if (ws_sym == nullptr || exec_sym == nullptr) {
      std::snprintf(err_, sizeof(err_),
                    "Missing CANN-17 symbol(s) in VLLM_ASCEND_WEIGHT_NZ_V2_LIB "
                    "(%s): ws=%s exec=%s",
                    expected_real, ws_sym ? "ok" : "null",
                    exec_sym ? "ok" : "null");
      return;
    }

    Dl_info ws_info{};
    Dl_info exec_info{};
    char ws_real[PATH_MAX]{};
    char exec_real[PATH_MAX]{};
    if (dladdr(ws_sym, &ws_info) == 0 || dladdr(exec_sym, &exec_info) == 0 ||
        ws_info.dli_fname == nullptr || exec_info.dli_fname == nullptr ||
        ws_info.dli_fbase == nullptr || exec_info.dli_fbase == nullptr ||
        ws_info.dli_fbase != exec_info.dli_fbase ||
        realpath(ws_info.dli_fname, ws_real) == nullptr ||
        realpath(exec_info.dli_fname, exec_real) == nullptr ||
        std::strcmp(ws_real, expected_real) != 0 ||
        std::strcmp(exec_real, expected_real) != 0) {
      std::snprintf(err_, sizeof(err_),
                    "dladdr() symbol ownership verification failed for "
                    "VLLM_ASCEND_WEIGHT_NZ_V2_LIB (%s)",
                    expected_real);
      return;
    }

    // Transfer ownership only after all checks succeed; accepted handle stays
    // resident for process lifetime (never dlclosed) for ACLGraph replay safety.
    handle_ = handle_guard.release();
    get_ws_fn_ = reinterpret_cast<Cann17GetWorkspaceSizeFn>(ws_sym);
    exec_fn_ = reinterpret_cast<Cann17ExecuteFn>(exec_sym);
    CopyStringTrunc(loaded_path_, sizeof(loaded_path_), expected_real);
    err_[0] = '\0';
  }

  bool TryLoadOfficialLibrary(const char *path) noexcept {
    ScopedDlHandle handle_guard(dlopen(path, RTLD_NOW | RTLD_LOCAL));
    if (handle_guard.get() == nullptr) {
      const char *dl_err = dlerror();
      std::snprintf(err_, sizeof(err_), "dlopen(%s) failed: %s", path,
                    dl_err ? dl_err : "unknown error");
      return false;
    }

    void *ws_sym = dlsym(handle_guard.get(), kWsSymbol);
    void *exec_sym = dlsym(handle_guard.get(), kExecSymbol);
    if (ws_sym == nullptr || exec_sym == nullptr) {
      std::snprintf(err_, sizeof(err_),
                    "Missing CANN-17 symbol(s) in %s: ws=%s exec=%s", path,
                    ws_sym ? "ok" : "null", exec_sym ? "ok" : "null");
      return false;
    }

    Dl_info ws_info{};
    Dl_info exec_info{};
    if (dladdr(ws_sym, &ws_info) == 0 || dladdr(exec_sym, &exec_info) == 0 ||
        ws_info.dli_fname == nullptr || exec_info.dli_fname == nullptr ||
        ws_info.dli_fbase == nullptr || exec_info.dli_fbase == nullptr) {
      std::snprintf(err_, sizeof(err_),
                    "dladdr() failed while resolving CANN-17 symbols from %s",
                    path);
      return false;
    }

    char ws_real[PATH_MAX]{};
    char exec_real[PATH_MAX]{};
    const bool ws_real_ok = realpath(ws_info.dli_fname, ws_real) != nullptr;
    const bool exec_real_ok =
        realpath(exec_info.dli_fname, exec_real) != nullptr;
    const char *ws_origin = ws_real_ok ? ws_real : ws_info.dli_fname;
    const char *exec_origin = exec_real_ok ? exec_real : exec_info.dli_fname;

    // Enforce dual-symbol same-origin check on default paths as well.
    if (ws_info.dli_fbase != exec_info.dli_fbase ||
        std::strcmp(ws_origin, exec_origin) != 0) {
      std::snprintf(err_, sizeof(err_),
                    "CANN-17 symbols resolved from mismatched shared objects "
                    "(ws=%s [%p], exec=%s [%p])",
                    ws_origin, ws_info.dli_fbase, exec_origin,
                    exec_info.dli_fbase);
      return false;
    }

    if (IsCustOpApiPath(ws_origin)) {
      std::snprintf(err_, sizeof(err_),
                    "Rejected CANN-17 symbol resolution from custom library "
                    "libcust_opapi.so (%s)",
                    ws_origin);
      return false;
    }

    if (!IsOfficialOpApiTransformerPath(ws_origin)) {
      std::snprintf(err_, sizeof(err_),
                    "Rejected CANN-17 symbol resolution from non-official "
                    "library (%s); expected libopapi_transformer.so",
                    ws_origin);
      return false;
    }

    // Transfer ownership only after all checks succeed; accepted handle stays
    // resident for process lifetime (never dlclosed) for ACLGraph replay safety.
    handle_ = handle_guard.release();
    get_ws_fn_ = reinterpret_cast<Cann17GetWorkspaceSizeFn>(ws_sym);
    exec_fn_ = reinterpret_cast<Cann17ExecuteFn>(exec_sym);
    CopyStringTrunc(loaded_path_, sizeof(loaded_path_), ws_origin);
    err_[0] = '\0';
    return true;
  }

  void *handle_ = nullptr;
  Cann17GetWorkspaceSizeFn get_ws_fn_ = nullptr;
  Cann17ExecuteFn exec_fn_ = nullptr;
  char loaded_path_[PATH_MAX]{};
  char err_[512]{};
};

// Front-load all immutable NZ weight, scale, and A8W4 MSD assist invariants
// directly on ATen/NPU storage descriptors before allocating any ACL tensors
// or initializing HugeMem.
inline void ValidateImmutableNzWeights(
    const at::Tensor &w0, const at::Tensor &ws0,
    const c10::optional<at::TensorList> &weight_assist_matrix, int64_t e,
    int64_t k, int64_t n) {
  TORCH_CHECK(e > 0 && k > 0 && n > 0,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann requires E > 0, "
              "K > 0, N > 0, got E=",
              e, ", K=", k, ", N=", n);
  TORCH_CHECK(k % 16 == 0 && n % 64 == 0,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann requires "
              "K % 16 == 0 and N % 64 == 0, got K=",
              k, ", N=", n);

  TORCH_CHECK(ws0.dim() == 2 && ws0.size(0) == e && ws0.size(1) == n,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects 2D "
              "weight_scale[0] [E, N]");
  TORCH_CHECK(ws0.scalar_type() == at::kLong ||
                  ws0.scalar_type() == at::ScalarType::UInt64,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects INT64 or "
              "UINT64 weight_scale[0], got ",
              ws0.scalar_type());

  TORCH_CHECK(w0.is_privateuseone(),
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects NPU "
              "weight[0]");
  TORCH_CHECK(w0.scalar_type() == at::kInt,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects INT32 "
              "packed weight[0], got ",
              w0.scalar_type());
  TORCH_CHECK(w0.dim() == 3 && w0.size(0) == e && w0.size(1) == k &&
                  w0.size(2) == n / 8,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects "
              "weight[0] view shape [E, K, N/8]");
  TORCH_CHECK(w0.storage_offset() == 0,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann requires "
              "weight[0].storage_offset() == 0");

  const auto &w_desc = NPUBridge::GetNpuStorageImplDesc(w0);
  TORCH_CHECK(w_desc.npu_format_ == ACL_FORMAT_FRACTAL_NZ,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann requires "
              "weight[0] NPU storage format ACL_FORMAT_FRACTAL_NZ");
  const auto &w_storage = w_desc.storage_sizes_;
  TORCH_CHECK(w_storage.size() == 5 && w_storage[0] == e &&
                  w_storage[1] == n / 64 && w_storage[2] == k / 16 &&
                  w_storage[3] == 16 &&
                  (w_storage[4] == 32 || w_storage[4] == 8),
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann requires "
              "weight[0] NZ storage shape [E, N/64, K/16, 16, 32 or 8]");
  const std::size_t required_w0_bytes =
      static_cast<std::size_t>(e) * static_cast<std::size_t>(k) *
      static_cast<std::size_t>(n / 8) * sizeof(int32_t);
  TORCH_CHECK(w0.storage().nbytes() >= required_w0_bytes,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann requires "
              "weight[0] physical storage >= [E, K, N/8] INT32 bytes");

  // Official CANN 17-param A8W4 MSD unconditionally requires a non-null
  // length-1 FP32 [E, N] weight_assist_matrix (CheckInputOutDimsA4W4orA8W4
  // rejects nullptr with ACLNN_ERR_PARAM_INVALID).
  TORCH_CHECK(weight_assist_matrix.has_value() &&
                  weight_assist_matrix.value().size() == 1,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann requires a "
              "length-1 weight_assist_matrix for A8W4 MSD");
  const at::Tensor &assist0 = weight_assist_matrix.value()[0];
  TORCH_CHECK(assist0.defined() && assist0.scalar_type() == at::kFloat,
              "weight_assist_matrix[0] must be a defined FP32 tensor");
  TORCH_CHECK(assist0.dim() == 2 && assist0.size(0) == e &&
                  assist0.size(1) == n,
              "weight_assist_matrix[0] must have shape [E, N]");
}

// Adjusts only the temporary ACL descriptors created for this call (zero
// device copy) before they are passed as const pointers into the 17-param API.
// All immutable ATen/NPU weight & scale invariants (DT_INT32,
// ACL_FORMAT_FRACTAL_NZ, offset 0, view [E, K, N/8], 5D physical NZ
// storage_sizes_ [E, N/64, K/16, 16, 32|8], and INT64/UINT64 scale [E, N])
// are front-loaded in ValidateImmutableNzWeights prior to HugeMem init and
// ACL descriptor allocation to keep this hot-path hook minimal.
template <typename ConvertedTuple>
inline void PrepareCann17WeightNzV2(ConvertedTuple &converted_params,
                                    int64_t e, int64_t k, int64_t n) {
  static_assert(
      std::tuple_size_v<std::decay_t<ConvertedTuple>> == 17,
      "CANN-17 aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize must "
      "receive strictly 17 arguments");

  aclTensorList *acl_weight_list = std::get<1>(converted_params);
  aclTensorList *acl_weight_scale_list = std::get<2>(converted_params);
  TORCH_CHECK(acl_weight_list != nullptr && acl_weight_list->Size() == 1,
              "acl weight list must be non-null with size 1");
  TORCH_CHECK(
      acl_weight_scale_list != nullptr && acl_weight_scale_list->Size() == 1,
      "acl weight_scale list must be non-null with size 1");

  aclTensor *acl_weight = const_cast<aclTensor *>((*acl_weight_list)[0]);
  aclTensor *acl_weight_scale =
      const_cast<aclTensor *>((*acl_weight_scale_list)[0]);
  TORCH_CHECK(acl_weight != nullptr && acl_weight_scale != nullptr,
              "acl weight[0] and weight_scale[0] must be non-null");

  acl_weight->SetStorageShape({e, n / 64, k / 16, 16, 8});
  acl_weight_scale->SetDataType(op::DataType::DT_UINT64);
}

}  // namespace detail

inline bool is_cann17_weight_nz_v2_available() {
  return detail::Cann17WeightNzV2Registry::Instance().available();
}

inline std::tuple<at::Tensor, at::Tensor>
grouped_matmul_swiglu_quant_weight_nz_v2_cann(
    const at::Tensor &x,
    const at::TensorList &weight,
    const at::TensorList &weight_scale,
    const c10::optional<at::TensorList> weight_assist_matrix,
    const c10::optional<at::Tensor> &bias,
    const at::Tensor &x_scale,
    const c10::optional<at::Tensor> &smooth_scale,
    const at::Tensor &group_list,
    c10::optional<int64_t> dequant_mode,
    c10::optional<int64_t> dequant_dtype,
    c10::optional<int64_t> quant_mode,
    c10::optional<int64_t> quant_dtype,
    int64_t group_list_type,
    c10::optional<at::IntArrayRef> tuning_config) {
  const auto &registry = detail::Cann17WeightNzV2Registry::Instance();
  TORCH_CHECK(registry.available(),
              "CANN 17-param aclnnGroupedMatmulSwigluQuantWeightNzV2 is "
              "unavailable: ",
              registry.error());

  int64_t dequant_mode_real = dequant_mode.value_or(0);
  int64_t dequant_dtype_real = dequant_dtype.value_or(0);
  int64_t quant_mode_real = quant_mode.value_or(0);
  int64_t quant_dtype_real = quant_dtype.value_or(0);
  int64_t group_list_type_real = group_list_type;

  TORCH_CHECK(dequant_mode_real == 0,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann requires "
              "dequant_mode == 0, got ",
              dequant_mode_real);
  TORCH_CHECK(quant_mode_real == 0,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann requires "
              "quant_mode == 0, got ",
              quant_mode_real);
  TORCH_CHECK(quant_dtype_real == 0 ||
                  quant_dtype_real == static_cast<int64_t>(ACL_INT8),
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann requires "
              "quant_dtype == 0 or ACL_INT8, got ",
              quant_dtype_real);
  TORCH_CHECK(group_list_type_real == 1,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann requires "
              "group_list_type == 1, got ",
              group_list_type_real);

  TORCH_CHECK(x.dim() == 2,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects 2D x "
              "[M, K], got dim=",
              x.dim());
  TORCH_CHECK(x.scalar_type() == at::kChar,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects INT8 x, "
              "got ",
              x.scalar_type());

  const int64_t m = x.size(0);
  const int64_t k = x.size(1);

  TORCH_CHECK(x_scale.dim() == 1 && x_scale.size(0) == m,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects 1D "
              "x_scale [M]");
  TORCH_CHECK(x_scale.scalar_type() == at::kFloat,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects FP32 "
              "x_scale, got ",
              x_scale.scalar_type());

  TORCH_CHECK(group_list.dim() == 1,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects 1D "
              "group_list [E], got dim=",
              group_list.dim());
  TORCH_CHECK(group_list.scalar_type() == at::kLong,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects INT64 "
              "group_list, got ",
              group_list.scalar_type());
  const int64_t e = group_list.size(0);

  TORCH_CHECK(weight.size() == 1,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects length-1 "
              "weight list, got ",
              weight.size());
  TORCH_CHECK(weight_scale.size() == 1,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects length-1 "
              "weight_scale list, got ",
              weight_scale.size());

  const at::Tensor &w0 = weight[0];
  const at::Tensor &ws0 = weight_scale[0];
  TORCH_CHECK(ws0.dim() == 2,
              "grouped_matmul_swiglu_quant_weight_nz_v2_cann expects 2D "
              "weight_scale[0] [E, N], got dim=",
              ws0.dim());
  const int64_t n = ws0.size(1);

  detail::ValidateImmutableNzWeights(w0, ws0, weight_assist_matrix, e, k, n);

  c10::optional<at::TensorList> weight_assist_opt = weight_assist_matrix;
  at::Tensor bias_real = bias.value_or(at::Tensor());
  at::Tensor smooth_scale_real = smooth_scale.value_or(at::Tensor());

  c10::optional<at::IntArrayRef> tuning_config_opt = c10::nullopt;
  if (tuning_config.has_value() && !tuning_config.value().empty()) {
    tuning_config_opt = tuning_config;
  }

  at::Tensor output = at::empty({m, n / 2}, x.options().dtype(at::kChar));
  at::Tensor output_scale = at::empty({m}, x.options().dtype(at::kFloat));

  if (m == 0) {
    return std::tuple<at::Tensor, at::Tensor>(output, output_scale);
  }

  auto ws_fn = registry.get_ws_fn();
  auto exec_fn = registry.exec_fn();
  static_assert(
      std::is_same_v<decltype(ws_fn), detail::Cann17GetWorkspaceSizeFn>,
      "ws_fn must have the exact const-correct 17-param CANN signature");
  static_assert(
      std::is_same_v<decltype(exec_fn), detail::Cann17ExecuteFn>,
      "exec_fn must have the exact 4-param CANN Execute signature");
  static_assert(
      std::is_same_v<
          decltype(ws_fn),
          aclnnStatus (*)(
              const aclTensor *, const aclTensorList *, const aclTensorList *,
              const aclTensorList *, const aclTensor *, const aclTensor *,
              const aclTensor *, const aclTensor *, int64_t, int64_t, int64_t,
              int64_t, const aclIntArray *, aclTensor *, aclTensor *,
              uint64_t *, aclOpExecutor **)>,
      "ws_fn must preserve const on params 1-8 and 13");
  static_assert(
      std::is_same_v<
          decltype(exec_fn),
          aclnnStatus (*)(void *, uint64_t, aclOpExecutor *, aclrtStream)>,
      "exec_fn must match the 4-param CANN Execute ABI");

  auto prepare_descriptors = [e, k, n](auto &converted_params) {
    detail::PrepareCann17WeightNzV2(converted_params, e, k, n);
  };

  EXEC_NPU_CMD_WITH_API("aclnnGroupedMatmulSwigluQuantWeightNzV2", ws_fn,
                        exec_fn, prepare_descriptors, x, weight, weight_scale,
                        weight_assist_opt, bias_real, x_scale,
                        smooth_scale_real, group_list, dequant_mode_real,
                        dequant_dtype_real, quant_mode_real,
                        group_list_type_real, tuning_config_opt, output,
                        output_scale);

  return std::tuple<at::Tensor, at::Tensor>(output, output_scale);
}

}  // namespace vllm_ascend

#endif
