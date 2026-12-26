// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under the Apache License, Version 2.0.
// TODO(gmm1-cann17): Remove this adapter and its dynamic loader once CANN and
// torch_npu provide native 17-parameter aclnnGroupedMatmulSwigluQuantWeightNzV2
// integration with NZ storage-shape and UINT64 weight_scale support upstream.
#ifndef GROUPED_MATMUL_SWIGLU_QUANT_WEIGHT_NZ_V2_CANN_TORCH_ADPT_H
#define GROUPED_MATMUL_SWIGLU_QUANT_WEIGHT_NZ_V2_CANN_TORCH_ADPT_H

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <exception>
#include <string>
#include <tuple>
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
    const aclIntArray *, aclTensor *, aclTensor *, uint64_t *, aclOpExecutor **);
using Cann17ExecuteFn = aclnnStatus (*)(void *, uint64_t, aclOpExecutor *, aclrtStream);

struct ScopedDlHandle {
  void *handle = nullptr;
  explicit ScopedDlHandle(void *h) noexcept : handle(h) {}
  ScopedDlHandle(const ScopedDlHandle &) = delete;
  ScopedDlHandle &operator=(const ScopedDlHandle &) = delete;
  ~ScopedDlHandle() noexcept { if (handle) dlclose(handle); }
  void *release() noexcept { void *h = handle; handle = nullptr; return h; }
};

class Cann17WeightNzV2Registry {
 public:
  static const Cann17WeightNzV2Registry &Instance() noexcept {
    static const Cann17WeightNzV2Registry instance;
    return instance;
  }
  bool available() const noexcept { return get_ws_fn_ && exec_fn_; }
  Cann17GetWorkspaceSizeFn get_ws_fn() const noexcept { return get_ws_fn_; }
  Cann17ExecuteFn exec_fn() const noexcept { return exec_fn_; }
  const char *error() const noexcept { return err_.c_str(); }

 private:
  Cann17WeightNzV2Registry() noexcept {
    try {
      if (const char *ov = std::getenv("VLLM_ASCEND_WEIGHT_NZ_V2_LIB"); ov && ov[0]) { TryLoadLibrary(ov, true); return; }
      if (const char *home = std::getenv("ASCEND_HOME_PATH");
          home && home[0] && TryLoadLibrary(std::string(home) + "/lib64/libopapi_transformer.so", false)) return;
      TryLoadLibrary("libopapi_transformer.so", false);
    } catch (const std::exception &e) { err_ = e.what(); } catch (...) { err_ = "Registry init failed"; }
  }

  static std::string RealPath(const char *p) {
    char buf[PATH_MAX]{};
    return (p && realpath(p, buf)) ? buf : "";
  }

  bool TryLoadLibrary(const std::string &path, bool strict_override) {
    std::string target = path;
    if (strict_override && (path.empty() || path[0] != '/' || (target = RealPath(path.c_str())).empty())) {
      err_ = "Invalid VLLM_ASCEND_WEIGHT_NZ_V2_LIB path: " + path;
      return false;
    }
    ScopedDlHandle guard(dlopen(target.c_str(), RTLD_NOW | RTLD_LOCAL));
    if (!guard.handle) {
      const char *e = dlerror();
      err_ = "dlopen(" + target + ") failed: " + (e ? e : "unknown");
      return false;
    }
    void *ws_sym = dlsym(guard.handle, "aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize");
    void *exec_sym = dlsym(guard.handle, "aclnnGroupedMatmulSwigluQuantWeightNzV2");
    Dl_info wi{}, ei{};
    if (!ws_sym || !exec_sym || !dladdr(ws_sym, &wi) || !dladdr(exec_sym, &ei) ||
        !wi.dli_fname || !ei.dli_fname || !wi.dli_fbase || wi.dli_fbase != ei.dli_fbase) {
      err_ = "Symbol resolution/dladdr check failed for " + target;
      return false;
    }
    std::string wr = RealPath(wi.dli_fname), er = RealPath(ei.dli_fname);
    std::string org = wr.empty() ? wi.dli_fname : wr, eorg = er.empty() ? ei.dli_fname : er;
    if (org != eorg || (strict_override && wr != target)) {
      err_ = "dladdr() symbol ownership mismatch for " + target;
      return false;
    }
    if (!strict_override) {
      auto pos = org.rfind('/');
      std::string base = (pos == std::string::npos) ? org : org.substr(pos + 1);
      bool official = (base == "libopapi_transformer.so") ||
                      (base.rfind("libopapi_transformer.so.", 0) == 0 && base.size() > 24);
      if (base == "libcust_opapi.so" || !official) {
        err_ = "Rejected non-official CANN-17 library: " + org;
        return false;
      }
    }
    // Keep accepted handle resident for process lifetime (ACLGraph replay).
    handle_ = guard.release();
    get_ws_fn_ = reinterpret_cast<Cann17GetWorkspaceSizeFn>(ws_sym);
    exec_fn_ = reinterpret_cast<Cann17ExecuteFn>(exec_sym);
    err_.clear();
    return true;
  }

  void *handle_ = nullptr;
  Cann17GetWorkspaceSizeFn get_ws_fn_ = nullptr;
  Cann17ExecuteFn exec_fn_ = nullptr;
  std::string err_;
};

template <typename Tuple>
inline void PrepareCann17WeightNzV2(Tuple &p, int64_t e, int64_t k, int64_t n) {
  auto *wl = std::get<1>(p), *wsl = std::get<2>(p);
  TORCH_CHECK(wl && wl->Size() == 1 && wsl && wsl->Size() == 1,
              "acl weight/weight_scale lists must be non-null of size 1");
  auto *aw = const_cast<aclTensor *>((*wl)[0]), *aws = const_cast<aclTensor *>((*wsl)[0]);
  TORCH_CHECK(aw && aws, "acl weight[0] and weight_scale[0] must be non-null");
  aw->SetStorageShape({e, n / 64, k / 16, 16, 8});
  aws->SetDataType(op::DataType::DT_UINT64);
}
}  // namespace detail

inline bool is_cann17_weight_nz_v2_available() {
  return detail::Cann17WeightNzV2Registry::Instance().available();
}

inline std::tuple<at::Tensor, at::Tensor>
grouped_matmul_swiglu_quant_weight_nz_v2_cann(
    const at::Tensor &x, const at::TensorList &weight, const at::TensorList &weight_scale,
    const c10::optional<at::TensorList> weight_assist_matrix, const c10::optional<at::Tensor> &bias,
    const at::Tensor &x_scale, const c10::optional<at::Tensor> &smooth_scale,
    const at::Tensor &group_list, c10::optional<int64_t> dequant_mode,
    c10::optional<int64_t> dequant_dtype, c10::optional<int64_t> quant_mode,
    c10::optional<int64_t> quant_dtype, int64_t group_list_type,
    c10::optional<at::IntArrayRef> tuning_config) {
  const auto &reg = detail::Cann17WeightNzV2Registry::Instance();
  TORCH_CHECK(reg.available(), "CANN-17 WeightNzV2 unavailable: ", reg.error());
  int64_t dq_mode = dequant_mode.value_or(0), dq_dt = dequant_dtype.value_or(0);
  int64_t q_mode = quant_mode.value_or(0), q_dt = quant_dtype.value_or(0);
  TORCH_CHECK(dq_mode == 0 && q_mode == 0 && group_list_type == 1 &&
                  (q_dt == 0 || q_dt == static_cast<int64_t>(ACL_INT8)),
              "Invalid mode/dtype/group_list_type for CANN-17 WeightNzV2");
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kChar && x_scale.dim() == 1 &&
                  x_scale.size(0) == x.size(0) && x_scale.scalar_type() == at::kFloat &&
                  group_list.dim() == 1 && group_list.scalar_type() == at::kLong &&
                  weight.size() == 1 && weight_scale.size() == 1,
              "Invalid x, x_scale, group_list, or weight/scale list inputs");
  const int64_t m = x.size(0), k = x.size(1), e = group_list.size(0);
  const at::Tensor &w0 = weight[0], &ws0 = weight_scale[0];
  TORCH_CHECK(ws0.dim() == 2 && ws0.size(0) == e &&
                  (ws0.scalar_type() == at::kLong || ws0.scalar_type() == at::ScalarType::UInt64),
              "weight_scale[0] must be 2D INT64/UINT64 [E, N]");
  const int64_t n = ws0.size(1);
  const auto &wd = NPUBridge::GetNpuStorageImplDesc(w0);
  const auto &wsz = wd.storage_sizes_;
  TORCH_CHECK(e > 0 && k > 0 && n > 0 && k % 16 == 0 && n % 64 == 0 &&
                  w0.is_privateuseone() && w0.scalar_type() == at::kInt && w0.dim() == 3 &&
                  w0.size(0) == e && w0.size(1) == k && w0.size(2) == n / 8 &&
                  w0.storage_offset() == 0 && wd.npu_format_ == ACL_FORMAT_FRACTAL_NZ &&
                  wsz.size() == 5 && wsz[0] == e && wsz[1] == n / 64 && wsz[2] == k / 16 &&
                  wsz[3] == 16 && (wsz[4] == 32 || wsz[4] == 8),
              "weight[0] must be INT32 FRACTAL_NZ [E, K, N/8] with 5D NZ storage [E, N/64, K/16, 16, 32|8]");
  TORCH_CHECK(weight_assist_matrix.has_value() && weight_assist_matrix.value().size() == 1 &&
                  weight_assist_matrix.value()[0].defined() &&
                  weight_assist_matrix.value()[0].scalar_type() == at::kFloat &&
                  weight_assist_matrix.value()[0].dim() == 2 &&
                  weight_assist_matrix.value()[0].size(0) == e &&
                  weight_assist_matrix.value()[0].size(1) == n,
              "weight_assist_matrix must be length-1 FP32 [E, N] for A8W4 MSD");

  at::Tensor output = at::empty({m, n / 2}, x.options().dtype(at::kChar));
  at::Tensor output_scale = at::empty({m}, x.options().dtype(at::kFloat));
  if (m == 0) return std::tuple<at::Tensor, at::Tensor>(output, output_scale);
  c10::optional<at::TensorList> assist_opt = weight_assist_matrix;
  at::Tensor bias_real = bias.value_or(at::Tensor()), smooth_real = smooth_scale.value_or(at::Tensor());
  c10::optional<at::IntArrayRef> tuning_opt =
      (tuning_config.has_value() && !tuning_config.value().empty()) ? tuning_config : c10::nullopt;
  auto prepare = [e, k, n](auto &p) { detail::PrepareCann17WeightNzV2(p, e, k, n); };
  EXEC_NPU_CMD_WITH_API("aclnnGroupedMatmulSwigluQuantWeightNzV2", reg.get_ws_fn(),
                        reg.exec_fn(), prepare, x, weight, weight_scale, assist_opt,
                        bias_real, x_scale, smooth_real, group_list, dq_mode, dq_dt,
                        q_mode, group_list_type, tuning_opt, output, output_scale);
  return std::tuple<at::Tensor, at::Tensor>(output, output_scale);
}

}  // namespace vllm_ascend
#endif
