#pragma once
#include <limits>
namespace vllm_ascend {
inline void check_a3_float(const at::Tensor& x){TORCH_CHECK(x.scalar_type()==at::kFloat && x.dim()<=8 && x.is_contiguous(),"requires contiguous FP32 rank<=8");}

at::Tensor custom_a3_real_div(const at::Tensor& x,const at::Tensor& y){check_a3_float(x);check_a3_float(y);TORCH_CHECK(x.is_privateuseone() && x.device()==y.device() && x.dim()==3 && x.size(2)>0 && x.size(2)<=4096 && y.dim()==3 && y.size(0)==1 && y.size(1)==x.size(1) && y.size(2)==1,"expected [T,H,D]/[1,H,1]");auto out=at::empty_like(x);if(out.numel()){EXEC_NPU_CMD(aclnnCustomA3RealDiv,x,y,out);}return out;}
at::Tensor custom_a3_real_div_meta(const at::Tensor& x,const at::Tensor& y){check_a3_float(x);check_a3_float(y);TORCH_CHECK(x.dim()==3 && y.dim()==3 && y.size(0)==1 && y.size(1)==x.size(1) && y.size(2)==1,"expected [T,H,D]/[1,H,1]");return at::empty_symint(x.sym_sizes(),x.options().device(c10::kMeta));}
at::Tensor custom_a3_round(const at::Tensor& x){check_a3_float(x);TORCH_CHECK(x.is_privateuseone(),"NPU required");auto out=at::empty_like(x);if(out.numel()){EXEC_NPU_CMD(aclnnCustomA3Round,x,out);}return out;}
at::Tensor custom_a3_round_meta(const at::Tensor& x){check_a3_float(x);return at::empty_symint(x.sym_sizes(),x.options().device(c10::kMeta));}
inline void check_a3_clip(const at::Tensor& x){TORCH_CHECK(x.is_contiguous() && x.dim()<=8 && (x.scalar_type()==at::kFloat || x.scalar_type()==at::kInt || x.scalar_type()==at::kLong),"clip requires contiguous FP32/INT32/INT64 rank<=8");}
at::Tensor custom_a3_clip(const at::Tensor& x,double lower,double upper,int64_t lower_i,int64_t upper_i){check_a3_clip(x);TORCH_CHECK(x.is_privateuseone(),"NPU required");auto out=at::empty_like(x);if(out.numel()){EXEC_NPU_CMD(aclnnCustomA3Clip,x,lower,upper,lower_i,upper_i,out);}return out;}
at::Tensor custom_a3_clip_meta(const at::Tensor& x,double lower,double upper,int64_t lower_i,int64_t upper_i){check_a3_clip(x);return at::empty_symint(x.sym_sizes(),x.options().device(c10::kMeta));}
inline void check_a3_transpose(const at::Tensor& x){check_a3_float(x);TORCH_CHECK(x.dim()==2 && x.size(1)==16,"transpose requires [T,16]");}
at::Tensor custom_a3_transpose(const at::Tensor& x){check_a3_transpose(x);TORCH_CHECK(x.is_privateuseone(),"NPU required");auto out=at::empty({x.size(1),x.size(0)},x.options());if(out.numel()){EXEC_NPU_CMD(aclnnCustomA3Transpose,x,out);}return out;}
at::Tensor custom_a3_transpose_meta(const at::Tensor& x){check_a3_transpose(x);return at::empty_symint({x.sym_size(1),x.sym_size(0)},x.options().device(c10::kMeta));}
}
