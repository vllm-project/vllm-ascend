#include <acl/acl.h>
#include <aclnnop/aclnn_dynamic_mx_quant.h>
#include <cstdint>
extern "C" int project(void* x,void* y,void* sf,int m,int k,void* stream,void* ws,uint64_t cap) {
    if(!x||!y||!sf||m<=0||k%64||k<=0) return -1;
    int64_t dims[]={m,k}, strides[]={k,1}, sd[]={m,k/64,2}, ss[]={k/32,2,1};
    auto a=aclCreateTensor(dims,2,ACL_BF16,strides,0,ACL_FORMAT_ND,dims,2,x);
    auto b=aclCreateTensor(dims,2,ACL_FLOAT8_E4M3FN,strides,0,ACL_FORMAT_ND,dims,2,y);
    auto c=aclCreateTensor(sd,3,ACL_FLOAT8_E8M0,ss,0,ACL_FORMAT_ND,sd,3,sf);
    uint64_t size=0;aclOpExecutor* executor=nullptr;
    char mode[]="rint";
    int rc=aclnnDynamicMxQuantGetWorkspaceSize(a,-1,mode,36,32,0,b,c,&size,&executor);
    if(!rc) rc=size>cap?-2:aclnnDynamicMxQuant(ws,size,executor,stream);
    aclDestroyTensor(a);aclDestroyTensor(b);aclDestroyTensor(c);
    return rc;
}

#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" int queued(void* x,void* y,void* sf,int m,int k,void* stream,void* ws,uint64_t cap) {
 try {
  at_npu::native::OpCommand::RunOpApiV2("MXQuantIntoBuffer",[=](){
    return project(x,y,sf,m,k,stream,ws,cap);
  });
  return 0;
 }catch(...){return -3;}
}
