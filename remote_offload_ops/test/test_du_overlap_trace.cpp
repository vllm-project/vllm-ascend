#include "../host_offload/du_overlap_trace.h"
#include <cassert>
int main(int argc,char** argv) {
    assert(argc==2);
    {
        remote_du::OverlapTrace trace(argv[1]);
        trace.Observe(0,1,0,0); trace.Observe(0,1,0,0);
        trace.Accept(0,0);
        trace.Observe(1,2,0,1); trace.Accept(1,1);
        trace.Cqe(0); // payload CQE 不得记录为 completion。
        trace.CompletionPosted(1); trace.Cqe(1); trace.Cqe(1);
        trace.CompletionPosted(0); trace.Cqe(0);
        trace.Traffic(0,16,1600,1600*656,65536,8,3);
        trace.Traffic(1,4,400,400*656,16384,8,3);
        struct Timing {
            uint64_t classifyNs(uint32_t context,uint32_t i) const { return 1000*(context+1+i); }
        } timing;
        trace.Classify(0,2,timing); trace.Classify(1,2,timing);
        trace.Observe(0,9,0,0); trace.Accept(0,0); trace.Cqe(0);
        trace.Observe(1,10,0,1); trace.Accept(1,1); trace.Cqe(1);
        trace.CompletionPosted(0); trace.CompletionPosted(1);
        trace.Traffic(0,16,0,0,512,8,2);
        trace.Traffic(1,4,0,0,512,8,2);
        trace.Cqe(1); trace.Cqe(0);
        trace.Dump();
    }
    {
        remote_du::OverlapTrace trace(argv[1]); // 新连接同 generation，不能跨连接配对。
        trace.Observe(0,1,0,0); trace.Accept(0,0);
        trace.Observe(1,2,0,1); // 尚未进入上下文。
        trace.Dump();
    }
}
