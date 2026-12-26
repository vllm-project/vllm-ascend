// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../aiv_urma/remote_du_protocol.h"
#include <cstring>
#include <stdexcept>
#include <vector>
namespace component_bench {
// 构造合法MTP3冻结metadata：每条miss被四query引用，query0唯一安装。
// records由测试按真实PageSource填写；不替代生产DU/地址解析算法。
inline void FinishSnapshot(std::vector<uint8_t>& snapshot,const std::vector<uint32_t>& counts) {
    using namespace remote_du;
    if(counts.empty() || counts.size()>16) throw std::invalid_argument("snapshot requires 1..16 rows");
    auto* offsets=reinterpret_cast<uint32_t*>(snapshot.data()+kOffsetsOffset);
    auto* queries=reinterpret_cast<uint32_t*>(snapshot.data()+kPlanOffsetsOffset);
    offsets[0]=0;
    uint32_t routes=0;
    for(size_t b=0;b<counts.size();++b) {
        if(counts[b]>2048) throw std::invalid_argument("shared-query fixture miss exceeds per-query TopK");
        offsets[b+1]=offsets[b]+counts[b]; queries[b*5]=routes;
        for(uint32_t q=0;q<4;++q) { routes+=counts[b]; queries[b*5+q+1]=routes; }
    }
    Response header{}; header.version=kVersion; header.missCount=offsets[counts.size()];
    header.routeCount=routes; header.reserved[0]=header.missCount;
    header.routesOffset=Align64(kRecordsOffset+uint64_t(header.missCount)*sizeof(Install));
    header.metadataBytes=Align64(header.routesOffset+uint64_t(routes)*4);
    if(header.metadataBytes>snapshot.size()) throw std::invalid_argument("snapshot metadata exceeds reserved prefix");
    auto* packed=reinterpret_cast<uint32_t*>(snapshot.data()+header.routesOffset);
    for(size_t b=0;b<counts.size();++b) for(uint32_t q=0;q<4;++q) for(uint32_t k=0;k<counts[b];++k)
        *packed++=k|(q==0 ? kInstallBit:0);
    std::memcpy(snapshot.data(),&header,sizeof(header));
}
}
