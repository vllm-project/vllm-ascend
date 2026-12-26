// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../aiv_urma/remote_du_protocol.h"
#include <cstring>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace remote_du {
inline uint64_t ResidentLayoutBytes(const Init& init) {
    return uint64_t(init.requests)*((uint64_t(init.slots)+init.tailTokens+127)/128)*sizeof(int32_t);
}
// 冷路径绑定稳定row的真实物理页，包含tail用于排除重叠，但WRITE只能访问resident前缀。
// 不更改分配器，不假定相邻逻辑页物理连续；已绑定row不允许换页或复用。
class ResidentBlocks {
public:
    struct Range { uint32_t block,offset; };
    explicit ResidentBlocks(const Init& init)
        :rows_(init.requests),slots_(init.slots),pages_((init.slots+init.tailTokens+127)/128),
         blocks_(uint64_t(rows_)*pages_,-1) {}
    void Bind(const uint8_t* data,size_t bytes) {
        if(bytes!=blocks_.size()*sizeof(int32_t)) throw std::invalid_argument("resident block layout size mismatch");
        std::vector<int32_t> next(blocks_.size()); std::memcpy(next.data(),data,bytes);
        std::set<int32_t> used;
        for(uint32_t r=0;r<rows_;++r) {
            const bool empty=next[r*pages_]<0;
            for(uint32_t p=0;p<pages_;++p) {
                const auto i=r*pages_+p;
                const auto value=next[i];
                if(value< -1 || (value<0)!=empty || (value>=0 && !used.insert(value).second))
                    throw std::invalid_argument("resident/tail pages overlap or row is partially bound");
                if(blocks_[i]>=0 && blocks_[i]!=value)
                    throw std::invalid_argument("resident row remap/reuse is unsupported; drain and reconnect");
            }
        }
        blocks_=std::move(next);
    }
    Range Resolve(uint32_t row,uint32_t slot,uint32_t tokens) const {
        if(row>=rows_ || slot>=slots_ || !tokens || tokens>128-slot%128 || tokens>slots_-slot)
            throw std::invalid_argument("resident WRITE exceeds row/block budget");
        const auto block=blocks_[row*pages_+slot/128];
        if(block<0) throw std::invalid_argument("resident WRITE row is not bound");
        return {uint32_t(block),slot%128};
    }
    const std::vector<int32_t>& blocks() const { return blocks_; }
private:
    uint32_t rows_,slots_,pages_;
    std::vector<int32_t> blocks_;
};
} // namespace remote_du
