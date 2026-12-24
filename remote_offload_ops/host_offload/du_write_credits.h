// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
namespace remote_du {
// 中间CQE只回收SQ额度，不回收source、不确认NPU消费；预留32项给PUT和两context尾部。
class WriteCredits {
public:
    static constexpr uint64_t kCookie=1ULL<<62;
    explicit WriteCredits(uint32_t depth,uint32_t cqDepth=512)
        :limit_(depth>32 ? depth-32:0),cqLimit_(cqDepth>32 ? cqDepth-32:0) {
        if(limit_<64 || limit_>480 || !cqLimit_ || cqLimit_>480)
            throw std::invalid_argument("resident WRITE requires SQ depth 96..512 and CQ depth 33..512");
    }
    // 非signaled WR不占成功CQE；不能把128深CQ误当成128深SQ逐WR限流。
    bool Fits(uint32_t n) const { return n && n<=limit_-outstanding_ && cqPending_<cqLimit_; }
    bool pending() const { return outstanding_!=0; }
    static bool Owns(uint64_t cookie) { return (cookie&kCookie)!=0; }
    uint64_t Post(uint32_t n) {
        if(!Fits(n) || serial_==kCookie-1) throw std::logic_error("resident WRITE credit exhausted");
        const auto cookie=kCookie|++serial_;
        auto& entry=entries_[serial_%entries_.size()];
        if(entry.cookie) throw std::logic_error("resident WRITE credit ring collision");
        entry={cookie,n}; outstanding_+=n; ++cqPending_; return cookie;
    }
    void Complete(uint64_t cookie) {
        auto& entry=entries_[(cookie&~kCookie)%entries_.size()];
        if(!Owns(cookie) || entry.cookie!=cookie) throw std::runtime_error("unexpected resident WRITE credit CQE");
        outstanding_-=entry.count; --cqPending_; entry={};
    }
private:
    struct Entry { uint64_t cookie=0; uint32_t count=0; };
    std::array<Entry,512> entries_{};
    uint32_t limit_,cqLimit_,outstanding_=0,cqPending_=0;
    uint64_t serial_=0;
};
}
