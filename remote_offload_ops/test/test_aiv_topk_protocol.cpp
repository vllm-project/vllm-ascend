// 纯 CPU 协议测试：不依赖 Torch/CANN/URMA runtime。
#include "../aiv_urma/raw_topk_protocol.h"
#include <cassert>
#include <iostream>
#include <limits>
#include <vector>

int main()
{
    using namespace topk_probe;
    static_assert(kRawUbCommandSlotBytes == 0x82000);
    static_assert(kRawUbCommandCommitOffset == 0x81ff8);
    RawUbPeerDescriptor peer{};
    peer.magic = kRawUbPeerMagic;
    peer.version = kRawUbPeerVersion;
    peer.segmentBytes = 48;
    peer.transportMode = 1; // Pool 发送 URMA_TM_RM，不是封装内部的 0。
    assert(ValidPoolPeer(peer));
    for (uint32_t mode : {0, 2, 4}) {
        peer.transportMode = mode;
        assert(!ValidPoolPeer(peer));
    }
    peer.transportMode = 1;
    peer.segmentBytes = sizeof(peer.segment) + 1;
    assert(!ValidPoolPeer(peer));
    peer.segmentBytes = 0;
    assert(!ValidPoolPeer(peer));
    peer.segmentBytes = 48;
    ++peer.version;
    assert(!ValidPoolPeer(peer));
    peer.version = kRawUbPeerVersion;
    peer.magic = 0;
    assert(!ValidPoolPeer(peer));
    for (uint32_t batch : {1, 4, 16}) {
        for (uint64_t round = 0; round < 3; ++round) {
            for (uint32_t slot = 0; slot < 8; ++slot) {
                Request h{round * 8 + slot + 1, batch * 4 * 2048 * 4, kMode,
                    round, 0, slot * batch, batch, 4, 2048, 131072, 41 + round, 0};
                std::vector<int32_t> tokens(h.payloadBytes / 4);
                for (uint32_t i = 0; i < tokens.size(); ++i)
                    tokens[i] = Pattern(h, i / 8192, i / 2048 % 4, i % 2048);
                auto check = [&](uint32_t status) {
                    auto r = Validate(h, tokens.data(), h.generation, slot, true);
                    assert(r.status == status && r.generation == h.generation);
                    assert(r.echoedBytes == h.payloadBytes);
                };
                check(OK);
                const auto first = tokens[0];
                tokens[0] = -1; check(OUT_OF_RANGE);
                assert(Validate(h, tokens.data(), h.generation, slot, false).status == OK);
                tokens[0] = tokens[1]; check(NOT_SORTED);
                tokens[0] = first + 1; check(PATTERN_MISMATCH);
                tokens[0] = first;
                h.payloadBytes += 4;
                assert(Validate(h, nullptr, h.generation, slot, true).status == BAD_HEADER);
                h.payloadBytes -= 4;
                assert(!ValidHeader(h, h.generation + 8, slot));
                assert(!ValidHeader(h, h.generation, (slot + 1) % 8));
                h.reserved = 1;
                assert(Validate(h, nullptr, h.generation, slot, false).status == BAD_HEADER);
            }
        }
    }
    std::cout << "AIV_TOPK_PROTOCOL_OK\n";
}
