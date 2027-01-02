// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <memory>
#include <vector>
namespace remote_store { class Mapping; }
namespace remote_du {
// BIND 时预解析。worker 只读连续指针表，不做 RPC、目录查询或动态分配。
struct PageSource {
    uint64_t store=0;
    uint32_t layers=0, rows=0, capacity=0;
    std::shared_ptr<void> lifetime;
    std::shared_ptr<remote_store::Mapping> mapping; // Refresh 共享 VA，lease 仍由各快照独立持有。
    std::vector<uint64_t> handles, versions;
    std::vector<uint32_t> boundTokens;
    std::vector<const uint8_t*> bases; // [layer][stable row][ceil(C/128)]
    std::vector<uint64_t> offsets; // 与 bases 同形，用于静止点校验旧页不可变
};
}
