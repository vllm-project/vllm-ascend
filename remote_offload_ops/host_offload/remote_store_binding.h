// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "remote_store_control.h"
#include "remote_du_pages.h"
namespace remote_store {
// 启动预留：只映射VA、预分配目录；不CREATE请求、不触页KV、不生成fixture。
std::shared_ptr<remote_du::PageSource> ReservePages(const std::string& endpoint,uint64_t store,
    uint32_t layers,uint32_t capacity,uint32_t rows,bool writable=false,std::shared_ptr<Store> local={});
// 所有行一次性冷绑定；返回值持有映射与 lease，必须活到 worker/DMA 全部排空之后。
// previous 仅在同一 Session 的静止点 Refresh 传入：复用映射，不复用旧版本 lease。
std::shared_ptr<remote_du::PageSource> BindPages(const std::string& endpoint,uint64_t store,
    uint32_t layers,uint32_t capacity,const std::vector<Handle>& handles,const std::vector<uint64_t>& versions,
    std::shared_ptr<const remote_du::PageSource> previous={},std::shared_ptr<Store> local={});
}
