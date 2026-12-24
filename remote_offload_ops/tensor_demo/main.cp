// SPDX-License-Identifier: Apache-2.0
// Contiguous tensor byte storage: NPU -> ASU DRAM -> NPU, no UCM.
#include <acl/acl.h>
#include <arpa/inet.h>
#include "hixl/hixl.h"
#include "nlohmann/json.hpp"
#include <chrono>
#include <iomanip>
#include <sstream>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <memory>
#include <thread>
#include <vector>

namespace {
std::string EidHex(const std::string& address) {
    uint8_t eid[16]{};
    if (inet_pton(AF_INET6, address.c_str(), eid) != 1) throw std::runtime_error("invalid IPv6 EID");
    std::ostringstream out;
    for (auto byte : eid) out << std::hex << std::setfill('0') << std::setw(2) << unsigned(byte);
    return out.str();
}

void Check(int ret, const char* op) {
    if (ret != 0) throw std::runtime_error(std::string(op) + " ret=" + std::to_string(ret));
}
uint64_t Number(const std::string& s, uint64_t max) {
    if (s.empty() || s[0] == '-') throw std::runtime_error("invalid number: " + s);
    size_t used = 0;
    const auto n = std::stoull(s, &used, 0);
    if (used != s.size() || n > max) throw std::runtime_error("number out of range: " + s);
    return n;
}
struct Options {
    int device = -1;
    std::string localEid, remoteEid, oob;
    uint16_t port = 19001;
    std::string mode = "sync", protocol = "ub_ctp";
    uint32_t timeout = 30000, tensors = 4;
    size_t bytes = 1024 * 1024;
};
void Usage() {
    std::cout << "tensor_demo --device 0 --local-eid IPV6 --remote-eid IPV6 --oob-host IPV6\n"
                 "  [--port 19001] [--transfer-mode sync|async] [--protocol ub_ctp|ubg]\n"
                 "  [--bytes 1048576] [--tensors 4] [--timeout-ms 30000]\n"
                 "Requires modified HCOMM (legacy wire), native HIXL TransferSync and tensor_dram_server.\n";
}
Options Parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help") { Usage(); std::exit(0); }
        if (i + 1 == argc) throw std::runtime_error("missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--device") o.device = Number(value, INT32_MAX);
        else if (key == "--local-eid") o.localEid = value;
        else if (key == "--remote-eid") o.remoteEid = value;
        else if (key == "--oob-host") o.oob = value;
        else if (key == "--port") o.port = Number(value, UINT16_MAX);
        else if (key == "--protocol") o.protocol = value;
        else if (key == "--transfer-mode") o.mode = value;
        else if (key == "--bytes") o.bytes = Number(value, 64 * 1024 * 1024);
        else if (key == "--tensors") o.tensors = Number(value, 1024);
        else if (key == "--timeout-ms") o.timeout = Number(value, 600000);
        else throw std::runtime_error("unknown option: " + key);
    }
    if (o.device < 0 || o.localEid.empty() || o.remoteEid.empty() || o.oob.empty() ||
        o.port == 0 || o.bytes == 0 || o.bytes % 4 != 0 || o.tensors == 0 || o.timeout == 0)
        throw std::runtime_error("missing required options or invalid size/count/timeout");
    if (o.mode != "sync" && o.mode != "async")
        throw std::runtime_error("invalid transfer mode");
    if (o.protocol != "ub_ctp" && o.protocol != "ubg")
        throw std::runtime_error("invalid protocol; expected ub_ctp or ubg");
    in6_addr address{};
    if (inet_pton(AF_INET6, o.localEid.c_str(), &address) != 1 ||
        inet_pton(AF_INET6, o.remoteEid.c_str(), &address) != 1 ||
        inet_pton(AF_INET6, o.oob.c_str(), &address) != 1)
        throw std::runtime_error("local-eid, remote-eid and oob-host must be IPv6 addresses");
    return o;
}
void* Allocate(size_t bytes) {
    void* p = nullptr;
    Check(aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    Check(aclrtMemset(p, bytes, 0, bytes), "aclrtMemset");
    return p;
}
// Explicit successful-path cleanup only. A failure exits the process without
// freeing buffers that a queued device operation may still reference.
class Client {
public:
    explicit Client(const Options& options) : o(options) {}
    // Preserve DMA resources on failure until main calls _Exit; cleanup only
    // after every synchronous transfer has completed successfully.
    ~Client() { if (engine) (void)engine.release(); }
    void Init() {
        Check(aclInit(nullptr), "aclInit");
        Check(aclrtSetDevice(o.device), "aclrtSetDevice");
        const nlohmann::json local = {{"version", "1.3"}, {"net_instance_id", "asu_tensor"},
            {"endpoint_list", nlohmann::json::array({{{"protocol", o.protocol}, {"placement", "device"},
                {"comm_id", EidHex(o.localEid)}, {"plane", ""}, {"dst_eid", EidHex(o.remoteEid)}}})}};
        const std::string config = local.dump();
        const std::string resources = "{\"comm_resource_config.max_active_channels\":1}";
        remoteEngine = "[" + o.oob + "]:" + std::to_string(o.port);
        const nlohmann::json peers = {{remoteEngine, {{"remote_eid", EidHex(o.remoteEid)},
            {"oob_host", o.oob}, {"oob_port", o.port}}}};
        const std::string staged = peers.dump();
        Check(engine->Initialize("127.0.0.1", {{"LocalCommRes", config.c_str()},
            {"GlobalResourceConfig", resources.c_str()}, {hixl::OPTION_STAGED_PEERS, staged.c_str()}}),
            "Hixl::Initialize native engine");
        std::cout << "[ASU_STEP] ENGINE_INIT_OK device=" << o.device << " engine=HixlEngine\n";
        tx = Allocate(o.bytes);
        rx = Allocate(o.bytes);
        hixl::MemDesc source{}, dest{};
        source.addr = reinterpret_cast<uintptr_t>(tx);
        source.len = o.bytes;
        dest.addr = reinterpret_cast<uintptr_t>(rx);
        dest.len = o.bytes;
        Check(engine->RegisterMem(source, hixl::MEM_DEVICE, txMr), "Hixl::RegisterMem TX");
        Check(engine->RegisterMem(dest, hixl::MEM_DEVICE, rxMr), "Hixl::RegisterMem RX");
        std::cout << "[ASU_STEP] LOCAL_MR_OK tx=" << tx << " rx=" << rx << " bytes=" << o.bytes << '\n';
        std::cout << "[STAGED_CLIENT] stage=HIXL_CONNECT event=BEGIN protocol=" << o.protocol
                  << " timeout_ms=" << o.timeout << std::endl;
        const auto connectRet = engine->Connect(remoteEngine.c_str(), o.timeout);
        std::cout << "[STAGED_CLIENT] stage=HIXL_CONNECT event=RETURN ret=" << connectRet << std::endl;
        Check(connectRet, "Hixl::Connect ASU");
        std::cout << "[STAGED_CLIENT] stage=WINDOW_QUERY event=BEGIN" << std::endl;
        const auto windowRet = engine->GetRemoteMemory(remoteEngine.c_str(), remote);
        std::cout << "[STAGED_CLIENT] stage=WINDOW_QUERY event=RETURN ret=" << windowRet << std::endl;
        Check(windowRet, "Hixl::GetRemoteMemory ASU");
        std::cout << "[ASU_STEP] ENGINE_CONNECT_OK remote=" << remoteEngine << '\n';
        if (remote.addr == 0 || o.bytes > remote.len / o.tensors)
            throw std::runtime_error("insufficient remote DRAM data window");
        std::cout << "CONNECTED USER_CTL DRAM=" << reinterpret_cast<void*>(remote.addr)
                  << " bytes=" << remote.len << " engine=HixlEngine mode=" << o.mode << " protocol=" << o.protocol << "\n";
    }
    void Transfer(bool read, uint32_t slot) {
        hixl::TransferOpDesc desc{};
        desc.local_addr = reinterpret_cast<uintptr_t>(read ? rx : tx);
        desc.remote_addr = remote.addr + slot * o.bytes;
        desc.len = o.bytes;
        std::cout << "[ASU_STEP] TRANSFER_BEGIN mode=" << o.mode << " op=" << (read ? "READ" : "WRITE")
                  << " slot=" << slot << " bytes=" << desc.len << '\n';
        if (o.mode == "sync") {
            Check(engine->TransferSync(remoteEngine.c_str(), read ? hixl::READ : hixl::WRITE, {desc}, o.timeout),
                  "Hixl::TransferSync");
            std::cout << "[ASU_STEP] TRANSFER_COMPLETE mode=sync op=" << (read ? "READ" : "WRITE")
                      << " slot=" << slot << '\n';
            return;
        }
        hixl::TransferReq request = nullptr;
        Check(engine->TransferAsync(remoteEngine.c_str(), read ? hixl::READ : hixl::WRITE, {desc}, {}, request),
              "Hixl::TransferAsync");
        std::cout << "[ASU_STEP] ASYNC_SUBMITTED slot=" << slot << " request=" << request << '\n';
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(o.timeout);
        do {
            hixl::TransferStatus status = hixl::TransferStatus::WAITING;
            Check(engine->GetTransferStatus(request, status), "Hixl::GetTransferStatus");
            if (status == hixl::TransferStatus::COMPLETED) {
                std::cout << "[ASU_STEP] TRANSFER_COMPLETE mode=async op=" << (read ? "READ" : "WRITE")
                          << " slot=" << slot << '\n';
                return;
            }
            if (status != hixl::TransferStatus::WAITING) throw std::runtime_error("async transfer failed");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (std::chrono::steady_clock::now() < deadline);
        throw std::runtime_error("async transfer timeout; keep buffers alive");
    }
    void Close() {
        Check(engine->Disconnect(remoteEngine.c_str(), o.timeout), "Hixl::Disconnect");
        Check(engine->DeregisterMem(txMr), "Hixl::DeregisterMem TX");
        Check(engine->DeregisterMem(rxMr), "Hixl::DeregisterMem RX");
        engine->Finalize();
        engine.reset();
        Check(aclrtFree(tx), "free TX");
        Check(aclrtFree(rx), "free RX");
        Check(aclrtResetDevice(o.device), "reset device");
        Check(aclFinalize(), "aclFinalize");
    }
    void* tx = nullptr;
    void* rx = nullptr;
private:
    const Options& o;
    std::unique_ptr<hixl::Hixl> engine = std::make_unique<hixl::Hixl>();
    hixl::MemHandle txMr{}, rxMr{};
    hixl::MemDesc remote{};
    std::string remoteEngine;
};
std::vector<uint8_t> Pattern(size_t bytes, uint32_t slot) {
    std::vector<uint8_t> pattern(bytes);
    uint32_t state = 0x9e3779b9U ^ (slot * 0x85ebca6bU);
    for (auto& value : pattern) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        value = static_cast<uint8_t>(state);
    }
    return pattern;
}
int Run(const Options& o) {
    Client client(o);
    client.Init();
    for (uint32_t slot = 0; slot < o.tensors; ++slot) {
        const auto pattern = Pattern(o.bytes, slot);
        Check(aclrtMemcpy(client.tx, o.bytes, pattern.data(), o.bytes, ACL_MEMCPY_HOST_TO_DEVICE), "fill tensor");
        client.Transfer(false, slot);
        // Destroy the source contents so retrieval must come from ASU.
        Check(aclrtMemset(client.tx, o.bytes, 0, o.bytes), "clear TX");
        std::cout << "WRITE tensor=" << slot << " bytes=" << o.bytes << '\n';
    }
    for (uint32_t n = o.tensors; n > 0; --n) {
        const uint32_t slot = n - 1;
        Check(aclrtMemset(client.rx, o.bytes, 0, o.bytes), "clear RX");
        client.Transfer(true, slot);
        std::vector<uint8_t> actual(o.bytes);
        Check(aclrtMemcpy(actual.data(), o.bytes, client.rx, o.bytes, ACL_MEMCPY_DEVICE_TO_HOST), "retrieve tensor");
        const auto expected = Pattern(o.bytes, slot);
        for (size_t i = 0; i < o.bytes; ++i) {
            if (actual[i] != expected[i]) throw std::runtime_error("data mismatch tensor=" + std::to_string(slot) +
                                                                 " byte=" + std::to_string(i));
        }
        std::cout << "READ VERIFIED tensor=" << slot << " bytes=" << o.bytes << '\n';
    }
    client.Close();
    std::cout << "PASS: all tensors stored in ASU DRAM and restored byte-for-byte\n";
    return 0;
}
}  // namespace
int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    try {
        if (argc == 1) { Usage(); return 2; }
        return Run(Parse(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\nNo explicit teardown after error: queued DMA may still reference buffers.\n";
        std::_Exit(1);
    }
}
