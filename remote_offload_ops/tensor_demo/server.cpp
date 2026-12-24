// SPDX-License-Identifier: Apache-2.0
// One process, one client, one registered DRAM window. No KV dispatcher.
#include "server_urma/urma_oob_tcp_server.h"
#include "server_urma/urma_resource.h"
#include "server_urma/urma_log.h"
#include "readback_probe.h"
#include <arpa/inet.h>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <chrono>

namespace {
volatile std::sig_atomic_t stopRequested = 0;
void Stop(int) { stopRequested = 1; }
uint64_t Number(const std::string& text, uint64_t max) {
    size_t used = 0;
    if (text.empty() || text[0] == '-') throw std::runtime_error("invalid number");
    const auto n = std::stoull(text, &used, 0);
    if (used != text.size() || n > max) throw std::runtime_error("number out of range");
    return n;
}
struct Options {
    // Match kv_staged_server defaults; deployment scripts override these.
    std::string bind = "127.0.0.1", eid = "fe80::1", device, protocol = "ub_ctp";
    uint64_t bytes = 1ULL << 20;
    uint16_t port = 0;
    uint32_t eidIndex = 0;
    size_t probeBytes = 0;
    uint32_t probeIntervalMs = 1000;
    bool eidExplicit = false;
};
Options Parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help") {
            std::cout << "tensor_dram_server [--eid fe80::1] [--urma-device DEVICE] [--eid-index 0]\n"
                         "  [--bind 127.0.0.1] [--port 0] [--seg-size 1048576] [--protocol ub_ctp|ubg]\n"
                         "  [--probe-bytes 0] [--probe-interval-ms 1000] (0 bytes disables readback)\n"
                         "Empty device selects the first URMA device; port 0 selects a dynamic port.\n"
                         "--bytes is an alias for --seg-size. Actual EID comes from the device.\n"
                         "Real liburma only. Stop client before stopping this server. Restart per client.\n";
            std::exit(0);
        }
        if (i + 1 == argc) throw std::runtime_error("missing option value");
        const std::string value = argv[++i];
        if (key == "--eid") { o.eid = value; o.eidExplicit = true; }
        else if (key == "--protocol") o.protocol = value;
        else if (key == "--bind") o.bind = value;
        else if (key == "--urma-device") o.device = value;
        else if (key == "--eid-index") o.eidIndex = Number(value, UINT32_MAX);
        else if (key == "--bytes" || key == "--seg-size") o.bytes = Number(value, 1024ULL * 1024 * 1024);
        else if (key == "--port") o.port = Number(value, UINT16_MAX);
        else if (key == "--probe-bytes") o.probeBytes = Number(value, 64ULL * 1024 * 1024);
        else if (key == "--probe-interval-ms") o.probeIntervalMs = Number(value, 60000);
        else throw std::runtime_error("unknown option: " + key);
    }
    if (o.protocol != "ub_ctp" && o.protocol != "ubg")
        throw std::runtime_error("invalid protocol; expected ub_ctp or ubg");
    if (o.eid.empty())
        throw std::runtime_error("--eid is empty; omit --eid to use the device EID");
    if (o.probeIntervalMs == 0) throw std::runtime_error("probe interval must be nonzero");
    if (o.bytes < 8192 || o.bytes % 4096 != 0)
        throw std::runtime_error("invalid --seg-size/--bytes=" + std::to_string(o.bytes) +
                                 "; require a multiple of 4096 in [8192,1073741824]");
    return o;
}
int Run(const Options& o) {
    using namespace umc::server::urma;
    // Declare memory before manager: resources must be destroyed before DRAM.
    void* raw = nullptr;
    if (posix_memalign(&raw, 4096, o.bytes) != 0) throw std::runtime_error("DRAM allocation failed");
    std::unique_ptr<void, decltype(&std::free)> memory(raw, &std::free);
    std::memset(raw, 0, o.bytes);
    // Native HIXL reads this immutable flag into its STARS notify after Fence.
    // The final page is reserved and must never be used for tensor storage.
    constexpr size_t completionBytes = 4096;
    auto* completion = reinterpret_cast<uint64_t*>(static_cast<char*>(raw) + o.bytes - completionBytes);
    for (size_t i = 0; i < completionBytes / sizeof(uint64_t); ++i) completion[i] = 1;
    UrmaResourceManager manager;
    UrmaResourceManager::InitConfig init;
    if (inet_pton(AF_INET6, o.eid.c_str(), init.localEidRaw.data()) != 1)
        throw std::runtime_error("invalid IPv6 EID");
    init.urmaDeviceName = o.device;
    init.eidIndex = o.eidIndex;
    init.maxJetties = 1;
    init.useRtp = o.protocol == "ubg";
    init.connMode = 1;  // RM for both protocols; useRtp selects RTP versus the default CTP.
    init.backendOverride = UrmaResourceManager::BackendKind::Real;
    const auto status = manager.Init(init);
    if (status.IsError() || manager.IsStubBackend())
        throw std::runtime_error("real URMA init failed: " + status.Message());
    LocalJettyHandle jetty;
    // Reset explicitly, including partial CreateLocalJetty failure:
    // jetty -> segment -> token -> manager -> memory.
    struct Cleanup {
        LocalJettyHandle& j;
        ~Cleanup() { j.jetty.Reset(); j.seg.Reset(); j.token.Reset(); }
    } cleanup{jetty};
    LocalSegSpec spec;
    spec.baseVa = raw;
    spec.size = o.bytes;
    spec.dataBase = reinterpret_cast<uint64_t>(raw);
    spec.usage = "tensor_dram_pool";
    const auto created = manager.CreateLocalJetty(0, spec, &jetty);
    if (created.IsError()) throw std::runtime_error("DRAM/jetty create: " + created.Message());
    char actualEid[INET6_ADDRSTRLEN]{};
    if (inet_ntop(AF_INET6, jetty.hccpEidRaw.data(), actualEid, sizeof(actualEid)) == nullptr)
        throw std::runtime_error("failed to format actual device EID");
    std::cout << "[STAGED_SERVER] stage=LOCAL_EID event=READY protocol=" << o.protocol
              << " urma_device=" << (o.device.empty() ? "auto" : o.device)
              << " eid_index=" << o.eidIndex << " local_eid=" << actualEid << std::endl;
    if (o.eidExplicit && jetty.hccpEidRaw != init.localEidRaw)
        throw std::runtime_error("--eid does not match selected device/eid-index");
    std::cout << "[ASU_STEP] SERVER_MR_READY base=" << raw << " registered_bytes=" << o.bytes
              << " data_bytes=" << o.bytes - completionBytes << " jetty=" << jetty.jettyId
              << " protocol=" << o.protocol << " mem_key_bytes=" << unsigned(jetty.memKeySize) << std::endl;
    TensorReadbackProbe probe(raw, o.bytes, o.probeBytes, o.probeIntervalMs);
    probe.Sample("PRE_HANDSHAKE", true);
    UrmaOobTcpServer oob;
    UrmaOobTcpServer::Config config;
    config.bindAddr = o.bind;
    config.port = o.port;
    config.acceptTimeoutMs = 500;
    auto& local = config.local;
    local.hccpEidRaw = jetty.hccpEidRaw;
    local.jettyId = jetty.jettyId;
    local.qpKeyRaw = jetty.qpKeyRaw;
    local.qpKeySize = jetty.qpKeySize;
    local.memKeyRaw = jetty.memKeyRaw;
    local.memKeySize = jetty.memKeySize;
    local.tokenId = jetty.tokenId;
    local.tokenValue = jetty.tokenValueOut;
    local.remoteAddr = reinterpret_cast<uint64_t>(raw);
    local.remoteSize = o.bytes;
    local.uasid = jetty.uasid;
    local.connMode = 1;
    ImportedClient peer;
    bool claimed = false;
    config.onPeerConnect = [&](const PeerConnectInfo& p) {
        if (claimed) return UrmaStatus(ErrorCode::InvalidArgument, "single session already claimed");
        claimed = true;  // Never reuse a lease after an ambiguous handshake failure.
        ImportClientArgs args;
        args.jettyKey = p.qpKeyRaw.data();
        args.jettyKeySize = p.qpKeySize;
        args.clientEidRaw = p.clientEidRaw.data();
        args.clientTokenValue = p.tokenValue;
        args.transMode = 0;
        const auto rc = ImportClientVia(manager, jetty.jetty.Raw(), args, &peer);
        std::cout << "peer import=" << static_cast<int>(rc) << " control_id=" << p.controlId << std::endl;
        return UrmaStatus(rc, "tensor peer import");
    };
    if (oob.Init(config).IsError()) throw std::runtime_error("OOB listen failed");
    std::cout << "READY real DRAM=" << raw << " bytes=" << o.bytes << " data_bytes=" << o.bytes - completionBytes << " completion_bytes=" << completionBytes
              << " port=" << oob.BoundPort() << std::endl;
    bool connected = false;
    while (!stopRequested && !claimed) {
        const auto accepted = oob.AcceptOne();
        connected = accepted.IsOk();
        if (accepted.IsError() && accepted.Code() != ErrorCode::OobTimeout) {
            URMA_LOG_ERROR("tensor_dram_server: AcceptOne failed code=%d message=%s claimed=%u",
                           static_cast<int>(accepted.Code()), accepted.Message().c_str(),
                           claimed ? 1u : 0u);
        }
    }
    oob.Stop();  // Do not accept another client, including after handshake failure.
    std::cout << "handshake=" << (connected ? "complete" : "failed")
              << "; DRAM retained until SIGINT/SIGTERM; stop client first" << std::endl;
    while (!stopRequested) {
        probe.Sample(connected ? "POST_HANDSHAKE" : "HANDSHAKE_FAILED");
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    probe.Sample("SHUTDOWN", true);
    if (peer.targetJetty != nullptr && ReleaseClientVia(manager, peer) != ErrorCode::Ok)
        throw std::runtime_error("peer release failed");
    return connected ? 0 : 1;
}
}  // namespace
int main(int argc, char** argv) {
    try {
        umc::server::urma::log::MaybeEnableDebugLoggingFromEnv();
        const auto options = Parse(argc, argv);
        std::signal(SIGINT, Stop);
        std::signal(SIGTERM, Stop);
        return Run(options);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
}
