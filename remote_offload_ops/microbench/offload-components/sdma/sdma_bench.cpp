// SPDX-License-Identifier: Apache-2.0
/**
 * @file sdma_bench.cpp
 * @brief 测量 CPU 聚合、Host 到 NPU 的拷贝及二者串行和流水执行的耗时。
 *
 * gather 让生产 Worker 直接写入 ACL 锁页内存，h2d 使用预填好的连续数据测量传输。
 * serial 先等所有组聚合结束，ready_write 只计其中的回包阶段，pipeline 按段就绪即提交。
 * 资源初始化、预热和校验均不计时。
 */
#include "benchmark_device.h"
#include "gather_fixture.h"
#include "pipeline.h"
#include "reply_plan.h"
#include "../../../host_offload/sdma_transport.h"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {
// 默认传输 16 个请求的 Payload，每请求 400 个 Miss，每个 Token 占 656 B。
// 仅用这些参数计算默认字节数，纯 H2D 不依赖远端协议和 CPU Store。
constexpr size_t kDefaultBytes = 16 * 400 * 656;

struct Options {
    std::string mode = "h2d";
    sdma::GatherOptions gather;
    sdma::ThreadPlacement placement;
    int32_t device = 0;
    size_t bytes = kDefaultBytes;
    uint32_t warmup = 5;
    uint32_t iterations = 50;
    bool samples = false;
};

// 只接受完整的十进制整数，避免把 4MiB 等输入静默解析为 4 字节。
template <typename T>
T ParseNumber(std::string_view text, const std::string& option, T minimum)
{
    T value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < minimum) {
        throw std::invalid_argument("invalid value for " + option + ": " + std::string(text));
    }
    return value;
}

std::vector<uint32_t> ParseCpus(std::string_view value, const std::string& key)
{
    std::vector<uint32_t> cpus;
    for (;;) {
        const auto comma = value.find(',');
        cpus.push_back(ParseNumber<uint32_t>(value.substr(0, comma), key, 0));
        if (comma == std::string_view::npos) {
            return cpus;
        }
        value.remove_prefix(comma + 1);
    }
}

Options Parse(int argc, char** argv)
{
    Options options;
    bool hasGatherOptions = false;
    bool hasBytes = false;
    bool hasChunk = false;
    bool hasMisses = false;
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if (i + 1 == argc) {
            throw std::invalid_argument("missing value for " + key);
        }
        const std::string_view value = argv[i + 1];
        if (key == "--mode") {
            if (value != "h2d" && value != "gather" && value != "ready_write" &&
                value != "serial" && value != "pipeline" && value != "sweep") {
                throw std::invalid_argument("expected --mode h2d, gather, ready_write, serial, pipeline or sweep");
            }
            options.mode = value;
        } else if (key == "--device") {
            options.device = ParseNumber<int32_t>(value, key, 0);
        } else if (key == "--runtime-cpu") {
            options.placement.runtimeCpu = ParseNumber<int>(value, key, 0);
        } else if (key == "--submit-cpu") {
            options.placement.submitCpu = ParseNumber<int>(value, key, 0);
        } else if (key == "--bytes") {
            hasBytes = true;
            options.bytes = ParseNumber<size_t>(value, key, 1);
        } else if (key == "--chunk-kib") {
            hasChunk = true;
            options.gather.chunkKiB = ParseNumber<uint32_t>(value, key, 1);
        } else if (key == "--warmup") {
            options.warmup = ParseNumber<uint32_t>(value, key, 0);
        } else if (key == "--iterations") {
            options.iterations = ParseNumber<uint32_t>(value, key, 1);
        } else if (key == "--samples") {
            if (value != "0" && value != "1") {
                throw std::invalid_argument("--samples must be 0 or 1");
            }
            options.samples = value == "1";
        } else {
            hasGatherOptions = true;
            auto& gather = options.gather;
            if (key == "--bs") {
                gather.batch = ParseNumber<uint32_t>(value, key, 1);
            } else if (key == "--misses") {
                hasMisses = true;
                gather.misses = ParseNumber<uint32_t>(value, key, 0);
            } else if (key == "--workers") {
                gather.workers = ParseNumber<uint32_t>(value, key, 1);
            } else if (key == "--source-capacity") {
                gather.capacity = ParseNumber<uint32_t>(value, key, 8192);
            } else if (key == "--cpus") {
                gather.cpus = ParseCpus(value, key);
            } else if (key == "--sibling-cpus") {
                gather.siblings = ParseCpus(value, key);
            } else {
                throw std::invalid_argument("unknown option: " + key);
            }
        }
    }
    if (options.mode == "sweep" && (hasChunk || hasMisses)) {
        throw std::invalid_argument("sweep reads misses and chunk size from stdin");
    }
    if (hasChunk && (options.mode == "h2d" || options.mode == "gather")) {
        throw std::invalid_argument("--chunk-kib requires a reply mode");
    }
    if (options.mode != "h2d") {
        if (hasBytes) {
            throw std::invalid_argument("--bytes only applies to h2d, gather uses --bs and --misses");
        }
        options.gather.Validate();
        if (options.placement.submitCpu >= 0 && options.gather.cpus.empty()) {
            throw std::invalid_argument("provide --cpus and --sibling-cpus to isolate Gather workers");
        }
    } else if (hasGatherOptions) {
        throw std::invalid_argument("Gather options do not apply to h2d");
    }
    options.placement.Validate(options.gather.cpus);
    return options;
}

void RunGather(const Options& options)
{
    const auto& config = options.gather;
    // 每组按协议预留完整回包区。先创建 transport，保证 Worker 退出后才释放借用的地址。
    const size_t replyBytes = config.Groups() * remote_du::kReplyStride;
    sdma::BenchmarkDevice device(options.device, options.placement, replyBytes);
    sdma::SdmaTransport transport(config.Groups(), remote_du::kReplyStride, device.Targets());
    sdma::GatherStore store(config);
    sdma::GatherFixture fixture(config, transport.HostData(0), replyBytes, store);
    std::vector<sdma::GatherTimes> samples(options.samples ? options.iterations : 0);
    for (uint32_t i = 0; i < options.warmup; ++i) {
        fixture.Run();
    }
    sdma::GatherTimes total;
    for (uint32_t i = 0; i < options.iterations; ++i) {
        const auto times = fixture.Run();
        if (options.samples) {
            samples[i] = times;
        }
        total.frozenToReadyUs += times.frozenToReadyUs;
        total.gatherUs += times.gatherUs;
    }
    fixture.Verify();
    const size_t bytes = size_t(config.batch) * config.misses * remote_du::kTokenBytes;
    const double meanUs = bytes ? total.gatherUs / options.iterations : 0;
    if (bytes && meanUs <= 0) {
        throw std::runtime_error("timer resolution insufficient");
    }
    // 正式轮只记录数值，校验通过后再输出，避免终端或管道阻塞影响后续轮次。
    for (size_t i = 0; i < samples.size(); ++i) {
        std::printf("sample=%zu elapsed_us=%.6f worker_us=%.6f\n", i, samples[i].frozenToReadyUs,
                    bytes ? samples[i].gatherUs : 0.0);
    }
    std::printf("mode=gather device=%d bs=%u misses=%u workers=%u helpers=%u groups=%u affinity=%s "
                "source_capacity=%u host_memory=aclrtMallocHost bytes=%zu warmup=%u iterations=%u "
                "buffer_bytes=%zu frozen_to_ready_mean_us=%.3f gather_mean_us=%.3f effective_GBps=%.3f verified=1\n",
                options.device, config.batch, config.misses, config.workers, config.workers, config.Groups(),
                config.cpus.empty() ? "unbound" : "explicit", config.capacity, bytes,
                options.warmup, options.iterations, replyBytes, total.frozenToReadyUs / options.iterations,
                meanUs, bytes ? bytes / meanUs / 1000.0 : 0.0);
}

void RunReply(const Options& options, const sdma::GatherStore& store,
              sdma::BenchmarkDevice& device, sdma::SdmaTransport& transport)
{
    const auto& config = options.gather;
    const size_t bytes = sdma::ReplyPlan::BufferBytes(config.Groups());
    const size_t replyBytes = config.Groups() * remote_du::kReplyStride;
    auto* host = transport.HostData(0);
    std::memset(host, sdma::FrozenGroup::kGuard, replyBytes);
    device.Fill(sdma::ReplyPlan::kDeviceGuard);
    sdma::GatherFixture fixture(config, host, replyBytes, store);
    const sdma::ReplyPlan plan(fixture);

    sdma::ReplyTimes total;
    std::vector<sdma::ReplyTimes> samples(options.samples ? options.iterations : 0);
    uint32_t earlySubmits = 0;
    const uint64_t rounds = uint64_t(options.warmup) + options.iterations;
    for (uint64_t i = 0; i < rounds; ++i) {
        const auto times = sdma::RunReplyRound(fixture, transport, plan, options.mode);
        // 尾事件全部完成后才允许复用回包。Commit/Finish 和统计不计入耗时。
        fixture.Finish();
        if (i >= options.warmup) {
            if (options.samples) {
                samples[i - options.warmup] = times;
            }
            total.firstDispatchUs += times.firstDispatchUs;
            total.firstReadyUs += times.firstReadyUs;
            total.firstSubmitUs += times.firstSubmitUs;
            total.lastGatherUs += times.lastGatherUs;
            total.doneUs += times.doneUs;
            earlySubmits += times.earlySubmit;
        }
    }
    plan.Verify(device, fixture.Groups());
    if (total.doneUs <= 0) {
        throw std::runtime_error("timer resolution insufficient");
    }

    for (size_t i = 0; i < samples.size(); ++i) {
        const auto& t = samples[i];
        std::printf("sample=%zu elapsed_us=%.6f first_post_us=%.6f first_submit_us=%.6f "
                    "last_gather_observed_us=%.6f early_submit=%d\n",
                    i, t.doneUs, t.firstReadyUs, t.firstSubmitUs, t.lastGatherUs, int(t.earlySubmit));
    }
    // 有效带宽只计 Payload。实际 H2D 字节数还包含每组的有效 Metadata 和 Generation。
    const double n = options.iterations;
    const size_t totalBytes = plan.payloadBytes + plan.metadataBytes + plan.completionBytes;
    std::printf("mode=%s device=%d bs=%u misses=%u workers=%u helpers=%u groups=%u affinity=%s "
                "source_capacity=%u chunk_kib=%u chunk_tokens=%zu segments=%zu bytes=%zu "
                "metadata_bytes=%zu completion_bytes=%zu h2d_bytes=%zu buffer_bytes=%zu warmup=%u iterations=%u ",
                options.mode.c_str(), options.device, config.batch, config.misses, config.workers, config.workers,
                config.Groups(), config.cpus.empty() ? "unbound" : "explicit", config.capacity,
                config.chunkKiB, plan.chunkTokens, plan.segments, plan.payloadBytes,
                plan.metadataBytes, plan.completionBytes, totalBytes, bytes, options.warmup, options.iterations);
    // first_post 在首段就绪、准备提交时采样，first_submit 在异步提交返回时采样。
    std::printf("first_post_mean_us=%.3f first_submit_mean_us=%.3f last_gather_observed_mean_us=%.3f "
                "total_mean_us=%.3f early_submit_iterations=%u ",
                total.firstReadyUs / n, total.firstSubmitUs / n, total.lastGatherUs / n, total.doneUs / n,
                earlySubmits);
    if (options.mode == "serial") {
        // 双组时首组派发到全部聚合结束还包括第二组的准备。纯 Worker 耗时请看 gather 模式。
        const double gatherUs = plan.payloadBytes ? total.lastGatherUs - total.firstDispatchUs : 0.0;
        std::printf("frozen_to_ready_mean_us=%.3f gather_mean_us=%.3f h2d_mean_us=%.3f serial_mean_us=%.3f ",
                    total.lastGatherUs / n, gatherUs / n, (total.doneUs - total.lastGatherUs) / n, total.doneUs / n);
    }
    std::printf("effective_GBps=%.3f verified=1\n", plan.payloadBytes * n / total.doneUs / 1000.0);
}

/// 一个进程内按顺序测试同一 BS 和线程配置。每项独立预热、校验和重置保护区。
/// 标准输入每行依次为模式、每请求 Miss 数、分段 KiB，矩阵由 Python 统一定义。
void RunReplies(const Options& options)
{
    const auto& config = options.gather;
    const size_t replyBytes = config.Groups() * remote_du::kReplyStride;
    const size_t bytes = sdma::ReplyPlan::BufferBytes(config.Groups());
    sdma::BenchmarkDevice device(options.device, options.placement, replyBytes, bytes - replyBytes);
    sdma::SdmaTransport transport(config.Groups(), remote_du::kReplyStride, device.Targets());
    sdma::GatherStore store(config);
    if (options.mode != "sweep") {
        RunReply(options, store, device, transport);
        return;
    }
    std::string line;
    bool ran = false;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        Options item = options;
        std::string misses, chunk, extra;
        if (!(input >> item.mode >> misses >> chunk) || input >> extra ||
            (item.mode != "ready_write" && item.mode != "serial" && item.mode != "pipeline")) {
            throw std::invalid_argument("expected reply mode, misses and chunk KiB");
        }
        item.gather.misses = ParseNumber<uint32_t>(misses, "misses", 0);
        item.gather.chunkKiB = ParseNumber<uint32_t>(chunk, "chunk-kib", 1);
        item.gather.Validate();
        RunReply(item, store, device, transport);
        ran = true;
    }
    if (!ran || !std::cin.eof()) throw std::runtime_error("empty or incomplete reply sweep");
}

// 只回读最后一轮。报告首个差异的字节偏移，便于定位尾包或长度错误。
void Verify(const sdma::BenchmarkDevice& device, const uint8_t* expected, size_t bytes)
{
    std::vector<uint8_t> result(bytes);
    device.ReadBack(result.data(), result.size());
    for (size_t i = 0; i < bytes; ++i) {
        if (result[i] != expected[i]) {
            throw std::runtime_error("H2D mismatch at byte " + std::to_string(i) +
                                     ": expected " + std::to_string(expected[i]) +
                                     ", got " + std::to_string(result[i]));
        }
    }
}

double MeasureMeanUs(sdma::SdmaTransport& transport, const Options& options, std::vector<double>& samples)
{
    using Clock = std::chrono::steady_clock;
    const sdma::CopyRange whole{0, 0, options.bytes};
    const auto copy = [&]() {
        transport.Begin(0);
        transport.Enqueue(0, &whole, 1);
        transport.RecordDone(0);
        transport.Wait(0);
    };
    for (uint32_t i = 0; i < options.warmup; ++i) {
        copy();
    }

    // 测量 Host 提交到观察到完成的总延迟，包括事件记录和等待开销。
    // 各轮串行，源数据更新、预热和 D2H 回读均不计时。
    double totalUs = 0;
    for (uint32_t i = 0; i < options.iterations; ++i) {
        // 让末轮与前一轮至少有一个字节不同，避免旧数据通过最终校验。
        transport.HostData(0)[i % options.bytes] ^= 0xff;
        const auto start = Clock::now();
        copy();
        const auto end = Clock::now();
        const double elapsedUs = std::chrono::duration<double, std::micro>(end - start).count();
        if (options.samples) {
            samples[i] = elapsedUs;
        }
        totalUs += elapsedUs;
    }
    if (totalUs <= 0) {
        throw std::runtime_error("timer resolution insufficient");
    }
    return totalUs / options.iterations;
}

void RunH2d(const Options& options)
{
    sdma::BenchmarkDevice device(options.device, options.placement, options.bytes);
    sdma::SdmaTransport transport(1, options.bytes, device.Targets());
    auto* source = transport.HostData(0);
    // 将偏移的高低字节混入测试数据，便于识别整块错位拷贝。
    for (size_t i = 0; i < options.bytes; ++i) {
        source[i] = static_cast<uint8_t>((i * 131) ^ (i >> 8) ^ (i >> 16) ^ 0xa5);
    }
    std::vector<double> samples(options.samples ? options.iterations : 0);
    const double meanUs = MeasureMeanUs(transport, options, samples);
    Verify(device, transport.HostData(0), options.bytes);
    for (size_t i = 0; i < samples.size(); ++i) {
        std::printf("sample=%zu elapsed_us=%.6f\n", i, samples[i]);
    }

    // 按十进制 GB/s 计，1 GB/s = 1000 B/μs。
    const double effectiveGBps = static_cast<double>(options.bytes) / meanUs / 1000.0;
    std::printf("mode=h2d device=%d bytes=%zu buffer_bytes=%zu warmup=%u iterations=%u "
                "mean_us=%.3f effective_GBps=%.3f verified=1\n",
                options.device, options.bytes, options.bytes, options.warmup, options.iterations,
                meanUs, effectiveGBps);
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        const Options defaults;
        std::printf("sdma_bench [--mode h2d] [--device %d] [--bytes %zu] "
                    "[--warmup %u] [--iterations %u]\n",
                    defaults.device, defaults.bytes, defaults.warmup, defaults.iterations);
        std::printf("sdma_bench --mode gather [--device %d] [--bs %u] [--misses %u] [--workers %u] "
                    "[--source-capacity %u] [--cpus list --sibling-cpus list] "
                    "[--warmup %u] [--iterations %u]\n",
                    defaults.device, defaults.gather.batch, defaults.gather.misses, defaults.gather.workers,
                    defaults.gather.capacity, defaults.warmup, defaults.iterations);
        std::printf("sdma_bench --mode ready_write|serial|pipeline [gather options] [--chunk-kib %u]\n"
                    "  chunk: 512 KiB or 1..64 whole MiB (e.g. 512/1024/2048/4096 KiB)\n",
                    defaults.gather.chunkKiB);
        std::printf("sdma_bench --mode sweep [gather options] < cases.txt (mode misses chunk_kib per line)\n");
        std::printf("  all modes: --samples 1 prints verified per-iteration timings (default 0)\n");
        std::printf("  optional: --runtime-cpu N --submit-cpu M (also pin workers except in h2d mode)\n");
        return 0;
    }
    try {
        const auto options = Parse(argc, argv);
        if (options.mode == "gather") {
            RunGather(options);
        } else if (options.mode != "h2d") {
            RunReplies(options);
        } else {
            RunH2d(options);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sdma_bench: %s\n", e.what());
        return 1;
    }
}
