// Performance harness: warmup + N test iterations + latency statistics.
// Usage: test_mixed_w2_w4_perf <device_id> <warmup> <test_iters> <input_dir> <output_dir> [swiglu_variant]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz.h"

namespace {
namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;

uint64_t Product(std::initializer_list<uint64_t> factors) {
    uint64_t value = 1;
    for (uint64_t factor : factors) {
        if (factor && value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / factor)
            throw std::runtime_error("size/shape product exceeds INT64_MAX");
        value *= factor;
    }
    return value;
}

Bytes ReadFile(const fs::path& path) {
    const uint64_t size = fs::file_size(path);
    Bytes bytes(static_cast<size_t>(size));
    std::ifstream stream(path, std::ios::binary);
    if (!stream || (size && !stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size))))
        throw std::runtime_error("cannot read complete file: " + path.string());
    return bytes;
}

template <typename T>
T ReadElement(const Bytes& bytes, size_t index) {
    T value{};
    std::memcpy(&value, bytes.data() + index * sizeof(T), sizeof(T));
    return value;
}

struct InputCase {
    uint64_t e = 0, m = 0, k = 0, n = 0, d = 0;
    std::map<std::string, Bytes> files;
    std::vector<int64_t> groupList;
    std::vector<uint32_t> gateW4, downW4;
    const Bytes& Data(const std::string& name) const { return files.at(name); }
    void CheckBytes(const std::string& name, uint64_t expected) const {
        if (Data(name).size() != expected)
            throw std::runtime_error(name + " size " + std::to_string(Data(name).size()) + " != expected " + std::to_string(expected));
    }
};

uint64_t DivideExact(uint64_t bytes, uint64_t divisor, const char* name) {
    if (!divisor || !bytes || bytes % divisor)
        throw std::runtime_error(std::string(name) + ": cannot infer an integral positive dimension");
    return bytes / divisor;
}

InputCase LoadCase(const fs::path& directory) {
    InputCase data;
    for (const char* name : {"input_x.bin", "input_x_scale.bin", "input_gate_up_weight.bin",
                            "input_gate_up_weight_aux.bin", "input_gate_up_norm_scale.bin",
                            "input_down_weight.bin", "input_down_weight_aux.bin", "input_down_norm_scale.bin",
                            "input_group_list.bin", "input_is_gate_up_weight_w4.bin", "input_is_down_weight_w4.bin"}) {
        data.files.emplace(name, ReadFile(directory / name));
    }
    data.e = DivideExact(data.Data("input_group_list.bin").size(), sizeof(int64_t), "groupList");
    if (data.e > 256) throw std::runtime_error("expert count must be 1..256");
    for (size_t i = 0; i < data.e; ++i) {
        const int64_t count = ReadElement<int64_t>(data.Data("input_group_list.bin"), i);
        if (count < 0) throw std::runtime_error("invalid groupList count");
        data.groupList.push_back(count);
        data.m += static_cast<uint64_t>(count);
    }
    if (!data.m) throw std::runtime_error("sum(groupList) must be positive");
    data.k = DivideExact(data.Data("input_x.bin").size(), data.m, "x (M*K)");
    data.n = DivideExact(data.Data("input_gate_up_norm_scale.bin").size(), data.e * 8, "gate_up_norm_scale (E*N*8)");
    data.d = DivideExact(data.Data("input_down_norm_scale.bin").size(), data.e * 8, "down_norm_scale (E*D*8)");
    if (data.k % 64 || data.n % 128 || data.d % 32) throw std::runtime_error("K%64, N%128, D%32 required");
    data.CheckBytes("input_x_scale.bin", data.m * data.k / 32);
    // Read W4 routing bitmaps first (needed for weight size calculation)
    const uint32_t gateWords = static_cast<uint32_t>((data.e + 31) / 32);
    data.CheckBytes("input_is_gate_up_weight_w4.bin", gateWords * sizeof(uint32_t));
    data.CheckBytes("input_is_down_weight_w4.bin", gateWords * sizeof(uint32_t));
    for (uint32_t i = 0; i < gateWords; ++i) {
        data.gateW4.push_back(ReadElement<uint32_t>(data.Data("input_is_gate_up_weight_w4.bin"), i));
        data.downW4.push_back(ReadElement<uint32_t>(data.Data("input_is_down_weight_w4.bin"), i));
    }
    // Weight size depends on W2/W4 routing per expert
    uint64_t gateWBytes = 0, gateAuxBytes = 0;
    uint64_t downWBytes = 0, downAuxBytes = 0;
    for (uint64_t e = 0; e < data.e; ++e) {
        const bool gw4 = (data.gateW4[e >> 5] >> (e & 31)) & 1;
        const bool dw4 = (data.downW4[e >> 5] >> (e & 31)) & 1;
        gateWBytes += data.n * data.k / (gw4 ? 2 : 4);
        gateAuxBytes += data.n * data.k / 32;
        downWBytes += data.d * (data.n / 2) / (dw4 ? 2 : 4);
        downAuxBytes += data.d * (data.n / 2) / 32;
    }
    data.CheckBytes("input_gate_up_weight.bin", gateWBytes);
    data.CheckBytes("input_gate_up_weight_aux.bin", gateAuxBytes);
    data.CheckBytes("input_gate_up_norm_scale.bin", data.e * data.n * 8);
    data.CheckBytes("input_down_weight.bin", downWBytes);
    data.CheckBytes("input_down_weight_aux.bin", downAuxBytes);
    data.CheckBytes("input_down_norm_scale.bin", data.e * data.d * 8);
    return data;
}

void CheckStatus(aclError code, const char* label) {
    if (code != ACL_SUCCESS)
        throw std::runtime_error(std::string(label) + " failed: " + std::to_string(code));
}

std::vector<double> RunBench(const InputCase& data, int32_t deviceId, const fs::path& outputDir,
                              int64_t variant, int warmup, int testIters) {
    CheckStatus(aclInit(nullptr), "aclInit");
    CheckStatus(aclrtSetDevice(deviceId), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    CheckStatus(aclrtCreateStream(&stream), "aclrtCreateStream");

    const uint64_t M = data.m, K = data.k, N = data.n, D = data.d, E = data.e;

    // Allocate device memory
    struct DevBuf { void* ptr; uint64_t bytes; };
    std::vector<DevBuf> bufs;
    auto alloc = [&](const Bytes& h) -> void* {
        DevBuf b; b.bytes = h.size();
        CheckStatus(aclrtMalloc(&b.ptr, b.bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        CheckStatus(aclrtMemcpy(b.ptr, b.bytes, h.data(), b.bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D");
        bufs.push_back(b);
        return b.ptr;
    };
    void* devX = alloc(data.Data("input_x.bin"));
    void* devXScale = alloc(data.Data("input_x_scale.bin"));
    void* devGuW = alloc(data.Data("input_gate_up_weight.bin"));
    void* devGuAux = alloc(data.Data("input_gate_up_weight_aux.bin"));
    void* devGuScale = alloc(data.Data("input_gate_up_norm_scale.bin"));
    void* devDnW = alloc(data.Data("input_down_weight.bin"));
    void* devDnAux = alloc(data.Data("input_down_weight_aux.bin"));
    void* devDnScale = alloc(data.Data("input_down_norm_scale.bin"));
    void* devGl = alloc(data.Data("input_group_list.bin"));
    void* devGuW4 = alloc(data.Data("input_is_gate_up_weight_w4.bin"));
    void* devDnW4 = alloc(data.Data("input_is_down_weight_w4.bin"));

    uint64_t outBytes = M * D * 2;
    void* devOut;
    CheckStatus(aclrtMalloc(&devOut, outBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc out");
    CheckStatus(aclrtMemset(devOut, outBytes, 0xFF, outBytes), "memset out");
    void* devIntermediateScale = nullptr;
    CheckStatus(aclrtMalloc(&devIntermediateScale, M * N / 64, ACL_MEM_MALLOC_HUGE_FIRST),
                "aclrtMalloc intermediate_scale");

    // Helper to create tensors
    auto makeTensor = [](void* dev, std::initializer_list<uint64_t> dims, aclDataType dtype, const char* name) -> aclTensor* {
        std::vector<int64_t> shape;
        for (uint64_t dim : dims) shape.push_back(static_cast<int64_t>(dim));
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size() - 1; i > 0; --i)
            strides[i - 1] = static_cast<int64_t>(shape[i] * strides[i]);
        aclTensor* t = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                                        ACL_FORMAT_ND, shape.data(), shape.size(), dev);
        if (!t) throw std::runtime_error(std::string("aclCreateTensor failed: ") + name);
        return t;
    };
    auto blob = [&](void* dev, uint64_t bytes, const char* name) -> aclTensor* {
        return makeTensor(dev, {bytes}, ACL_UINT8, name);
    };

    aclTensor* tX = makeTensor(devX, {M, K}, ACL_FLOAT8_E4M3FN, "x");
    aclTensor* tGuW = blob(devGuW, data.Data("input_gate_up_weight.bin").size(), "guW");
    aclTensor* tGuAux = blob(devGuAux, data.Data("input_gate_up_weight_aux.bin").size(), "guAux");
    aclTensor* tGuScale = makeTensor(devGuScale, {E, N}, ACL_UINT64, "guScale");
    aclTensor* tDnW = blob(devDnW, data.Data("input_down_weight.bin").size(), "dnW");
    aclTensor* tDnAux = blob(devDnAux, data.Data("input_down_weight_aux.bin").size(), "dnAux");
    aclTensor* tDnScale = makeTensor(devDnScale, {E, D}, ACL_UINT64, "dnScale");
    aclTensor* tXScale = makeTensor(devXScale, {M, K / 64, 2}, ACL_FLOAT8_E8M0, "xScale");
    aclTensor* tGl = makeTensor(devGl, {E}, ACL_INT64, "groupList");
    aclTensor* tGuW4 = makeTensor(devGuW4, {(E + 31) / 32}, ACL_UINT32, "guW4");
    aclTensor* tDnW4 = makeTensor(devDnW4, {(E + 31) / 32}, ACL_UINT32, "dnW4");
    aclTensor* tOut = makeTensor(devOut, {M, D}, ACL_BF16, "output");
    aclTensor* tIntermediateScale = makeTensor(devIntermediateScale, {M, N / 64}, ACL_UINT8, "intermediate_scale");

    // Workspace + executor
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    CheckStatus(aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNzGetWorkspaceSize(
                    tX, tGuW, tGuAux, tGuScale, tDnW, tDnAux, tDnScale, tXScale, tGl, tGuW4, tDnW4,
                    variant, tOut, tIntermediateScale, &wsSize, &executor), "GetWorkspaceSize");
    if (!executor) throw std::runtime_error("GetWorkspaceSize returned null executor");
    std::cout << "workspaceSize=" << wsSize << std::endl;
    void* ws = nullptr;
    if (wsSize) CheckStatus(aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc ws");

    // Execute: the executor is consumed (non-repeatable), so we must re-create it each iteration
    auto executeOnce = [&]() {
        uint64_t ws2 = 0;
        aclOpExecutor* exec = nullptr;
        CheckStatus(aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNzGetWorkspaceSize(
                        tX, tGuW, tGuAux, tGuScale, tDnW, tDnAux, tDnScale, tXScale, tGl, tGuW4, tDnW4,
                        variant, tOut, tIntermediateScale, &ws2, &exec), "GetWorkspaceSize iter");
        CheckStatus(aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz(ws, ws2, exec, stream), "execute");
        CheckStatus(aclrtSynchronizeStream(stream), "sync");
    };

    // Warmup: kernel only, no H2D copies
    for (int i = 0; i < warmup; ++i) executeOnce();
    CheckStatus(aclrtSynchronizeStream(stream), "sync after warmup");

    // Test iterations: H2D copy all inputs + kernel launch (L2 cold each iter)
    std::vector<double> latencies;
    latencies.reserve(testIters);
    for (int i = 0; i < testIters; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        // Re-copy all inputs to HBM (evicts L2 cache), timed together with kernel
        const char* inputNames[] = {"input_x.bin", "input_x_scale.bin", "input_gate_up_weight.bin",
                                    "input_gate_up_weight_aux.bin", "input_gate_up_norm_scale.bin",
                                    "input_down_weight.bin", "input_down_weight_aux.bin", "input_down_norm_scale.bin",
                                    "input_group_list.bin", "input_is_gate_up_weight_w4.bin", "input_is_down_weight_w4.bin"};
        for (size_t j = 0; j < 11; ++j) {
            const Bytes& h = data.Data(inputNames[j]);
            void* dev = bufs[j].ptr;
            CheckStatus(aclrtMemcpy(dev, h.size(), h.data(), h.size(), ACL_MEMCPY_HOST_TO_DEVICE), "H2D iter");
        }
        executeOnce();
        auto t1 = std::chrono::high_resolution_clock::now();
        latencies.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() / 1000.0);
    }

    // Save output (last iteration)
    Bytes outHost(static_cast<size_t>(outBytes));
    CheckStatus(aclrtMemcpy(outHost.data(), outBytes, devOut, outBytes, ACL_MEMCPY_DEVICE_TO_HOST), "D2H out");
    fs::create_directories(outputDir);
    std::ofstream ofs(outputDir / "output.bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(outHost.data()), static_cast<std::streamsize>(outBytes));

    // Cleanup
    aclDestroyTensor(tX); aclDestroyTensor(tGuW); aclDestroyTensor(tGuAux); aclDestroyTensor(tGuScale);
    aclDestroyTensor(tDnW); aclDestroyTensor(tDnAux); aclDestroyTensor(tDnScale); aclDestroyTensor(tXScale);
    aclDestroyTensor(tGl); aclDestroyTensor(tGuW4); aclDestroyTensor(tDnW4); aclDestroyTensor(tOut);
    aclDestroyTensor(tIntermediateScale);
    for (auto& b : bufs) aclrtFree(b.ptr);
    if (ws) aclrtFree(ws);
    if (devOut) aclrtFree(devOut);
    if (devIntermediateScale) aclrtFree(devIntermediateScale);
    if (stream) aclrtDestroyStream(stream);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();

    return latencies;
}
} // namespace

int main(int argc, char* argv[]) {
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0] << " <device_id> <warmup> <test_iters> <input_dir> <output_dir> [swiglu_variant]" << std::endl;
        return 2;
    }
    try {
        int32_t deviceId = std::stoi(argv[1]);
        int warmup = std::stoi(argv[2]);
        int testIters = std::stoi(argv[3]);
        if (warmup < 0 || testIters < 1) throw std::runtime_error("warmup>=0, test_iters>=1");
        const InputCase data = LoadCase(fs::absolute(argv[4]));
        int64_t variant = 0;
        size_t parsed;
        if (argc == 7) {
            variant = std::stoll(argv[6], &parsed);
            if (parsed != std::string(argv[6]).size() || variant < 0 || variant > 2)
                throw std::runtime_error("swiglu_variant must be 0, 1 or 2");
        }
        std::cout << "E=" << data.e << " M=" << data.m << " K=" << data.k << " N=" << data.n << " D=" << data.d
                  << " warmup=" << warmup << " test=" << testIters << " variant=" << variant << std::endl;
        std::vector<double> lat = RunBench(data, deviceId, fs::absolute(argv[5]), variant, warmup, testIters);
        double mn = *std::min_element(lat.begin(), lat.end());
        double mx = *std::max_element(lat.begin(), lat.end());
        double mean = std::accumulate(lat.begin(), lat.end(), 0.0) / lat.size();
        double sq = 0; for (double v : lat) sq += (v - mean) * (v - mean);
        double stddev = std::sqrt(sq / lat.size());
        std::cout << "min=" << mn << "us max=" << mx << "us mean=" << mean << "us std=" << stddev << "us" << std::endl;
        for (double v : lat) std::cout << "iter " << v << "us" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 2;
    }
}
