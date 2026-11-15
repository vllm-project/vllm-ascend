// Dynamic raw-file ACLNN harness. Only warmup=0, test_iters=1 are supported.
// Compile with MIXED_W2_W4_INSPECT_ONLY for input validation without CANN.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef MIXED_W2_W4_INSPECT_ONLY
#include "acl/acl.h"
#include "aclnn_mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz.h"
#endif

namespace {
namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;

uint64_t Product(std::initializer_list<uint64_t> factors)
{
    uint64_t value = 1;
    for (uint64_t factor : factors) {
        if (factor && value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / factor) {
            throw std::runtime_error("size/shape product exceeds INT64_MAX");
        }
        value *= factor;
    }
    return value;
}

Bytes ReadFile(const fs::path& path)
{
    const uint64_t size = fs::file_size(path);
    if (size > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        size > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error(path.string() + ": file is too large");
    }
    Bytes bytes(static_cast<size_t>(size));
    std::ifstream stream(path, std::ios::binary);
    if (!stream || (size && !stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size)))) {
        throw std::runtime_error("cannot read complete file: " + path.string());
    }
    return bytes;
}

template <typename T>
T ReadElement(const Bytes& bytes, size_t index)
{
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

    void CheckBytes(const std::string& name, uint64_t expected) const
    {
        if (Data(name).size() != expected) {
            throw std::runtime_error(name + " size " + std::to_string(Data(name).size()) +
                                     " != expected " + std::to_string(expected));
        }
    }
};

uint64_t DivideExact(uint64_t bytes, uint64_t divisor, const char* name)
{
    if (!divisor || !bytes || bytes % divisor) {
        throw std::runtime_error(std::string(name) + ": cannot infer an integral positive dimension");
    }
    return bytes / divisor;
}

InputCase LoadCase(const fs::path& directory)
{
    const uint16_t endianCheck = 1;
    if (*reinterpret_cast<const uint8_t*>(&endianCheck) != 1) {
        throw std::runtime_error("input ABI requires a little-endian host");
    }
    InputCase data;
    for (const char* name : {"input_x.bin", "input_x_scale.bin", "input_gate_up_weight.bin",
                            "input_gate_up_weight_aux.bin", "input_gate_up_norm_scale.bin",
                            "input_down_weight.bin", "input_down_weight_aux.bin", "input_down_norm_scale.bin",
                            "input_group_list.bin", "input_is_gate_up_weight_w4.bin", "input_is_down_weight_w4.bin"}) {
        data.files.emplace(name, ReadFile(directory / name));
    }
    data.e = DivideExact(data.Data("input_group_list.bin").size(), sizeof(int64_t), "groupList");
    if (data.e > 256) {
        throw std::runtime_error("expert count must be 1..256");
    }
    for (size_t i = 0; i < data.e; ++i) {
        const int64_t count = ReadElement<int64_t>(data.Data("input_group_list.bin"), i);
        if (count < 0 || data.m > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - static_cast<uint64_t>(count)) {
            throw std::runtime_error("invalid or overflowing groupList count");
        }
        data.groupList.push_back(count);
        data.m += static_cast<uint64_t>(count);
    }
    data.k = DivideExact(data.Data("input_x.bin").size(), data.m, "X / sum(groupList)");
    data.n = DivideExact(data.Data("input_gate_up_norm_scale.bin").size(), Product({data.e, 8}), "GateUp scale / G");
    data.d = DivideExact(data.Data("input_down_norm_scale.bin").size(), Product({data.e, 8}), "Down scale / G");
    if (data.k % 64 || data.n % 128 || data.d % 32) {
        throw std::runtime_error("K/N/D must be positive multiples of 64/128/32");
    }
    const uint64_t words = (data.e + 31) / 32;
    data.CheckBytes("input_is_gate_up_weight_w4.bin", words * 4);
    data.CheckBytes("input_is_down_weight_w4.bin", words * 4);
    for (size_t word = 0; word < words; ++word) {
        data.gateW4.push_back(ReadElement<uint32_t>(data.Data("input_is_gate_up_weight_w4.bin"), word));
        data.downW4.push_back(ReadElement<uint32_t>(data.Data("input_is_down_weight_w4.bin"), word));
    }
    if (data.e % 32 && ((data.gateW4.back() >> (data.e % 32)) || (data.downW4.back() >> (data.e % 32)))) {
        throw std::runtime_error("unused route bitmap bits must be zero");
    }
    uint64_t gateCount = 0, downCount = 0;
    for (size_t i = 0; i < data.e; ++i) {
        const uint32_t gate = (data.gateW4[i / 32] >> (i % 32)) & 1;
        const uint32_t down = (data.downW4[i / 32] >> (i % 32)) & 1;
        if (gate && !down) {
            throw std::runtime_error("expert " + std::to_string(i) + ": W4+W2 is unsupported");
        }
        gateCount += gate;
        downCount += down;
    }
    const uint64_t hidden = data.n / 2;
    const uint64_t gateBase = Product({data.k, data.n}) / 4;
    const uint64_t downBase = Product({hidden, data.d}) / 4;
    data.CheckBytes("input_gate_up_weight.bin", Product({gateBase, data.e + gateCount}));
    data.CheckBytes("input_down_weight.bin", Product({downBase, data.e + downCount}));
    data.CheckBytes("input_gate_up_weight_aux.bin", Product({data.e, data.k, data.n / 32}));
    data.CheckBytes("input_down_weight_aux.bin", Product({data.e, hidden, data.d / 32}));
    data.CheckBytes("input_x_scale.bin", Product({data.m, data.k / 32}));
    const Bytes& scales = data.Data("input_x_scale.bin");
    if (std::find(scales.begin(), scales.end(), uint8_t{255}) != scales.end()) {
        throw std::runtime_error("input_x_scale.bin contains E8M0 NaN code 255");
    }
    Product({data.m, data.d, 2});
    return data;
}

void Describe(const InputCase& data, int64_t variant = 0)
{
    std::cout << "E/M/K/N/D=" << data.e << '/' << data.m << '/' << data.k << '/' << data.n << '/' << data.d << '\n';
    std::cout << "X=[" << data.m << ',' << data.k << "] E4M3FN; xScale=[" << data.m << ',' << data.k / 64
              << ",2] E8M0; output=[" << data.m << ',' << data.d << "] BF16\n";
    for (size_t i = 0; i < data.e; ++i) {
        const uint32_t gate = (data.gateW4[i / 32] >> (i % 32)) & 1;
        const uint32_t down = (data.downW4[i / 32] >> (i % 32)) & 1;
        std::cout << "expert " << i << ": M_i=" << data.groupList[i] << ", W" << (gate ? 4 : 2)
                  << "+W" << (down ? 4 : 2) << '\n';
    }
    std::cout << "input ABI validation OK; swigluVariant=" << variant << '\n' << std::flush;
}

#ifndef MIXED_W2_W4_INSPECT_ONLY
void CheckStatus(int64_t status, const std::string& operation)
{
    if (status != ACL_SUCCESS) {
        const char* message = aclGetRecentErrMsg();
        throw std::runtime_error(operation + " failed, status=" + std::to_string(status) +
                                 (message ? std::string("; ") + message : ""));
    }
}

class DeviceResources {
public:
    explicit DeviceResources(int32_t device) : deviceId_(device) { tensors_.reserve(12); }
    DeviceResources(const DeviceResources&) = delete;
    DeviceResources& operator=(const DeviceResources&) = delete;

    void Init()
    {
        CheckStatus(aclInit(nullptr), "aclInit");
        initialized_ = true;
        CheckStatus(aclrtSetDevice(deviceId_), "aclrtSetDevice");
        deviceSet_ = true;
        CheckStatus(aclrtCreateStream(&stream_), "aclrtCreateStream");
    }

    aclTensor* Tensor(const Bytes* host, const std::vector<int64_t>& shape, aclDataType dtype,
                      uint64_t bytes, const std::string& name)
    {
        tensors_.push_back({nullptr, nullptr});
        auto& allocation = tensors_.back();
        CheckStatus(aclrtMalloc(&allocation.data, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc " + name);
        if (host) {
            if (host->size() != bytes) {
                throw std::runtime_error("internal Tensor byte mismatch: " + name);
            }
            CheckStatus(aclrtMemcpy(allocation.data, bytes, host->data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                        "H2D " + name);
        } else {
            CheckStatus(aclrtMemset(allocation.data, bytes, 0xFF, bytes), "initialize output sentinel");
        }
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size() - 1; i > 0; --i) {
            strides[i - 1] = static_cast<int64_t>(Product({static_cast<uint64_t>(shape[i]),
                                                         static_cast<uint64_t>(strides[i])}));
        }
        allocation.tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                                            ACL_FORMAT_ND, shape.data(), shape.size(), allocation.data);
        if (!allocation.tensor) {
            throw std::runtime_error("aclCreateTensor failed: " + name);
        }
        return allocation.tensor;
    }

    void* Workspace(uint64_t bytes)
    {
        if (bytes) {
            CheckStatus(aclrtMalloc(&workspace_, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "workspace allocation");
        }
        return workspace_;
    }
    aclrtStream Stream() const { return stream_; }
    void* LastTensorData() const { return tensors_.back().data; }

    ~DeviceResources()
    {
        if (stream_) {
            (void)aclrtSynchronizeStream(stream_);
        }
        for (auto it = tensors_.rbegin(); it != tensors_.rend(); ++it) {
            if (it->tensor) { (void)aclDestroyTensor(it->tensor); }
            if (it->data) { (void)aclrtFree(it->data); }
        }
        if (workspace_) { (void)aclrtFree(workspace_); }
        if (stream_) { (void)aclrtDestroyStream(stream_); }
        if (deviceSet_) { (void)aclrtResetDevice(deviceId_); }
        if (initialized_) { (void)aclFinalize(); }
    }

private:
    struct TensorAllocation { void* data; aclTensor* tensor; };
    int32_t deviceId_;
    bool initialized_ = false, deviceSet_ = false;
    aclrtStream stream_ = nullptr;
    void* workspace_ = nullptr;
    std::vector<TensorAllocation> tensors_;
};

void RunDevice(const InputCase& data, int32_t deviceId, const fs::path& outputDirectory, int64_t variant)
{
    // Preserve existing results: the runner provides a fresh directory for each invocation.
    fs::create_directories(outputDirectory);
    const fs::path outputFile = outputDirectory / "output.bin";
    if (fs::exists(outputFile)) {
        throw std::runtime_error("output.bin already exists; use a fresh output directory");
    }
    DeviceResources resources(deviceId);
    resources.Init();
    auto input = [&](const char* file, std::initializer_list<uint64_t> dims, aclDataType dtype) {
        std::vector<int64_t> shape;
        for (uint64_t dim : dims) { shape.push_back(static_cast<int64_t>(dim)); }
        const auto& host = data.Data(file);
        return resources.Tensor(&host, shape, dtype, host.size(), file);
    };
    auto blob = [&](const char* file) { return input(file, {data.Data(file).size()}, ACL_UINT8); };
    aclTensor* x = input("input_x.bin", {data.m, data.k}, ACL_FLOAT8_E4M3FN);
    aclTensor* gateWeight = blob("input_gate_up_weight.bin");
    aclTensor* gateAux = blob("input_gate_up_weight_aux.bin");
    aclTensor* gateScale = input("input_gate_up_norm_scale.bin", {data.e, data.n}, ACL_UINT64);
    aclTensor* downWeight = blob("input_down_weight.bin");
    aclTensor* downAux = blob("input_down_weight_aux.bin");
    aclTensor* downScale = input("input_down_norm_scale.bin", {data.e, data.d}, ACL_UINT64);
    aclTensor* xScale = input("input_x_scale.bin", {data.m, data.k / 64, 2}, ACL_FLOAT8_E8M0);
    aclTensor* groupList = input("input_group_list.bin", {data.e}, ACL_INT64);
    aclTensor* gateW4 = input("input_is_gate_up_weight_w4.bin", {(data.e + 31) / 32}, ACL_UINT32);
    aclTensor* downW4 = input("input_is_down_weight_w4.bin", {(data.e + 31) / 32}, ACL_UINT32);
    const uint64_t outputBytes = Product({data.m, data.d, 2});
    aclTensor* output = resources.Tensor(nullptr, {static_cast<int64_t>(data.m), static_cast<int64_t>(data.d)},
                                         ACL_BF16, outputBytes, "output");
    void* outputDevice = resources.LastTensorData();
    const uint64_t scaleBytes = Product({data.m, data.n / 64});
    aclTensor* intermediateScale = resources.Tensor(
        nullptr, {static_cast<int64_t>(data.m), static_cast<int64_t>(data.n / 64)},
        ACL_UINT8, scaleBytes, "intermediate_scale");
    void* scaleDevice = resources.LastTensorData();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CheckStatus(aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNzGetWorkspaceSize(
                    x, gateWeight, gateAux, gateScale, downWeight, downAux, downScale, xScale, groupList,
                    gateW4, downW4, variant, output, intermediateScale, &workspaceSize, &executor), "GetWorkspaceSize");
    if (!executor) { throw std::runtime_error("GetWorkspaceSize returned a null executor"); }
    std::cout << "workspaceSize=" << workspaceSize << "; launch once\n" << std::flush;
    // Default nonrepeatable executor: stage 2 consumes it. No explicit destroy or reuse.
    CheckStatus(aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz(
                    resources.Workspace(workspaceSize), workspaceSize, executor, resources.Stream()), "execute");
    executor = nullptr;
    CheckStatus(aclrtSynchronizeStream(resources.Stream()), "synchronize");
    Bytes hostScale(static_cast<size_t>(scaleBytes));
    CheckStatus(aclrtMemcpy(hostScale.data(), scaleBytes, scaleDevice, scaleBytes, ACL_MEMCPY_DEVICE_TO_HOST),
                "D2H intermediate scale");
    if (std::find(hostScale.begin(), hostScale.end(), static_cast<uint8_t>(255)) != hostScale.end()) {
        throw std::runtime_error("nonfinite Gate/Up/SwiGLU intermediate detected");
    }
    Bytes hostOutput(static_cast<size_t>(outputBytes));
    CheckStatus(aclrtMemcpy(hostOutput.data(), outputBytes, outputDevice, outputBytes, ACL_MEMCPY_DEVICE_TO_HOST), "D2H output");
    std::ofstream file(outputFile, std::ios::binary | std::ios::trunc);
    if (!file || !file.write(reinterpret_cast<const char*>(hostOutput.data()), static_cast<std::streamsize>(outputBytes))) {
        throw std::runtime_error("cannot write output: " + outputFile.string());
    }
    file.close();
    if (!file) { throw std::runtime_error("cannot flush output: " + outputFile.string()); }
    std::cout << "wrote " << outputFile << " (" << outputBytes << " bytes, raw BF16)\n";
}
#endif
} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc == 3 && std::string(argv[1]) == "--inspect") {
            Describe(LoadCase(fs::absolute(argv[2])));
            return 0;
        }
        if (argc != 6 && argc != 7) {
            std::cerr << "Usage: " << argv[0] << " device_id 0 1 input_dir output_dir [swiglu_variant]\n"
                      << "       " << argv[0] << " --inspect input_dir\n";
            return 2;
        }
        if (std::string(argv[2]) != "0" || std::string(argv[3]) != "1") {
            throw std::runtime_error("precision harness requires warmup=0 and test_iters=1");
        }
        size_t parsed = 0;
        const std::string deviceArg = argv[1];
        const int64_t deviceId = std::stoll(deviceArg, &parsed);
        if (parsed != deviceArg.size() || deviceId < 0 || deviceId > std::numeric_limits<int32_t>::max()) {
            throw std::runtime_error("device_id must be a nonnegative INT32");
        }
        const InputCase data = LoadCase(fs::absolute(argv[4]));
        int64_t variant = 0;
        if (argc == 7) {
            const std::string variantArg = argv[6];
            variant = std::stoll(variantArg, &parsed);
            if (parsed != variantArg.size() || variant < 0 || variant > 2) {
                throw std::runtime_error("swiglu_variant must be 0, 1 or 2");
            }
        }
        Describe(data, variant);
#ifdef MIXED_W2_W4_INSPECT_ONLY
        throw std::runtime_error("inspect-only build cannot run a device; use --inspect input_dir");
#else
        RunDevice(data, static_cast<int32_t>(deviceId), fs::absolute(argv[5]), variant);
        return 0;
#endif
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 2;
    }
}
