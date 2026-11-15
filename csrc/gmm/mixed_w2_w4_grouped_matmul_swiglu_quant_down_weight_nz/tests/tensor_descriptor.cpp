// SPDX-License-Identifier: Apache-2.0
// Compile the complete production adapter against host-only Torch/ACL doubles.
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

enum aclDataType { ACL_DT_UNDEFINED, ACL_UINT8, ACL_UINT64, ACL_INT64, ACL_UINT32,
                   ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0, ACL_BF16 };
constexpr int ACL_FORMAT_ND = 2;
struct aclTensor {
    std::vector<int64_t> view, storage, strides;
    aclDataType dtype;
    int64_t offset;
    int format;
    void* data;
};
aclTensor* aclCreateTensor(const int64_t* view, uint64_t rank, aclDataType dtype,
                           const int64_t* strides, int64_t offset, int format,
                           const int64_t* storage, uint64_t storageRank, void* data)
{
    return new aclTensor{{view, view + rank}, {storage, storage + storageRank},
                         {strides, strides + rank}, dtype, offset, format, data};
}
#define GET_OP_API_FUNC(name) (&name)
#define TORCH_CHECK(condition, ...) do { if (!(condition)) { throw std::runtime_error(#condition); } } while (false)

namespace c10 {
enum class DeviceType { PrivateUse1 };
struct Device {
    DeviceType type() const { return DeviceType::PrivateUse1; }
    bool operator==(const Device&) const { return true; }
};
}
namespace c10_npu {
struct NPUGuard { explicit NPUGuard(c10::Device) {} };
}
namespace at {
enum class ScalarType { Undefined, Byte, UInt64, Long, UInt32, Float8_e4m3fn, Float8_e8m0fnu, BFloat16 };
constexpr ScalarType kBFloat16 = ScalarType::BFloat16;
constexpr ScalarType kByte = ScalarType::Byte;
struct TensorOptions {
    ScalarType type;
    TensorOptions dtype(ScalarType value) const { return {value}; }
};
struct Tensor {
    std::vector<int64_t> shape, stride;
    ScalarType type;
    int64_t offset = 0;
    bool contiguous = true, base = true;
    uintptr_t address = 0x1000;
    Tensor(std::vector<int64_t> dimensions, ScalarType dtype) : shape(std::move(dimensions)), type(dtype)
    {
        stride.resize(shape.size());
        int64_t current = 1;
        for (size_t i = shape.size(); i > 0; --i) {
            stride[i - 1] = current;
            current *= shape[i - 1];
        }
    }
    const auto& sizes() const { return shape; }
    const auto& strides() const { return stride; }
    int64_t dim() const { return static_cast<int64_t>(shape.size()); }
    int64_t size(size_t index) const { return shape.at(index); }
    ScalarType scalar_type() const { return type; }
    bool is_contiguous() const { return contiguous; }
    c10::Device device() const { return {}; }
    TensorOptions options() const { return {type}; }
    int64_t storage_offset() const { return offset; }
    size_t itemsize() const
    {
        if (type == ScalarType::UInt64 || type == ScalarType::Long) return 8;
        if (type == ScalarType::UInt32) return 4;
        return type == ScalarType::BFloat16 ? 2 : 1;
    }
    void* data_ptr() const { return reinterpret_cast<void*>(address + offset * itemsize()); }
};
Tensor empty(std::initializer_list<int64_t> shape, TensorOptions options) { return {shape, options.type}; }
}
bool IsOpInputBaseFormat(const at::Tensor& tensor) { return tensor.base; }
constexpr aclDataType kATenScalarTypeToAclDataTypeTable[] = {
    ACL_DT_UNDEFINED, ACL_UINT8, ACL_UINT64, ACL_INT64, ACL_UINT32,
    ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0, ACL_BF16};

// The ordinary adapter deliberately models its flat storage dimensions. Every
// operator tensor must select the production DenseNdTensor overload instead.
aclTensor* ConvertType(const at::Tensor& tensor)
{
    int64_t elements = 1;
    for (auto dim : tensor.sizes()) elements *= dim;
    return aclCreateTensor(tensor.sizes().data(), tensor.dim(),
                           kATenScalarTypeToAclDataTypeTable[static_cast<int>(tensor.scalar_type())],
                           tensor.strides().data(), tensor.storage_offset(), ACL_FORMAT_ND,
                           &elements, 1, tensor.data_ptr());
}
int64_t ConvertType(int64_t value) { return value; }
#include "convert_types_under_test.h"

std::vector<std::unique_ptr<aclTensor>> captured;
int64_t capturedVariant = -1;
void KeepDescriptor(aclTensor* value) { captured.emplace_back(value); }
void KeepDescriptor(int64_t value) { capturedVariant = value; }
template <class Tuple>
void CaptureDescriptors(Tuple descriptors)
{
    std::apply([](auto... values) { (KeepDescriptor(values), ...); }, descriptors);
}
#define EXEC_NPU_CMD(name, ...) CaptureDescriptors(ConvertTypes(__VA_ARGS__))

#include "../mixed_w2_w4_grouped_matmul_torch_adpt.h"

void CheckDescriptor(const aclTensor& descriptor, const at::Tensor& tensor)
{
    assert(descriptor.view == tensor.sizes());
    assert(descriptor.storage == tensor.sizes());
    assert(descriptor.strides == tensor.strides());
    assert(descriptor.dtype == kATenScalarTypeToAclDataTypeTable[static_cast<int>(tensor.scalar_type())]);
    assert(descriptor.offset == 0 && descriptor.format == ACL_FORMAT_ND);
    assert(descriptor.data == tensor.data_ptr());
}
void CheckRejected(const at::Tensor& tensor)
{
    bool rejected = false;
    try {
        std::unique_ptr<aclTensor> descriptor(
            vllm_ascend::mixed_w2_w4::ConvertType(vllm_ascend::mixed_w2_w4::DenseNdTensor{tensor}));
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    assert(rejected);
}
int main()
{
    using at::ScalarType;
    using vllm_ascend::mixed_w2_w4::DenseNdTensor;
    // Include aligned views into a larger allocation; the ACL descriptor must
    // point at the view's first element with a zero descriptor offset.
    for (auto shape : {std::vector<int64_t>{64}, {2, 64}, {2, 1, 2}}) {
        for (auto dtype : {ScalarType::Byte, ScalarType::UInt64, ScalarType::Long, ScalarType::UInt32,
                           ScalarType::Float8_e4m3fn, ScalarType::Float8_e8m0fnu, ScalarType::BFloat16}) {
            at::Tensor tensor(shape, dtype);
            tensor.offset = 32 / tensor.itemsize();
            std::unique_ptr<aclTensor> descriptor(vllm_ascend::mixed_w2_w4::ConvertType(DenseNdTensor{tensor}));
            CheckDescriptor(*descriptor, tensor);
        }
    }
    at::Tensor invalid({2, 64}, ScalarType::Byte);
    invalid.contiguous = false;
    CheckRejected(invalid);
    invalid.contiguous = true;
    invalid.base = false;
    CheckRejected(invalid);
    invalid.base = true;
    invalid.offset = 1;
    CheckRejected(invalid);
    invalid.offset = 0;
    invalid.type = ScalarType::Undefined;
    CheckRejected(invalid);

    at::Tensor x({1, 64}, ScalarType::Float8_e4m3fn);
    at::Tensor gateWeight({2048}, ScalarType::Byte), gateAux({256}, ScalarType::Byte);
    at::Tensor gateNorm({1, 128}, ScalarType::UInt64);
    at::Tensor downWeight({512}, ScalarType::Byte), downAux({64}, ScalarType::Byte);
    at::Tensor downNorm({1, 32}, ScalarType::UInt64), xScale({1, 1, 2}, ScalarType::Float8_e8m0fnu);
    at::Tensor counts({1}, ScalarType::Long), gateBitmap({1}, ScalarType::UInt32), downBitmap({1}, ScalarType::UInt32);
    auto [output, intermediate] = vllm_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz(
        x, gateWeight, gateAux, gateNorm, downWeight, downAux, downNorm, xScale,
        counts, gateBitmap, downBitmap, 1);
    const at::Tensor* expected[] = {&x, &gateWeight, &gateAux, &gateNorm, &downWeight, &downAux,
                                    &downNorm, &xScale, &counts, &gateBitmap, &downBitmap, &output, &intermediate};
    assert(captured.size() == 13 && capturedVariant == 1);
    for (size_t index = 0; index < captured.size(); ++index) CheckDescriptor(*captured[index], *expected[index]);
    assert(output.sizes() == std::vector<int64_t>({1, 32}));
    assert(intermediate.sizes() == std::vector<int64_t>({1, 2}));
}
