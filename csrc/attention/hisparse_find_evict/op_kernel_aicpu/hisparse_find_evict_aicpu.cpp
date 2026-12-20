#include "hisparse_find_evict.h"

#include "cpu_context.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "cpu_tensor.h"
#include "status.h"

namespace aicpu {
namespace {
namespace fe = hisparse::fe;

// Tensor ranks and contiguity are checked by the Torch binding. Check the
// storage sizes again here before indexing a request or persistent row.
bool LoadBatch(CpuKernelContext &ctx, fe::Batch &batch)
{
    const auto stage = ctx.GetAttr("stage");
    if (!stage || stage->GetInt() < fe::kFull || stage->GetInt() > fe::kCommitAndSample) {
        return false;
    }

    Tensor *inputs[11];
    for (uint32_t i = 0; i < 11; ++i) {
        inputs[i] = ctx.Input(i);
        const auto expected = i == 1 ? DT_UINT16 : DT_INT32;
        if (!inputs[i] || !inputs[i]->GetData() || !inputs[i]->GetTensorShape() ||
            inputs[i]->GetDataType() != expected) {
            return false;
        }
    }
    for (uint32_t i = 0; i < 5; ++i) {
        const auto *out = ctx.Output(i);
        if (!out || out->GetData() != inputs[i + 6]->GetData() ||
            out->GetDataType() != DT_INT32 || out->NumElements() != inputs[i + 6]->NumElements()) {
            return false;
        }
    }

    const int64_t rows = inputs[0]->GetTensorShape()->GetDimSize(0);
    const int64_t poolRows = inputs[6]->GetTensorShape()->GetDimSize(0);
    if (rows <= 0 || rows > INT32_MAX || poolRows <= 0 || poolRows > INT32_MAX) {
        return false;
    }
    const int64_t pitch = inputs[6]->NumElements() / poolRows;
    const int64_t depth = inputs[7]->NumElements() / poolRows;
    if (pitch <= 0 || pitch > (1 << 21) || depth <= 0 || depth > fe::kPlan || depth % 32 != 0) {
        return false;
    }
    const int64_t sizes[] = {
        rows * fe::kSnapshotWidth, rows * fe::kRoutes * pitch, poolRows * (depth / 32),
        rows * fe::kPlan, rows * fe::kPlan, rows, poolRows * pitch, poolRows * depth,
        poolRows * fe::kStateWidth, poolRows * fe::kCandidates, poolRows};
    for (uint32_t i = 0; i < 11; ++i) {
        if (inputs[i]->NumElements() != sizes[i]) {
            return false;
        }
    }

    auto ints = [&](int i) { return static_cast<int32_t *>(inputs[i]->GetData()); };
    batch = {static_cast<int>(rows), static_cast<int>(poolRows), static_cast<int>(pitch),
             static_cast<int>(depth), static_cast<int>(stage->GetInt()), ints(0),
             static_cast<const uint16_t *>(inputs[1]->GetData()), ints(2), ints(3), ints(4),
             ints(5), ints(6), ints(7), ints(8), ints(9), ints(10)};
    return true;
}

class HisparseFindEvictCpuKernel final : public CpuKernel {
public:
    uint32_t Compute(CpuKernelContext &ctx) override
    {
        fe::Batch batch;
        if (!LoadBatch(ctx, batch)) {
            return KERNEL_STATUS_PARAM_INVALID;
        }
        // Report invalid QLIH plans and FE commit failures via the device
        // task. No synchronous per-group device-to-host status read is needed.
        for (int i = 0; i < batch.rows; ++i) {
            const auto *s = batch.snapshot + static_cast<size_t>(i) * fe::kSnapshotWidth;
            if (s[0] < 0 || (s[0] > 0 && (s[1] < 0 || s[1] >= batch.poolRows))) {
                return KERNEL_STATUS_PARAM_INVALID;
            }
        }
        if (batch.rows == 1) {
            fe::ProcessRow(batch, 0);
        } else {
            auto shard = [&](int64_t begin, int64_t end) {
                for (int64_t b = begin; b < end; ++b) {
                    fe::ProcessRow(batch, b);
                }
            };
            const auto status = CpuKernelUtils::ParallelFor(ctx, batch.rows, 1, shard);
            if (status != KERNEL_STATUS_OK) return status;
        }
        for (int i = 0; i < batch.rows; ++i) {
            const auto *s = batch.snapshot + static_cast<size_t>(i) * fe::kSnapshotWidth;
            if (s[0] > 0 && batch.state[static_cast<size_t>(s[1]) * fe::kStateWidth + 1] != 1) {
                return KERNEL_STATUS_PARAM_INVALID;
            }
        }
        return KERNEL_STATUS_OK;
    }
};

static const char *kernelType = "HisparseFindEvict";
REGISTER_CPU_KERNEL(kernelType, HisparseFindEvictCpuKernel);
}  // namespace
}  // namespace aicpu
