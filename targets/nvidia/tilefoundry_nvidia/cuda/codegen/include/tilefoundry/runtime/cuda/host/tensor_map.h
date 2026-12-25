/// Host-side CUDA tensor map encoding. Dimensions and strides use elements.
#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace tilefoundry::cuda {

enum class DType { bf16, f16, fp8e4m3, f32, i32, i64 };

inline void encode_tensor_map(CUtensorMap *out, DType dtype, void *pointer,
                              std::initializer_list<uint64_t> dims,
                              std::initializer_list<uint64_t> strides,
                              std::initializer_list<uint32_t> box,
                              int swizzle_bits) {
    using Encoder = decltype(&cuTensorMapEncodeTiled);
    static Encoder encode = [] {
        void *entry = nullptr;
        cudaDriverEntryPointQueryResult query{};
        auto status = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &entry,
                                              cudaEnableDefault, &query);
        if (status != cudaSuccess || query != cudaDriverEntryPointSuccess)
            throw std::runtime_error(
                "cuTensorMapEncodeTiled lookup: runtime code " +
                std::to_string(int(status)) + ", query code " +
                std::to_string(int(query)));
        return reinterpret_cast<Encoder>(entry);
    }();
    CUtensorMapDataType format;
    uint64_t element_bytes;
    switch (dtype) {
    case DType::bf16:
        format = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
        element_bytes = 2;
        break;
    case DType::f16:
        format = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
        element_bytes = 2;
        break;
    case DType::fp8e4m3:
        format = CU_TENSOR_MAP_DATA_TYPE_UINT8;
        element_bytes = 1;
        break;
    case DType::f32:
        format = CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
        element_bytes = 4;
        break;
    case DType::i32:
        format = CU_TENSOR_MAP_DATA_TYPE_INT32;
        element_bytes = 4;
        break;
    case DType::i64:
        format = CU_TENSOR_MAP_DATA_TYPE_INT64;
        element_bytes = 8;
        break;
    }
    std::vector<cuuint64_t> dimensions(dims), byte_strides;
    for (auto stride : strides)
        byte_strides.push_back(stride * element_bytes);
    std::vector<cuuint32_t> boxes(box), element_strides(box.size(), 1);
    constexpr CUtensorMapSwizzle swizzles[] = {
        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
        CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_SWIZZLE_128B};
    auto status = encode(
        out, format, dimensions.size(), pointer, dimensions.data(),
        byte_strides.data() + 1, boxes.data(), element_strides.data(),
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzles[swizzle_bits],
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS)
        throw std::runtime_error("cuTensorMapEncodeTiled driver code " +
                                 std::to_string(int(status)));
}

}
