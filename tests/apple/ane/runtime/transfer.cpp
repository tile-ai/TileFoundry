#include "launcher.cpp"

namespace {

const int UNAVAILABLE = 77;

/** 0 when the dense and the strided host tensor move the same bytes both ways.
 */
int compare(const TensorDesc &desc) {
    const int64_t count =
        desc.shape[0] * desc.shape[1] * desc.shape[2] * desc.shape[3];
    std::vector<uint16_t> values(count), wide(2 * count), back(count),
        back_wide(2 * count);
    int64_t shape[4], wide_strides[4], step = 1;
    for (int axis = desc.ndim - 1; axis >= 0; --axis) {
        shape[axis] = desc.host_shape[axis];
        wide_strides[axis] = 2 * step;
        step *= desc.host_shape[axis];
    }
    for (int64_t i = 0; i < count; ++i)
        wide[2 * i] = values[i] = uint16_t(7 * i + 1);
    auto tensor = [&](void *data, int64_t *strides) {
        return DLTensor{data,  {kDLCPU, 0}, desc.ndim, {kDLFloat, 16, 1},
                        shape, strides,     0};
    };
    DLTensor host = tensor(values.data(), nullptr),
             strided = tensor(wide.data(), wide_strides),
             out = tensor(back.data(), nullptr),
             out_strided = tensor(back_wide.data(), wide_strides);
    Surfaces a, b;
    if (!a.add(desc, true) || !b.add(desc, true) || !dense(desc, host) ||
        dense(desc, strided) || !transfer(desc, host, a.surfaces[0], true) ||
        !transfer(desc, strided, b.surfaces[0], true))
        return 2;
    IOSurfaceLock(a.surfaces[0], kIOSurfaceLockReadOnly, nullptr);
    IOSurfaceLock(b.surfaces[0], kIOSurfaceLockReadOnly, nullptr);
    const bool same = std::memcmp(IOSurfaceGetBaseAddress(a.surfaces[0]),
                                  IOSurfaceGetBaseAddress(b.surfaces[0]),
                                  IOSurfaceGetAllocSize(a.surfaces[0])) == 0;
    IOSurfaceUnlock(a.surfaces[0], kIOSurfaceLockReadOnly, nullptr);
    IOSurfaceUnlock(b.surfaces[0], kIOSurfaceLockReadOnly, nullptr);
    if (!transfer(desc, out, a.surfaces[0], false) ||
        !transfer(desc, out_strided, a.surfaces[0], false))
        return 2;
    for (int64_t i = 0; i < count; ++i)
        if (back[i] != values[i] || back_wide[2 * i] != values[i])
            return 1;
    return same ? 0 : 1;
}

}

int main() {
    if (!dlopen(FRAMEWORK, RTLD_NOW | RTLD_LOCAL))
        return UNAVAILABLE;
    Pool pool;
    const TensorDesc layouts[] = {
        {"f16",
         {1, 32, 16, 16},
         {16384, 512, 32, 1},
         32768,
         4,
         {1, 32, 16, 16}},
        {"f16",
         {1, 1280, 12, 128},
         {1966080, 1536, 128, 1},
         3932160,
         4,
         {1, 1280, 12, 128}},
        {"f16", {1, 64, 1, 1}, {2048, 32, 32, 1}, 4096, 4, {1, 64, 1, 1}},
        {"f16", {1, 8, 4, 16}, {1024, 128, 32, 1}, 2048, 2, {32, 16, 0, 0}},
    };
    int failed = 0;
    for (const auto &desc : layouts)
        if (const int status = compare(desc)) {
            std::printf("[%lld, %lld, %lld, %lld] status %d\n",
                        (long long)desc.shape[0], (long long)desc.shape[1],
                        (long long)desc.shape[2], (long long)desc.shape[3],
                        status);
            failed = 1;
        }
    return failed;
}
