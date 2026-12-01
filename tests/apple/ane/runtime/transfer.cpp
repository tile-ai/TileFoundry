#include "launcher.cpp"

#include <cassert>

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

void test_bind() {
    const uint8_t bytes[] = {1};
    const TensorDesc io[] = {
        {"f16", {1, 2, 64, 128}, {16384, 8192, 128, 1}, 32768, 4, {1, 2, 64, 128}},
        {"f16", {1, 2, 64, 128}, {16384, 8192, 128, 1}, 32768, 4, {1, 2, 64, 128}},
        {"f16", {1, 4, 32, 128}, {16384, 4096, 128, 1}, 32768, 4, {1, 4, 32, 128}},
    };
    const AneEntry entry{bytes, sizeof bytes, 0, io, 1, 2, nullptr, 0};
    Owned<IOSurfaceRef> first(make_surface(32768)), second(make_surface(32768)),
        third(make_surface(32768)), small(make_surface(16384));
    Owned<CFNumberRef> width(number(16384)), height(number(2));
    const void *keys[] = {kIOSurfaceWidth, kIOSurfaceHeight};
    const void *values[] = {width.ref, height.ref};
    Owned<CFDictionaryRef> props(CFDictionaryCreate(
        nullptr, keys, values, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks));
    Owned<IOSurfaceRef> wrong_layout(IOSurfaceCreate(props.ref));
    assert(first.ref && second.ref && third.ref && small.ref && wrong_layout.ref);
    const auto a = IOSurfaceGetID(first.ref), b = IOSurfaceGetID(second.ref),
        c = IOSurfaceGetID(third.ref);
    assert(IOSurfaceGetAllocSize(wrong_layout.ref) >= io[0].storage_bytes);
    auto *base = static_cast<uint8_t *>(IOSurfaceGetBaseAddress(first.ref));
    assert(IOSurfaceLock(first.ref, 0, nullptr) == kIOReturnSuccess);
    base[17] = 123;
    assert(IOSurfaceUnlock(first.ref, 0, nullptr) == kIOReturnSuccess);
    AneProgram *program = nullptr;
    assert(ane_create(&entry, &program) == ANE_OK);
    assert(ane_bind_surface(program, 0, a) == ANE_BAD_ARGUMENT);
    program->loaded = true;
    assert(ane_bind_surface(program, -1, a) == ANE_BAD_ARGUMENT);
    assert(ane_bind_surface(program, 3, a) == ANE_BAD_ARGUMENT);
    assert(ane_bind_surface(program, 0, 0) == ANE_BAD_ARGUMENT);
    assert(ane_bind_surface(program, 0, UINT32_MAX) == ANE_BAD_ARGUMENT);
    assert(ane_bind_surface(program, 0, IOSurfaceGetID(small.ref)) == ANE_BAD_ARGUMENT);
    assert(ane_bind_surface(program, 0, IOSurfaceGetID(wrong_layout.ref)) == ANE_BAD_ARGUMENT);
    assert(ane_bind_surface(program, 0, a) == ANE_OK);
    assert(ane_launch_bound(program, false) == ANE_BAD_ARGUMENT);

    assert(ane_bind_surface(program, 1, a) == ANE_OK);
    assert(ane_bind_surface(program, 2, c) == ANE_OK);
    assert(ane_launch_bound(program, false) == ANE_BAD_ARGUMENT);
    assert(program->complete_bindings(true));
    assert(ane_bind_surface(program, 1, c) == ANE_OK);
    assert(ane_launch_bound(program, true) == ANE_BAD_ARGUMENT);
    assert(ane_bind_surface(program, 2, a) == ANE_OK);
    assert(ane_launch_bound(program, true) == ANE_BAD_ARGUMENT);

    assert(ane_bind_surface(program, 1, b) == ANE_OK);
    assert(ane_bind_surface(program, 2, c) == ANE_OK);
    {
        Pool pool;
        assert(program->complete_bindings(false) && program->prepare_bound());
        assert(program->prepare());
    }
    id request = program->request, bound = program->bound_request;
    assert(request && bound && request != bound);
    assert(ane_bind_surface(program, 0, IOSurfaceGetID(small.ref)) == ANE_BAD_ARGUMENT);
    assert(program->bound_request == bound && program->bindings[0].id == a);
    assert(ane_bind_surface(program, 0, a) == ANE_OK);
    assert(program->request == request && program->bound_request == nullptr);
    assert(IOSurfaceLock(first.ref, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess);
    assert(base == IOSurfaceGetBaseAddress(first.ref) && base[17] == 123);
    assert(IOSurfaceUnlock(first.ref, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess);

    // Thread-local autorelease pools above have drained. Only the binding owns b here.
    CFRelease(second.ref);
    second.ref = nullptr;
    {
        Owned<IOSurfaceRef> retained(IOSurfaceLookup(b));
        assert(retained.ref && IOSurfaceGetID(retained.ref) == b);
    }
    program->loaded = false;
    assert(ane_destroy(&program) == ANE_OK && !program);
    Owned<IOSurfaceRef> released(IOSurfaceLookup(b)), surviving(IOSurfaceLookup(a));
    assert(!released.ref && surviving.ref && IOSurfaceGetID(surviving.ref) == a);
}
}

int main(int argc, char **argv) {
    if (!dlopen(FRAMEWORK, RTLD_NOW | RTLD_LOCAL))
        return UNAVAILABLE;
    Pool pool;
    if (argc == 2 && std::strcmp(argv[1], "bind") == 0) {
        test_bind();
        return 0;
    }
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
