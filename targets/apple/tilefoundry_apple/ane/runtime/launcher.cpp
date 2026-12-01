#include "tilefoundry/runtime/ane/launcher.h"

#include <CoreFoundation/CoreFoundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <limits>
#include <memory>
#include <map>
#include <mutex>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <IOSurface/IOSurface.h>
#include <Security/Security.h>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <string>
#include <sys/sysctl.h>
#include <tvm/ffi/container/array.h>
#include <vector>

extern "C" void *objc_autoreleasePoolPush(void);
extern "C" void objc_autoreleasePoolPop(void *);

namespace {

const char *const FRAMEWORK =
    "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/"
    "AppleNeuralEngine";
const char *const CACHE_ROOT = "/Library/Caches/com.apple.aned";
/** @brief The two digests that follow the image digest in a cache key; they are
 * fixed for an image with no separate weight file and no compile options. */
const char *const KEY_SUFFIX =
    "_DF3F619804A92FDB4057192DC43DD748EA778ADC52BC498CE80524C014B81119"
    "_E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855";
const unsigned QOS = 21;
const size_t SURFACE_ALIGN = 0x4000;

template <class Result, class... Args>
Result send(id receiver, const char *selector, Args... args) {
    return ((Result(*)(id, SEL, Args...))objc_msgSend)(
        receiver, sel_registerName(selector), args...);
}

id class_named(const char *name) { return (id)objc_getClass(name); }

struct Pool {
    void *token = objc_autoreleasePoolPush();
    ~Pool() { objc_autoreleasePoolPop(token); }
};

template <class Ref> struct Owned {
    Ref ref;
    explicit Owned(Ref ref) : ref(ref) {}
    Owned(const Owned &) = delete;
    Owned &operator=(const Owned &) = delete;
    ~Owned() {
        if (ref)
            CFRelease(ref);
    }
};

CFStringRef text(const std::string &value) {
    return CFStringCreateWithCString(nullptr, value.c_str(),
                                     kCFStringEncodingUTF8);
}

CFNumberRef number(int64_t value) {
    return CFNumberCreate(nullptr, kCFNumberSInt64Type, &value);
}

std::string utf8(CFStringRef value) {
    char buffer[256] = {0};
    CFStringGetCString(value, buffer, sizeof buffer, kCFStringEncodingUTF8);
    return buffer;
}

/** The signing identifier of the running executable, which names its cache. */
std::string signing_identifier() {
    SecCodeRef self = nullptr;
    if (SecCodeCopySelf(kSecCSDefaultFlags, &self) != errSecSuccess)
        return "";
    Owned<SecCodeRef> code(self);
    CFDictionaryRef fields = nullptr;
    if (SecCodeCopySigningInformation((SecStaticCodeRef)self,
                                      kSecCSDefaultFlags,
                                      &fields) != errSecSuccess)
        return "";
    Owned<CFDictionaryRef> info(fields);
    auto name =
        (CFStringRef)CFDictionaryGetValue(fields, kSecCodeInfoIdentifier);
    return name ? utf8(name) : "";
}

std::string os_build() {
    char build[64] = {0};
    size_t size = sizeof build;
    if (sysctlbyname("kern.osversion", build, &size, nullptr, 0) != 0)
        return "";
    return build;
}

size_t element_bytes(const TensorDesc &desc) {
    if (std::strcmp(desc.dtype, "f16") == 0)
        return 2;
    if (std::strcmp(desc.dtype, "f32") == 0)
        return 4;
    return 0;
}

IOSurfaceRef make_surface(size_t bytes) {
    const void *keys[] = {kIOSurfaceWidth,           kIOSurfaceHeight,
                          kIOSurfaceBytesPerElement, kIOSurfaceBytesPerRow,
                          kIOSurfaceAllocSize,       kIOSurfacePixelFormat};
    Owned<CFNumberRef> size(number((int64_t)bytes)), one(number(1)),
        zero(number(0));
    const void *values[] = {size.ref, one.ref,  one.ref,
                            size.ref, size.ref, zero.ref};
    Owned<CFDictionaryRef> properties(CFDictionaryCreate(
        nullptr, keys, values, 6, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks));
    return IOSurfaceCreate(properties.ref);
}

bool matches_surface(const TensorDesc &desc, IOSurfaceRef surface) {
    const size_t bytes = IOSurfaceGetAllocSize(surface);
    const size_t width = IOSurfaceGetWidth(surface);
    const auto base = reinterpret_cast<uintptr_t>(IOSurfaceGetBaseAddress(surface));
    return desc.storage_bytes && bytes >= desc.storage_bytes &&
           bytes % SURFACE_ALIGN == 0 && base && base % SURFACE_ALIGN == 0 &&
           IOSurfaceGetPlaneCount(surface) == 0 &&
           IOSurfaceGetHeight(surface) == 1 &&
           IOSurfaceGetPixelFormat(surface) == 0 &&
           IOSurfaceGetBytesPerElement(surface) == 1 &&
           width >= desc.storage_bytes && IOSurfaceGetBytesPerRow(surface) == width &&
           width <= bytes;
}

bool same_geometry(const TensorDesc &a, const TensorDesc &b) {
    return a.storage_bytes == b.storage_bytes && std::strcmp(a.dtype, b.dtype) == 0 &&
           std::memcmp(a.shape, b.shape, sizeof a.shape) == 0 &&
           std::memcmp(a.strides, b.strides, sizeof a.strides) == 0;
}

bool matches(const TensorDesc &desc, const DLTensor *tensor) {
    return ane_check_tensor(tensor, desc.host_shape, desc.ndim,
                            8 * element_bytes(desc), false);
}

/** Whether a host tensor holds its elements densely in row-major order. */
bool dense(const TensorDesc &desc, const DLTensor &tensor) {
    int64_t step = 1;
    for (int axis = tensor.ndim - 1; axis >= 0; --axis) {
        if (tensor.strides && desc.host_shape[axis] > 1 &&
            tensor.strides[axis] != step)
            return false;
        step *= desc.host_shape[axis];
    }
    return true;
}

/** Copy every element between a DLPack tensor and its declared surface.
 *
 * A dense host tensor moves one row of W elements per copy when the surface
 * keeps W contiguous, and the whole map in one copy when the surface is dense
 * too; any other host layout moves element by element. Padding between surface
 * rows is left as it is.
 */
bool transfer(const TensorDesc &desc, DLTensor &tensor, IOSurfaceRef surface,
              bool to_surface) {
    const size_t width = element_bytes(desc);
    const int64_t *shape = desc.shape, *strides = desc.strides;
    const int64_t count = shape[0] * shape[1] * shape[2] * shape[3];
    auto *host = (uint8_t *)tensor.data + tensor.byte_offset;
    if (IOSurfaceLock(surface, to_surface ? 0 : kIOSurfaceLockReadOnly,
                      nullptr) != kIOReturnSuccess)
        return false;
    auto *device = (uint8_t *)IOSurfaceGetBaseAddress(surface);
    if (!device) {
        IOSurfaceUnlock(surface, to_surface ? 0 : kIOSurfaceLockReadOnly,
                        nullptr);
        return false;
    }
    auto copy = [&](int64_t from, int64_t to, int64_t elements) {
        uint8_t *a = host + from * width, *b = device + to * width;
        std::memcpy(to_surface ? b : a, to_surface ? a : b, elements * width);
    };
    if (dense(desc, tensor) && strides[3] == 1) {
        const bool flat =
            (shape[2] == 1 || strides[2] == shape[3]) &&
            (shape[1] == 1 || strides[1] == shape[2] * shape[3]) &&
            (shape[0] == 1 || strides[0] == count / shape[0]);
        if (flat)
            copy(0, 0, count);
        else
            for (int64_t row = 0; row < count / shape[3]; ++row)
                copy(row * shape[3],
                     row / (shape[1] * shape[2]) * strides[0] +
                         row / shape[2] % shape[1] * strides[1] +
                         row % shape[2] * strides[2],
                     shape[3]);
    } else {
        int64_t step = 1, dense_strides[4];
        for (int axis = tensor.ndim - 1; axis >= 0; --axis) {
            dense_strides[axis] = tensor.strides ? tensor.strides[axis] : step;
            step *= desc.host_shape[axis];
        }
        for (int64_t index = 0; index < count; ++index) {
            int64_t from = 0, to = 0, rest = index;
            for (int axis = tensor.ndim - 1; axis >= 0; --axis) {
                from += rest % desc.host_shape[axis] * dense_strides[axis];
                rest /= desc.host_shape[axis];
            }
            rest = index;
            for (int axis = 3; axis >= 0; --axis) {
                to += rest % shape[axis] * strides[axis];
                rest /= shape[axis];
            }
            copy(from, to, 1);
        }
    }
    return IOSurfaceUnlock(surface, to_surface ? 0 : kIOSurfaceLockReadOnly,
                           nullptr) == kIOReturnSuccess;
}

/** @brief The surfaces of one side of a request and their engine objects. */
struct Surfaces {
    std::vector<IOSurfaceRef> surfaces;
    CFMutableArrayRef objects =
        CFArrayCreateMutable(nullptr, 0, &kCFTypeArrayCallBacks);
    CFMutableArrayRef indices =
        CFArrayCreateMutable(nullptr, 0, &kCFTypeArrayCallBacks);

    Surfaces() = default;
    Surfaces(const Surfaces &) = delete;
    Surfaces &operator=(const Surfaces &) = delete;

    /** Add a surface for *desc*, every byte zero when *cleared*. */
    bool add(const TensorDesc &desc, bool cleared) {
        if (!objects || !indices || !desc.storage_bytes ||
            desc.storage_bytes > static_cast<size_t>(INT64_MAX) - SURFACE_ALIGN)
            return false;
        const size_t bytes = (desc.storage_bytes + SURFACE_ALIGN - 1) /
                             SURFACE_ALIGN * SURFACE_ALIGN;
        Owned<IOSurfaceRef> surface(make_surface(bytes));
        if (!surface.ref ||
            IOSurfaceGetAllocSize(surface.ref) < desc.storage_bytes)
            return false;
        if (cleared) {
            if (IOSurfaceLock(surface.ref, 0, nullptr) != kIOReturnSuccess)
                return false;
            std::memset(IOSurfaceGetBaseAddress(surface.ref), 0,
                        IOSurfaceGetAllocSize(surface.ref));
            if (IOSurfaceUnlock(surface.ref, 0, nullptr) != kIOReturnSuccess)
                return false;
        }
        return add(surface.ref);
    }

    bool add(IOSurfaceRef surface) {
        id object = send<id>(class_named("_ANEIOSurfaceObject"),
                             "objectWithIOSurface:", surface);
        if (!append(object))
            return false;
        surfaces.push_back(surface);
        CFRetain(surface);
        return true;
    }

    bool append(CFTypeRef object) {
        if (!objects || !indices || !object)
            return false;
        Owned<CFNumberRef> index(number(CFArrayGetCount(indices)));
        if (!index.ref)
            return false;
        CFArrayAppendValue(objects, object);
        CFArrayAppendValue(indices, index.ref);
        return true;
    }

    ~Surfaces() {
        for (IOSurfaceRef surface : surfaces)
            CFRelease(surface);
        if (objects)
            CFRelease(objects);
        if (indices)
            CFRelease(indices);
    }
};

id make_request(const Surfaces &inputs, const Surfaces &outputs) {
    Owned<CFNumberRef> procedure(number(0));
    if (!procedure.ref)
        return nullptr;
    return send<id>(class_named("_ANERequest"),
                    "requestWithInputs:inputIndices:outputs:"
                    "outputIndices:weightsBuffer:perfStats:procedureIndex:",
                    inputs.objects, inputs.indices, outputs.objects,
                    outputs.indices, (id) nullptr, (id) nullptr, procedure.ref);
}

std::string cache_key(const char *image_hash) {
    return std::string(image_hash) + KEY_SUFFIX;
}

/** The file TILEFOUNDRY_ANE_STAGE_LOG names, opened once, or null. */
FILE *stage_log() {
    static FILE *log = [] {
        const char *path = std::getenv("TILEFOUNDRY_ANE_STAGE_LOG");
        return path ? std::fopen(path, "a") : nullptr;
    }();
    return log;
}

/** Monotonic nanoseconds. */
int64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}

/** @brief One owned image, its optionally loaded model and its request.
 *
 * The first launch creates the input and output surfaces and the request; every
 * later launch copies into and out of the same surfaces.
 */
struct AneProgram {
    const AneEntry *entry;
    std::vector<uint8_t> image;
    id client = nullptr;
    id model = nullptr;
    bool loaded = false;
    std::unique_ptr<Surfaces> sources, results;
    id request = nullptr;
    struct Binding {
        IOSurfaceID id = 0;
        Owned<CFTypeRef> object{nullptr};
        Owned<IOSurfaceRef> surface{nullptr};
    };
    std::vector<Binding> bindings;
    std::unique_ptr<Surfaces> bound_sources, bound_results;
    id bound_request = nullptr;
    CFDictionaryRef options = CFDictionaryCreate(
        nullptr, nullptr, nullptr, 0, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks);

    explicit AneProgram(const AneEntry *entry)
        : entry(entry), image(entry->image, entry->image + entry->image_len),
          bindings(entry->n_inputs + entry->n_outputs) {}

    int unload() noexcept {
        if (!loaded)
            return ANE_OK;
        loaded = false;
        CFErrorRef error = nullptr;
        const bool ok =
            send<BOOL>(client, "unloadModel:options:qos:error:", model, options,
                       QOS, &error);
        return ok ? ANE_OK : ANE_UNLOAD_FAILED;
    }

    /** Create the surfaces and the request once, the inputs zeroed. */
    bool prepare() {
        if (request)
            return true;
        auto inputs = std::make_unique<Surfaces>(),
             outputs = std::make_unique<Surfaces>();
        for (int i = 0; i < entry->n_inputs; ++i)
            if (!inputs->add(entry->io[i], true))
                return false;
        for (int i = 0; i < entry->n_outputs; ++i)
            if (!outputs->add(entry->io[entry->n_inputs + i], false))
                return false;
        id made = make_request(*inputs, *outputs);
        if (!made)
            return false;
        sources = std::move(inputs);
        results = std::move(outputs);
        request = (id)CFRetain(made);
        return true;
    }

    bool complete_bindings(bool allow_io_alias) const {
        const size_t inputs = entry->n_inputs;
        for (size_t i = 0; i < bindings.size(); ++i) {
            if (!bindings[i].id)
                return false;
            for (size_t j = 0; j < i; ++j)
                if (bindings[i].id == bindings[j].id &&
                    (!allow_io_alias || i < inputs || j >= inputs ||
                     !same_geometry(entry->io[i], entry->io[j])))
                    return false;
        }
        return true;
    }

    bool prepare_bound() {
        if (bound_request)
            return true;
        auto inputs = std::make_unique<Surfaces>(),
             outputs = std::make_unique<Surfaces>();
        for (size_t i = 0; i < bindings.size(); ++i) {
            const bool input = i < static_cast<size_t>(entry->n_inputs);
            auto &side = input ? *inputs : *outputs;
            if (!side.append(bindings[i].object.ref))
                return false;
        }
        id made = make_request(*inputs, *outputs);
        if (!made)
            return false;
        bound_sources = std::move(inputs);
        bound_results = std::move(outputs);
        bound_request = (id)CFRetain(made);
        return true;
    }

    bool evaluate(id active_request) {
        CFErrorRef error = nullptr;
        return send<BOOL>(client, "evaluateWithModel:options:request:qos:error:",
                          model, options, active_request, QOS, &error);
    }

    void invalidate_bound() {
        if (bound_request) {
            CFRelease(bound_request);
            bound_request = nullptr;
            bound_sources.reset();
            bound_results.reset();
        }
    }

    ~AneProgram() {
        unload();
        invalidate_bound();
        if (request)
            CFRelease(request);
        if (options)
            CFRelease(options);
        if (model)
            CFRelease(model);
        if (client)
            CFRelease(client);
    }
};

namespace {
std::string image_hash(const AneProgram &program) {
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    size_t offset = 0;
    while (offset < program.image.size()) {
        const auto count = static_cast<CC_LONG>(std::min(
            program.image.size() - offset, static_cast<size_t>(UINT32_MAX)));
        CC_SHA256_Update(&context, program.image.data() + offset, count);
        offset += count;
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &context);
    char hex[2 * CC_SHA256_DIGEST_LENGTH + 1];
    for (size_t i = 0; i < sizeof digest; ++i)
        std::snprintf(hex + 2 * i, 3, "%02X", digest[i]);
    return hex;
}
}

bool ane_check_tensor(const DLTensor *tensor, const int64_t *shape, int ndim,
                      int bits, bool contiguous) {
    if (!tensor || !shape || !tensor->data || !tensor->shape ||
        tensor->ndim != ndim || tensor->device.device_type != kDLCPU ||
        tensor->device.device_id != 0 || tensor->dtype.code != kDLFloat ||
        tensor->dtype.bits != bits || tensor->dtype.lanes != 1 ||
        (bits != 16 && bits != 32))
        return false;
    uint64_t dense = 1, last = 0;
    constexpr uint64_t limit = INT64_MAX;
    for (int axis = ndim - 1; axis >= 0; --axis) {
        if (shape[axis] <= 0 || tensor->shape[axis] != shape[axis])
            return false;
        const int64_t stride = tensor->strides ? tensor->strides[axis] : dense;
        if (stride < 0 || (contiguous && shape[axis] > 1 &&
                           static_cast<uint64_t>(stride) != dense))
            return false;
        const uint64_t extent = shape[axis];
        if (dense > limit / extent ||
            (extent > 1 &&
             static_cast<uint64_t>(stride) > (limit - last) / (extent - 1)))
            return false;
        last += (extent - 1) * stride;
        dense *= extent;
    }
    const uint64_t width = bits / 8;
    if (last >= limit / width ||
        tensor->byte_offset > limit - (last + 1) * width)
        return false;
    return reinterpret_cast<uintptr_t>(tensor->data) <=
           UINTPTR_MAX - tensor->byte_offset - (last + 1) * width;
}

int ane_create(const AneEntry *entry, AneProgram **program) try {
    if (!program || *program || !entry || !entry->image || !entry->image_len ||
        !entry->io || entry->n_inputs < 0 || entry->n_outputs <= 0 ||
        entry->n_inputs > INT32_MAX - entry->n_outputs ||
        entry->n_weights < 0 ||
        (entry->n_weights && (!entry->weights || !entry->coefficient_size)) ||
        ((entry->coefficient_offset || entry->coefficient_size) &&
         (!entry->coefficient_offset || !entry->coefficient_size ||
          entry->coefficient_offset >= entry->image_len ||
          entry->coefficient_size > entry->image_len - entry->coefficient_offset)))
        return ANE_BAD_ARGUMENT;
    *program = new AneProgram(entry);
    return ANE_OK;
} catch (...) {
    return ANE_BAD_ARGUMENT;
}

int ane_set_weight(AneProgram *program, const char *name,
                   const DLTensor *tensor) try {
    if (!program || !name || program->loaded)
        return ANE_BAD_ARGUMENT;
    for (int i = 0; i < program->entry->n_weights; ++i) {
        const auto &weight = program->entry->weights[i];
        if (std::strcmp(name, weight.name) == 0)
            return weight.write(program->image.data() +
                                    program->entry->coefficient_offset,
                                tensor);
    }
    return ANE_BAD_ARGUMENT;
} catch (...) {
    return ANE_BAD_ARGUMENT;
}

int ane_image(const AneProgram *program, const uint8_t **bytes,
              size_t *length) try {
    if (!program || !bytes || !length)
        return ANE_BAD_ARGUMENT;
    *bytes = program->image.data();
    *length = program->image.size();
    return ANE_OK;
} catch (...) {
    return ANE_BAD_ARGUMENT;
}

int ane_cache_path(const AneProgram *program, char *path, size_t capacity) try {
    if (!program || !path)
        return ANE_BAD_ARGUMENT;
    const std::string identifier = signing_identifier(), build = os_build();
    if (identifier.empty() || build.empty())
        return ANE_UNAVAILABLE;
    const std::string full =
        std::string(CACHE_ROOT) + "/" + build + "/InMemoryModelCache/" +
        identifier + "_unsigned/" + cache_key(image_hash(*program).c_str()) +
        "/model.hwx";
    if (full.size() + 1 > capacity)
        return ANE_BAD_ARGUMENT;
    std::memcpy(path, full.c_str(), full.size() + 1);
    return ANE_OK;
} catch (...) {
    return ANE_BAD_ARGUMENT;
}

int ane_load(AneProgram *program) try {
    if (!program || !program->options || program->loaded)
        return ANE_BAD_ARGUMENT;
    if (!dlopen(FRAMEWORK, RTLD_NOW | RTLD_LOCAL))
        return ANE_UNAVAILABLE;
    Pool pool;
    Owned<CFStringRef> key(text(cache_key(image_hash(*program).c_str())));
    id client = send<id>(class_named("_ANEClient"), "sharedConnection");
    if (!client || !key.ref)
        return ANE_UNAVAILABLE;
    if (!send<BOOL>(client, "compiledModelExistsMatchingHash:", key.ref))
        return ANE_NOT_PROVISIONED;
    Owned<CFURLRef> url(CFURLCreateWithFileSystemPath(
        nullptr, key.ref, kCFURLPOSIXPathStyle, false));
    id model = send<id>(class_named("_ANEModel"), "modelAtURL:key:", url.ref,
                        CFSTR(""));
    const void *option_keys[] = {CFSTR("kANEFInMemoryModelIsCachedKey"),
                                 CFSTR("kANEFIsInMemoryModelTypeKey"),
                                 CFSTR("kANEFModelType")};
    const void *option_values[] = {kCFBooleanTrue, key.ref,
                                   CFSTR("kANEFModelMIL")};
    Owned<CFDictionaryRef> options(CFDictionaryCreate(
        nullptr, option_keys, option_values, 3, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks));
    if (!url.ref || !model || !options.ref)
        return ANE_LOAD_FAILED;
    CFErrorRef error = nullptr;
    if (!send<BOOL>(client, "loadModel:options:qos:error:", model, options.ref,
                    QOS, &error))
        return ANE_LOAD_FAILED;
    program->client = (id)CFRetain(client);
    program->model = (id)CFRetain(model);
    program->loaded = true;
    return ANE_OK;
} catch (...) {
    return ANE_LOAD_FAILED;
}

int ane_launch(AneProgram *program, DLTensor **inputs, int n_inputs,
               DLTensor **outputs, int n_outputs) try {
    if (!program || !program->loaded || n_inputs != program->entry->n_inputs ||
        n_outputs != program->entry->n_outputs || (n_inputs && !inputs) ||
        !outputs)
        return ANE_BAD_ARGUMENT;
    const auto *io = program->entry->io;
    for (int i = 0; i < n_inputs; ++i)
        if (!matches(io[i], inputs[i]))
            return ANE_BAD_ARGUMENT;
    for (int i = 0; i < n_outputs; ++i)
        if (!matches(io[n_inputs + i], outputs[i]))
            return ANE_BAD_ARGUMENT;
    Pool pool;
    if (!program->prepare())
        return ANE_EVALUATE_FAILED;
    const int64_t start = now();
    for (int i = 0; i < n_inputs; ++i)
        if (!transfer(io[i], *inputs[i], program->sources->surfaces[i], true))
            return ANE_EVALUATE_FAILED;
    const int64_t copied = now();
    if (!program->evaluate(program->request))
        return ANE_EVALUATE_FAILED;
    const int64_t evaluated = now();
    for (int i = 0; i < n_outputs; ++i)
        if (!transfer(io[n_inputs + i], *outputs[i],
                      program->results->surfaces[i], false))
            return ANE_EVALUATE_FAILED;
    if (FILE *log = stage_log()) {
        std::fprintf(log, "%lld %lld %lld\n", (long long)(copied - start),
                     (long long)(evaluated - copied),
                     (long long)(now() - evaluated));
        std::fflush(log);
    }
    return ANE_OK;
} catch (...) {
    return ANE_EVALUATE_FAILED;
}

int ane_bind_surface(AneProgram *program, int slot, uint32_t surface_id) try {
    if (!program || !program->loaded || slot < 0 ||
        static_cast<size_t>(slot) >= program->bindings.size() || !surface_id)
        return ANE_BAD_ARGUMENT;
    Owned<IOSurfaceRef> candidate(IOSurfaceLookup(surface_id));
    if (!candidate.ref || !matches_surface(program->entry->io[slot], candidate.ref))
        return ANE_BAD_ARGUMENT;
    Pool pool;
    id object = send<id>(class_named("_ANEIOSurfaceObject"), "objectWithIOSurface:",
                         candidate.ref);
    if (!object)
        return ANE_BAD_ARGUMENT;
    auto &binding = program->bindings[slot];
    program->invalidate_bound();
    Owned<CFTypeRef> retained(CFRetain(object));
    std::swap(binding.object.ref, retained.ref);
    std::swap(binding.surface.ref, candidate.ref);
    binding.id = surface_id;
    return ANE_OK;
} catch (...) {
    return ANE_BAD_ARGUMENT;
}

int ane_launch_bound(AneProgram *program, bool allow_io_alias) try {
    if (!program || !program->loaded || !program->complete_bindings(allow_io_alias))
        return ANE_BAD_ARGUMENT;
    Pool pool;
    if (!program->prepare_bound())
        return ANE_EVALUATE_FAILED;
    const int64_t start = now();
    if (!program->evaluate(program->bound_request))
        return ANE_EVALUATE_FAILED;
    if (FILE *log = stage_log()) {
        std::fprintf(log, "0 %lld 0\n", (long long)(now() - start));
        std::fflush(log);
    }
    return ANE_OK;
} catch (...) {
    return ANE_EVALUATE_FAILED;
}

int ane_destroy(AneProgram **program) try {
    if (!program)
        return ANE_BAD_ARGUMENT;
    std::unique_ptr<AneProgram> owned(*program);
    *program = nullptr;
    return owned ? owned->unload() : ANE_OK;
} catch (...) {
    return ANE_UNLOAD_FAILED;
}

void ane_check_status(int status, const char *operation) {
    if (status != ANE_OK)
        TVM_FFI_THROW(RuntimeError)
            << operation << " returned ANE status " << status;
}

namespace {

struct Programs {
    std::mutex mutex;
    std::map<int64_t, std::unique_ptr<AneProgram>> owned;
    int64_t next = 1;

    /** @brief Find an instance while the caller holds the table lock. */
    AneProgram *find(int64_t token) {
        auto found = owned.find(token);
        if (found == owned.end())
            TVM_FFI_THROW(ValueError) << "invalid ANE instance token " << token;
        return found->second.get();
    }
};

Programs programs;

}

int64_t ane_token_create(const AneEntry *entry) {
    std::lock_guard<std::mutex> lock(programs.mutex);
    if (programs.next == INT64_MAX)
        TVM_FFI_THROW(RuntimeError) << "ANE instance token range exhausted";
    AneProgram *candidate = nullptr;
    ane_check_status(ane_create(entry, &candidate), "ane_create");
    std::unique_ptr<AneProgram> owned(candidate);
    const int64_t token = programs.next++;
    programs.owned.emplace(token, std::move(owned));
    return token;
}

void ane_token_set_weight(int64_t token, tvm::ffi::String name,
                          DLTensor *tensor) {
    std::lock_guard<std::mutex> lock(programs.mutex);
    const int status =
        ane_set_weight(programs.find(token), name.c_str(), tensor);
    if (status == ANE_BAD_ARGUMENT)
        TVM_FFI_THROW(ValueError)
            << "weight " << name
            << " must name a compiled weight of an unloaded instance "
               "and be a contiguous CPU fp16 tensor with the compiled "
               "OIHW or bias shape and bounded offsets, of at most "
               "2**palette_bits distinct values when palettized";
    ane_check_status(status, "ane_set_weight");
}

int ane_token_load(int64_t token) {
    std::lock_guard<std::mutex> lock(programs.mutex);
    return ane_load(programs.find(token));
}

tvm::ffi::Bytes ane_token_image(int64_t token) {
    std::lock_guard<std::mutex> lock(programs.mutex);
    const uint8_t *bytes = nullptr;
    size_t length = 0;
    ane_check_status(ane_image(programs.find(token), &bytes, &length),
                     "ane_image");
    return tvm::ffi::Bytes(reinterpret_cast<const char *>(bytes), length);
}

tvm::ffi::String ane_token_cache_path(int64_t token) {
    std::lock_guard<std::mutex> lock(programs.mutex);
    char path[4096];
    ane_check_status(ane_cache_path(programs.find(token), path, sizeof path),
                     "ane_cache_path");
    return tvm::ffi::String(path);
}

void ane_token_launch(int64_t token, DLTensor **inputs, int n_inputs,
                      DLTensor **outputs, int n_outputs) {
    std::lock_guard<std::mutex> lock(programs.mutex);
    ane_check_status(
        ane_launch(programs.find(token), inputs, n_inputs, outputs, n_outputs),
        "ane_launch");
}

void ane_token_destroy(int64_t token) {
    if (token == 0)
        return;
    std::lock_guard<std::mutex> lock(programs.mutex);
    programs.find(token);
    auto owned = std::move(programs.owned.at(token));
    programs.owned.erase(token);
    auto *program = owned.release();
    ane_check_status(ane_destroy(&program), "ane_destroy");
}

void ane_register(const char *name, const AneEntry *entry,
                  tvm::ffi::Function launch) {
    using tvm::ffi::Function;
    const std::string prefix(name);
    Function::SetGlobal(prefix, launch, true);
    const Function create = Function::FromTyped([entry]() { return ane_token_create(entry); });
    Function::SetGlobal(prefix + ".create", create, true);
    Function::SetGlobal(prefix + ".set_image",
                        Function::FromTyped([create](Function owner, int64_t token, tvm::ffi::Bytes bytes) {
                            if (!create.same_as(owner))
                                TVM_FFI_THROW(ValueError) << "ANE image belongs to a different entry";
                            std::lock_guard<std::mutex> lock(programs.mutex);
                            auto *program = programs.find(token);
                            const size_t offset = program->entry->coefficient_offset;
                            const size_t size = program->entry->coefficient_size;
                            const auto *image = reinterpret_cast<const uint8_t *>(bytes.data());
                            if (program->loaded || bytes.size() != program->image.size() ||
                                !size || std::memcmp(image, program->entry->image, offset) ||
                                std::memcmp(image + offset + size, program->entry->image + offset + size,
                                            bytes.size() - offset - size))
                                TVM_FFI_THROW(ValueError) << "ANE image differs from the compiled entry outside the coefficient section";
                            std::memcpy(program->image.data() + offset, image + offset, size);
                        }), true);
    Function::SetGlobal(prefix + ".weights", Function::FromTyped([entry]() {
                            tvm::ffi::Array<tvm::ffi::String> names;
                            for (int i = 0; i < entry->n_weights; ++i)
                                names.push_back(entry->weights[i].name);
                            return names;
                        }),
                        true);
    Function::SetGlobal(prefix + ".set_weight",
                        Function::FromTyped(ane_token_set_weight), true);
    Function::SetGlobal(prefix + ".load", Function::FromTyped(ane_token_load),
                        true);
    Function::SetGlobal(prefix + ".cache_path",
                        Function::FromTyped(ane_token_cache_path), true);
    Function::SetGlobal(prefix + ".image", Function::FromTyped(ane_token_image),
                        true);
    Function::SetGlobal(prefix + ".destroy",
                        Function::FromTyped(ane_token_destroy), true);
    Function::SetGlobal(prefix + ".bind_surface",
                        Function::FromTyped([create](Function owner, int64_t token, int slot,
                                                     uint32_t surface_id) {
                            if (!create.same_as(owner))
                                TVM_FFI_THROW(ValueError) << "ANE library does not support external surfaces";
                            std::lock_guard<std::mutex> lock(programs.mutex);
                            ane_check_status(ane_bind_surface(programs.find(token), slot, surface_id),
                                             "ane_bind_surface");
                        }), true);
    Function::SetGlobal(prefix + ".run_bound",
                        Function::FromTyped([create](Function owner, int64_t token, bool allow_io_alias) {
                            if (!create.same_as(owner))
                                TVM_FFI_THROW(ValueError) << "ANE library does not support external surfaces";
                            std::lock_guard<std::mutex> lock(programs.mutex);
                            ane_check_status(ane_launch_bound(programs.find(token), allow_io_alias),
                                             "ane_launch_bound");
                        }), true);
}
