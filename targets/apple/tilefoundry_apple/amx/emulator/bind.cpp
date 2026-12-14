#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/string.h>

#include <cstddef>
#include <cstdint>

extern "C" {
int amx_emulate(const char *mnemonic, uint32_t generation, uint64_t operand,
                uint8_t *state_bytes, uint8_t *memory, size_t memory_size);
uint64_t amx_parse_writemask(uint32_t value, uint32_t group,
                             uint32_t mask_bits);
size_t amx_state_size(void);
}

namespace {

uint8_t *bytes(tvm::ffi::TensorView t, const char *what) {
    DLDataType u8{kDLUInt, 8, 1};
    TVM_FFI_ICHECK(t.dtype() == u8 && t.ndim() == 1 && t.IsContiguous())
        << what << " must be a contiguous 1-D u8 tensor";
    return static_cast<uint8_t *>(t.data_ptr());
}

/** Update the register and memory images in place.
 * The operand word uses the signed int64 representation required by tvm-ffi.
 */
void emulate(tvm::ffi::String mnemonic, int64_t generation, int64_t operand,
             tvm::ffi::TensorView state, tvm::ffi::TensorView memory) {
    uint8_t *s = bytes(state, "state");
    uint8_t *m = bytes(memory, "memory");
    TVM_FFI_ICHECK(static_cast<size_t>(state.size(0)) == amx_state_size())
        << "state must hold " << amx_state_size() << " bytes";
    uint32_t c_generation = generation >= 0 && generation <= UINT32_MAX
                                ? static_cast<uint32_t>(generation)
                                : 0;
    int rc = amx_emulate(mnemonic.c_str(), c_generation,
                         static_cast<uint64_t>(operand), s, m,
                         static_cast<size_t>(memory.size(0)));
    if (rc == -1)
        TVM_FFI_THROW(ValueError)
            << "AMX emulator: unknown instruction " << mnemonic
            << " or generation " << generation;
    if (rc == -2)
        TVM_FFI_THROW(IndexError)
            << "AMX emulator: " << mnemonic
            << " reads or writes outside the memory image";
}

int64_t parse_writemask(int64_t value, int64_t group, int64_t mask_bits) {
    return static_cast<int64_t>(amx_parse_writemask(
        static_cast<uint32_t>(value), static_cast<uint32_t>(group),
        static_cast<uint32_t>(mask_bits)));
}

}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(emulate, emulate);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(parse_writemask, parse_writemask);
