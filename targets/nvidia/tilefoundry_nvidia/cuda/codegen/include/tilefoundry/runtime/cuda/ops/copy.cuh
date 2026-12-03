/// CUDA copy op public entries. Included in-context from runtime.cuh inside
/// namespace tilefoundry::ops.
#pragma once

#include "copy/copy_impl.h"

/// Rebuild a CuTe tensor view from the typed pointer carried by TIR.
template <class TPointer, class TLayout>
CUTE_HOST_DEVICE auto tensor_view(TPointer pointer, TLayout layout) {
    return cute::make_tensor(pointer, layout);
}

/// Copy one projected slice to another. ``SrcBytes`` and ``DstBytes`` are
/// the boundaries codegen proved each operand's first element sits on, 0
/// when it could not.
template <int SrcBytes = 0, int DstBytes = 0, class TSrc, class TDst>
__device__ void copy(TSrc const &src, TDst &dst) {
    copy_impl::Copy<SrcBytes, DstBytes>{}(src, dst);
}

template <class TSrc, class TDst>
__device__ void copy_async(TSrc const &src, TDst &dst) {
    copy_impl::CopyAsync{}(src, dst);
}

/// The boundary, in bytes, ``copy_async`` reads the first element of ``TSrc``
/// on, for a launcher to check before the kernel runs; 0 when it has none.
template <class TSrc, class TDst>
CUTE_HOST_DEVICE constexpr int copy_async_start() {
    return copy_impl::async_start_bytes<TSrc, TDst>();
}

/// What a launcher returns when ``copy_async`` would read the argument
/// ``name`` off the ``bytes`` boundary it reads on. Each copy starts ``offset``
/// bytes past ``pointer`` plus a multiple of ``step``. Null when it starts on
/// the boundary, or when no address the launcher sees can tell.
inline const char *copy_async_misread(char const *name, void const *pointer,
                                      int offset, int step, int bytes) {
    if (bytes == 0 || step % bytes != 0)
        return nullptr;
    const int past = int(
        (reinterpret_cast<std::uintptr_t>(pointer) + std::uintptr_t(offset)) %
        std::uintptr_t(bytes));
    if (past == 0)
        return nullptr;
    thread_local char message[192];
    std::snprintf(message, sizeof message,
                  "argument '%s': copy_async reads it %d bytes past the "
                  "%d byte boundary cp.async needs",
                  name, past, bytes);
    return message;
}

/// ``copy_async_misread`` at the boundary ``copy_async`` reads ``TSrc`` on.
template <class TSrc, class TDst>
const char *copy_async_misread(char const *name, void const *pointer,
                               int offset, int step) {
    return copy_async_misread(name, pointer, offset, step,
                              copy_async_start<TSrc, TDst>());
}

template <class ExecutionMesh, int Bytes, class TSrc, class TDst, class TIndex>
__device__ void copy_async(TSrc const &src, TDst &dst, TIndex const &index) {
    copy_impl::CopyIndexedAsync<ExecutionMesh, false, Bytes>{}(src, dst, index,
                                                               0);
}

template <class ExecutionMesh, int Bytes, class TSrc, class TDst, class TIndex,
          class TFill>
__device__ void copy_async(TSrc const &src, TDst &dst, TIndex const &index,
                           TFill fill) {
    copy_impl::CopyIndexedAsync<ExecutionMesh, true, Bytes>{}(src, dst, index,
                                                              fill);
}
