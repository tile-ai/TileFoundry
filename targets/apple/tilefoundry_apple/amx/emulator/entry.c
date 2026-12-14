/* C entry of the AMX emulator: plain pointers and scalars only, so the C++
 * binding never includes emulate.h. Derived from tests/.../atoms/oracle.c. */
#include "emulate.h"
#include <stddef.h>
#include <string.h>

uint32_t AMX_VER;

#define OPS(X) X(LDX) X(LDY) X(LDZ) X(LDZI) X(STX) X(STY) X(STZ) X(STZI) X(EXTRX) X(EXTRY) \
    X(FMA16) X(FMA32) X(FMA64) X(FMS16) X(FMS32) X(FMS64) X(MAC16) X(MATFP) X(MATINT) X(VECFP) X(VECINT) X(GENLUT)
#define DECL(n) void emulate_AMX_##n(amx_state*, uint64_t);
OPS(DECL)
#define ENTRY(n) {#n, emulate_AMX_##n},
static const struct { const char* name; void (*run)(amx_state*, uint64_t); } ops[] = { OPS(ENTRY) };
enum { OP_COUNT = sizeof(ops) / sizeof(ops[0]), FIRST_NON_TRANSFER = 8 };

/* 0 on success; -1 unknown mnemonic or generation; -2 memory access outside the image. */
int amx_emulate(const char* mnemonic, uint32_t generation, uint64_t operand,
                uint8_t* state_bytes, uint8_t* memory, size_t memory_size) {
    size_t op = 0;
    while (op < OP_COUNT && strcmp(ops[op].name, mnemonic)) ++op;
    if (op == OP_COUNT || generation < 1 || generation > 4) return -1;
    if (op < FIRST_NON_TRANSFER) { /* LD*/ /*ST*: the low 56 bits are an offset into `memory` */
        size_t offset = operand & 0x00ffffffffffffffull, length = 64;
        if (op < 3 && (operand & (1ull << 62)))
            length = (generation >= 2 && (operand & (1ull << 60)) && op < 2) ? 256 : 128;
        if (op >= 4 && op <= 6 && (operand & (1ull << 62))) length = 128;
        if (offset > memory_size || length > memory_size - offset) return -2;
        uintptr_t address = (uintptr_t)(memory + offset);
        if (address >> 56) return -2;
        operand = (operand & 0xff00000000000000ull) | address;
    }
    amx_state state;
    memcpy(&state, state_bytes, sizeof(state));
    fp_env env = fp_env_enter();
    AMX_VER = generation;
    ops[op].run(&state, operand);
    fp_env_leave(env);
    memcpy(state_bytes, &state, sizeof(state));
    return 0;
}

uint64_t amx_parse_writemask(uint32_t value, uint32_t group, uint32_t mask_bits) {
    return parse_writemask(value, group, mask_bits);
}

size_t amx_state_size(void) { return sizeof(amx_state); }
