#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

/** @brief A constant tensor in the entry's ordered input table. */
struct AneWeight {
    const char *name;
    const int64_t *shape;
    int rank;
    size_t size;
};

/** @brief A byte window of an input tensor. */
struct AneWeightWindow {
    size_t tensor;
    size_t offset;
    size_t size;
};

/** @brief One dimension of the fixed-layout coefficient copy. */
struct AnePackingAxis {
    size_t extent;
    size_t source_step;
    size_t destination_step_bits;
};

/** @brief One fixed-layout coefficient or bias copy, in destination order. */
struct AnePackingNest {
    const AnePackingAxis *axes;
    size_t rank;
    size_t source;
    size_t destination_bit;
};

/** @brief One sparse pass, including its padded slot count per input. */
struct AneSparsePass {
    size_t first_output;
    size_t output_count;
    size_t slots_per_input;
};

/** @brief The inputs, lane headers and copy plan for one coefficient block. */
struct AneCoefficientBlock {
    AneWeightWindow weights;
    AneWeightWindow bias;
    AneWeightWindow palette_source;
    const uint8_t *lut;
    size_t lut_size;
    size_t palette_size;
    unsigned palette_bits;
    size_t lanes;
    size_t stride;
    const AnePackingNest *weight_nests;
    size_t weight_nest_count;
    const AnePackingNest *bias_nests;
    size_t bias_nest_count;
    const AneSparsePass *sparse_passes;
    size_t sparse_pass_count;
    size_t inputs;
    const size_t *sparse_columns;
    size_t sparse_column_count;
    size_t max_sparse_lane;
};

enum class AnePatchValue { block_base, lane_offset, lane_size, lane_address };

/** @brief A weight-dependent field in the compiled image prefix. */
struct AneCoefficientPatch {
    size_t offset;
    size_t width;
    AnePatchValue value;
    size_t block;
    size_t lane;
    uint64_t addend;
};

/** @brief Image size fields and sparse compiler banner boundaries. */
struct AneImageLayout {
    size_t kernel_size_offset;
    size_t kernel_file_offset;
    size_t kernel_vm_span_offset;
    size_t kernel_file_span_offset;
    size_t minimum_kernel_span;
    size_t page;
    size_t text_offset;
    size_t metadata_end;
    size_t banner;
    size_t digits_start;
    size_t digits_end;
    size_t banner_end;
    size_t command_end;
    size_t command_size_offset;
    size_t symbol_offset_field;
    size_t string_offset_field;
    size_t relocation_offset_field;
    const size_t *mapped_offset_fields;
    const uint8_t *mapped_offset_widths;
    size_t mapped_offset_count;
};

/** @brief Versioned, immutable data emitted with a compiled entry. */
struct AneCoefficientPlan {
    unsigned version;
    const AneWeight *weights;
    size_t weight_count;
    const AneCoefficientBlock *blocks;
    size_t block_count;
    const AneCoefficientPatch *patches;
    size_t patch_count;
    AneImageLayout image;
};

using AneBytes = std::vector<uint8_t>;

/** @brief Pack weights and apply the image's weight-dependent metadata. */
AneBytes ane_pack_image(const AneCoefficientPlan &plan, const uint8_t *prefix,
                        size_t prefix_size,
                        const std::vector<AneBytes> &weights);

/** @brief Admit only cached images whose non-coefficient bytes match the plan.
 */
AneBytes ane_accept_image(const AneCoefficientPlan &plan, const uint8_t *prefix,
                          size_t prefix_size, const uint8_t *image,
                          size_t image_size);
