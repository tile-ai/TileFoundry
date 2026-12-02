#include "tilefoundry/runtime/ane/coefficients.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr size_t lane_alignment = 64;
constexpr size_t mask_slots = 16;

size_t align_up(size_t size, size_t alignment) {
    return (size + alignment - 1) / alignment * alignment;
}

uint64_t read_word(const uint8_t *source, size_t width) {
    uint64_t value = 0;
    for (size_t index = 0; index < width; ++index)
        value |= uint64_t(source[index]) << (8 * index);
    return value;
}

void write_word(uint8_t *destination, size_t width, uint64_t value) {
    for (size_t index = 0; index < width; ++index) {
        destination[index] = static_cast<uint8_t>(value);
        value >>= 8;
    }
    if (value)
        throw std::invalid_argument("ANE coefficient field exceeds its width");
}

void write_bits(uint8_t *destination, size_t bit, unsigned width,
                uint16_t value) {
    const size_t byte = bit / 8;
    const unsigned shift = bit % 8;
    const uint32_t word = uint32_t(value) << shift;
    destination[byte] |= static_cast<uint8_t>(word);
    if (shift + width > 8)
        destination[byte + 1] |= static_cast<uint8_t>(word >> 8);
    if (shift + width > 16)
        destination[byte + 2] |= static_cast<uint8_t>(word >> 16);
}

struct Palette {
    AneBytes bytes;
    std::vector<uint16_t> indices;

    Palette(const AneCoefficientBlock &block, const uint8_t *source)
        : bytes(block.palette_size) {
        if (!block.palette_bits)
            return;
        indices.resize(1 << 16);
        std::array<bool, 1 << 16> seen{};
        for (size_t offset = 0; offset < block.palette_source.size; offset += 2)
            seen[read_word(source + offset, 2)] = true;
        size_t index = 0;
        for (unsigned key = 0; key < seen.size(); ++key) {
            const uint16_t value = key < 0x8000 ? key ^ 0xFFFF : key ^ 0x8000;
            if (!seen[value])
                continue;
            if (index == size_t(1) << block.palette_bits)
                throw std::invalid_argument("ANE weights exceed their palette");
            write_word(bytes.data() + 2 * index, 2, value);
            indices[value] = index++;
        }
    }

    uint16_t encode(uint16_t value) const {
        return indices.empty() ? value : indices[value];
    }
};

const uint8_t *window(const std::vector<AneBytes> &weights,
                      AneWeightWindow input) {
    if (!input.size)
        return nullptr;
    const auto &tensor = weights.at(input.tensor);
    if (input.offset > tensor.size() ||
        input.size > tensor.size() - input.offset)
        throw std::invalid_argument("ANE weight window exceeds its tensor");
    return tensor.data() + input.offset;
}

void copy_nest(const AnePackingAxis *axes, size_t rank, const uint8_t *source,
               uint8_t *destination, size_t bit, unsigned width,
               const Palette *palette) {
    if (rank == 1) {
        for (size_t index = 0; index < axes->extent; ++index) {
            const uint16_t word =
                read_word(source + index * axes->source_step, 2);
            write_bits(destination, bit + index * axes->destination_step_bits,
                       width, palette ? palette->encode(word) : word);
        }
        return;
    }
    for (size_t index = 0; index < axes->extent; ++index) {
        copy_nest(axes + 1, rank - 1, source + index * axes->source_step,
                  destination, bit + index * axes->destination_step_bits, width,
                  palette);
    }
}

void copy_nests(const AnePackingNest *nests, size_t count,
                const uint8_t *source, uint8_t *destination, unsigned width,
                const Palette *palette) {
    for (size_t index = 0; index < count; ++index) {
        const auto &nest = nests[index];
        copy_nest(nest.axes, nest.rank, source + nest.source, destination,
                  nest.destination_bit, width, palette);
    }
}

void copy_header(uint8_t *destination, const AneCoefficientBlock &block,
                 const Palette &palette) {
    if (block.lut_size)
        std::memcpy(destination, block.lut, block.lut_size);
    if (!palette.bytes.empty())
        std::memcpy(destination + block.lut_size, palette.bytes.data(),
                    palette.bytes.size());
}

uint16_t sparse_word(const AneCoefficientBlock &block,
                     const AneSparsePass &pass, size_t first,
                     const uint8_t *weights, size_t slot) {
    const size_t channel = slot / pass.slots_per_input;
    const size_t channel_slot = slot % pass.slots_per_input;
    const size_t phase_stride = std::max(pass.output_count, size_t(2));
    const size_t phase = channel_slot / phase_stride;
    const size_t output = channel_slot % phase_stride;
    if (phase >= block.sparse_column_count || output >= pass.output_count)
        return 0;
    const size_t index = ((first + output) * block.inputs + channel) *
                             block.sparse_column_count +
                         block.sparse_columns[phase];
    return read_word(weights + 2 * index, 2);
}

void pack_sparse_pass(AneBytes &data, const AneCoefficientBlock &block,
                      const AneSparsePass &pass, size_t first,
                      const uint8_t *weights, unsigned width,
                      const Palette &palette) {
    const size_t slots = block.inputs * pass.slots_per_input;
    const size_t length = data.size();
    const size_t payload = length + 3;
    const size_t masks = (slots + mask_slots - 1) / mask_slots;
    data.resize(payload + (masks * mask_slots + slots * width + 7) / 8);
    size_t bit = 0;
    for (size_t start = 0; start < slots; start += mask_slots) {
        uint16_t mask = 0;
        std::array<uint16_t, mask_slots> values;
        size_t count = 0;
        for (size_t slot = 0; slot < std::min(mask_slots, slots - start);
             ++slot) {
            const uint16_t word =
                sparse_word(block, pass, first, weights, start + slot);
            if (word & 0x7FFF) {
                mask |= uint16_t(1) << slot;
                values[count++] = palette.encode(word);
            }
        }
        write_bits(data.data() + payload, bit, mask_slots, mask);
        bit += mask_slots;
        for (size_t index = 0; index < count; ++index) {
            write_bits(data.data() + payload, bit, width, values[index]);
            bit += width;
        }
    }
    const size_t size = (bit + 7) / 8;
    data.resize(payload + size);
    write_word(data.data() + length, 3, size);
}

struct PackedBlock {
    size_t base;
    std::vector<size_t> offsets;
    std::vector<size_t> lengths;
};

void add_lane(PackedBlock &packed, const AneCoefficientBlock &block,
              size_t start, size_t end) {
    const size_t size = end - start;
    if (block.sparse_pass_count && size > block.max_sparse_lane)
        throw std::invalid_argument("ANE sparse lane exceeds its DMA limit for "
                                    "the scheduled output width; "
                                    "schedule smaller output-channel groups");
    packed.offsets.push_back(start - packed.base);
    packed.lengths.push_back(size);
}

PackedBlock pack_block(AneBytes &data, const AneCoefficientBlock &block,
                       const std::vector<AneBytes> &inputs) {
    const auto *weights = window(inputs, block.weights);
    const auto *bias = window(inputs, block.bias);
    const Palette palette(block, window(inputs, block.palette_source));
    const unsigned width = block.palette_bits ? block.palette_bits : 16;
    PackedBlock packed{data.size(), {}, {}};
    if (!block.sparse_pass_count) {
        data.resize(packed.base + block.lanes * block.stride);
        auto *destination = data.data() + packed.base;
        for (size_t lane = 0; lane < block.lanes; ++lane) {
            const size_t base = lane * block.stride;
            copy_header(destination + base, block, palette);
            add_lane(packed, block, packed.base + base,
                     packed.base + base + block.stride);
        }
        copy_nests(block.weight_nests, block.weight_nest_count, weights,
                   destination, width, &palette);
        copy_nests(block.bias_nests, block.bias_nest_count, bias, destination,
                   16, nullptr);
        return packed;
    }
    for (size_t lane = 0; lane < block.lanes; ++lane) {
        const size_t start = data.size();
        data.resize(start + block.lut_size + block.palette_size);
        if (data.size() != start)
            copy_header(data.data() + start, block, palette);
        for (size_t index = 0; index < block.sparse_pass_count; ++index) {
            const auto &pass = block.sparse_passes[index];
            const size_t output =
                pass.first_output * block.lanes + lane * pass.output_count;
            if (bias)
                data.insert(data.end(), bias + 2 * output,
                            bias + 2 * (output + pass.output_count));
            pack_sparse_pass(data, block, pass, output, weights, width,
                             palette);
        }
        data.resize(align_up(data.size(), lane_alignment));
        add_lane(packed, block, start, data.size());
    }
    return packed;
}

size_t skip_bytes(size_t cursor, size_t count, size_t limit) {
    if (cursor > limit || count > limit - cursor)
        throw std::invalid_argument(
            "ANE packed image has a truncated coefficient block");
    return cursor + count;
}

PackedBlock read_block(const uint8_t *data, size_t size, size_t &cursor,
                       const AneCoefficientBlock &block) {
    PackedBlock packed{cursor, {}, {}};
    for (size_t lane = 0; lane < block.lanes; ++lane) {
        const size_t start = cursor;
        if (block.sparse_pass_count) {
            cursor =
                skip_bytes(cursor, block.lut_size + block.palette_size, size);
            for (size_t index = 0; index < block.sparse_pass_count; ++index) {
                const auto &pass = block.sparse_passes[index];
                const size_t bias_size =
                    block.bias.size ? 2 * pass.output_count : 0;
                cursor = skip_bytes(cursor, bias_size + 3, size);
                const size_t slots = block.inputs * pass.slots_per_input;
                const size_t masks = (slots + mask_slots - 1) / mask_slots;
                const unsigned width =
                    block.palette_bits ? block.palette_bits : 16;
                const size_t payload = read_word(data + cursor - 3, 3);
                const size_t maximum = (2 * masks * 8 + slots * width + 7) / 8;
                if (payload < 2 * masks || payload > maximum)
                    throw std::invalid_argument(
                        "ANE packed image has an invalid sparse pass size");
                cursor = skip_bytes(cursor, payload, size);
            }
            cursor = skip_bytes(
                cursor, align_up(cursor, lane_alignment) - cursor, size);
        } else {
            cursor = skip_bytes(cursor, block.stride, size);
        }
        add_lane(packed, block, start, cursor);
    }
    return packed;
}

void patch(AneBytes &image, size_t offset, size_t width, uint64_t value) {
    write_word(image.data() + offset, width, value);
}

void add_to_field(AneBytes &image, size_t offset, size_t width, size_t amount) {
    patch(image, offset, width,
          read_word(image.data() + offset, width) + amount);
}

void resize_banner(AneBytes &prefix, const AneImageLayout &layout,
                   size_t kernel_size) {
    const auto digits = std::to_string(kernel_size);
    const size_t previous = layout.digits_end - layout.digits_start;
    if (digits.size() < previous)
        throw std::invalid_argument(
            "ANE sparse section is smaller than its empty layout");
    const size_t command_end =
        align_up(layout.banner_end + digits.size() - previous - layout.banner,
                 8) +
        layout.banner;
    const size_t growth = command_end - layout.command_end;
    const size_t metadata_end = layout.metadata_end + growth;
    size_t text_offset = layout.text_offset;
    while (text_offset < metadata_end)
        text_offset *= 2;
    if (text_offset > 8 * layout.page)
        throw std::invalid_argument(
            "ANE image metadata does not fit before the text segment");
    const size_t slide = text_offset - layout.text_offset;
    AneBytes banner(prefix.begin() + layout.banner,
                    prefix.begin() + layout.digits_start);
    banner.insert(banner.end(), digits.begin(), digits.end());
    banner.insert(banner.end(), prefix.begin() + layout.digits_end,
                  prefix.begin() + layout.banner_end);
    banner.resize(command_end - layout.banner);
    write_word(banner.data() + 4, 4, banner.size());

    const size_t final_size = prefix.size() + slide;
    prefix.erase(prefix.begin() + layout.banner,
                 prefix.begin() + layout.command_end);
    prefix.insert(prefix.begin() + layout.banner, banner.begin(), banner.end());
    prefix.resize(std::max(prefix.size(), final_size));
    std::memmove(prefix.data() + text_offset,
                 prefix.data() + layout.text_offset + growth,
                 final_size - text_offset);
    prefix.resize(final_size);
    std::fill(prefix.begin() + metadata_end, prefix.begin() + text_offset, 0);
    add_to_field(prefix, layout.command_size_offset, 4, growth);
    add_to_field(prefix, layout.symbol_offset_field + growth, 4, growth);
    add_to_field(prefix, layout.string_offset_field + growth, 4, growth);
    add_to_field(prefix, layout.relocation_offset_field, 4, growth);
    for (size_t index = 0; index < layout.mapped_offset_count; ++index)
        add_to_field(prefix, layout.mapped_offset_fields[index],
                     layout.mapped_offset_widths[index], slide);
}

AneBytes patched_prefix(const AneCoefficientPlan &plan, const uint8_t *prefix,
                        size_t prefix_size,
                        const std::vector<PackedBlock> &blocks,
                        size_t kernel_size) {
    AneBytes image(prefix, prefix + prefix_size);
    const auto &layout = plan.image;
    const size_t span = std::max(layout.minimum_kernel_span,
                                 align_up(kernel_size, layout.page));
    patch(image, layout.kernel_size_offset, 8, kernel_size);
    patch(image, layout.kernel_vm_span_offset, 8, span);
    patch(image, layout.kernel_file_span_offset, 8, span);
    for (size_t index = 0; index < plan.patch_count; ++index) {
        const auto &item = plan.patches[index];
        const auto &block = blocks[item.block];
        uint64_t value = 0;
        switch (item.value) {
        case AnePatchValue::block_base:
            value = block.base;
            break;
        case AnePatchValue::lane_offset:
            value = block.offsets[item.lane];
            break;
        case AnePatchValue::lane_address:
            value = block.base + block.offsets[item.lane];
            break;
        case AnePatchValue::lane_size:
            value = block.lengths[item.lane];
            break;
        }
        patch(image, item.offset, item.width, value + item.addend);
    }
    if (layout.banner)
        resize_banner(image, layout, kernel_size);
    return image;
}

void check_version(const AneCoefficientPlan &plan) {
    if (plan.version != 1)
        throw std::invalid_argument("unsupported ANE coefficient plan version");
}

}

AneBytes ane_pack_image(const AneCoefficientPlan &plan, const uint8_t *prefix,
                        size_t prefix_size,
                        const std::vector<AneBytes> &weights) {
    check_version(plan);
    if (weights.size() != plan.weight_count)
        throw std::invalid_argument("ANE coefficient plan has missing weights");
    for (size_t index = 0; index < weights.size(); ++index) {
        if (weights[index].size() != plan.weights[index].size)
            throw std::invalid_argument(std::string("ANE missing weight ") +
                                        plan.weights[index].name);
    }
    std::vector<PackedBlock> blocks;
    AneBytes kernel;
    for (size_t index = 0; index < plan.block_count; ++index)
        blocks.push_back(pack_block(kernel, plan.blocks[index], weights));
    auto image =
        patched_prefix(plan, prefix, prefix_size, blocks, kernel.size());
    const size_t span = std::max(plan.image.minimum_kernel_span,
                                 align_up(kernel.size(), plan.image.page));
    const size_t offset = image.size();
    image.resize(offset + span);
    std::memcpy(image.data() + offset, kernel.data(), kernel.size());
    return image;
}

AneBytes ane_accept_image(const AneCoefficientPlan &plan, const uint8_t *prefix,
                          size_t prefix_size, const uint8_t *image,
                          size_t image_size) {
    check_version(plan);
    const auto &layout = plan.image;
    const size_t offset = read_word(
        image + skip_bytes(layout.kernel_file_offset, 8, image_size) - 8, 8);
    const size_t size = read_word(
        image + skip_bytes(layout.kernel_size_offset, 8, image_size) - 8, 8);
    const size_t end = skip_bytes(offset, size, image_size);
    std::vector<PackedBlock> blocks;
    size_t cursor = 0;
    for (size_t index = 0; index < plan.block_count; ++index)
        blocks.push_back(
            read_block(image + offset, size, cursor, plan.blocks[index]));
    auto expected = patched_prefix(plan, prefix, prefix_size, blocks, size);
    const size_t span =
        std::max(layout.minimum_kernel_span, align_up(size, layout.page));
    if (cursor != size || expected.size() != offset ||
        span != image_size - offset ||
        std::memcmp(expected.data(), image, offset) ||
        std::any_of(image + end, image + image_size,
                    [](uint8_t byte) { return byte != 0; }))
        throw std::invalid_argument("ANE image differs from the compiled entry "
                                    "outside the coefficient section");
    return AneBytes(image, image + image_size);
}
