#include "tilefoundry/runtime/ane/coefficients.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

AneBytes read_fixture(const char *path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error(path);
    return AneBytes(std::istreambuf_iterator<char>(stream), {});
}

int run_fixture(const AneCoefficientPlan &plan, int argc, char **argv) {
    const auto prefix = read_fixture(argv[1]);
    const auto expected = read_fixture(argv[2]);
    std::vector<AneBytes> weights;
    for (int index = 3; index < argc; ++index)
        weights.push_back(read_fixture(argv[index]));
    const auto actual =
        ane_pack_image(plan, prefix.data(), prefix.size(), weights);
    if (actual != expected) {
        const auto [a, e] = std::mismatch(actual.begin(), actual.end(),
                                          expected.begin(), expected.end());
        std::cerr << "Image difference at byte " << (a - actual.begin())
                  << "; sizes " << actual.size() << ", " << expected.size()
                  << '\n';
        if (a != actual.end() && e != expected.end())
            std::cerr << unsigned(*a) << " != " << unsigned(*e) << '\n';
        return 1;
    }
    auto cached = ane_accept_image(plan, prefix.data(), prefix.size(),
                                   actual.data(), actual.size());
    if (cached != actual)
        return 2;
    for (size_t offset : {size_t(0), plan.image.kernel_size_offset}) {
        cached[offset] ^= 1;
        try {
            ane_accept_image(plan, prefix.data(), prefix.size(), cached.data(),
                             cached.size());
            return 3;
        } catch (const std::invalid_argument &) {
            cached[offset] ^= 1;
        }
    }
    cached.push_back(0);
    try {
        ane_accept_image(plan, prefix.data(), prefix.size(), cached.data(),
                         cached.size());
        return 4;
    } catch (const std::invalid_argument &) {
        return 0;
    }
}
