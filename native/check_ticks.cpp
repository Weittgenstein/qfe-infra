#include "ticks.h"
#include <array>
#include <cstring>
#include <vector>

static int check(decltype(&qfe_ticks_scan_v1) scan) {
    if (scan(nullptr, 0, nullptr) != 0 || scan(nullptr, 1, nullptr) != SIZE_MAX) {
        return 1;
    }

    // Exercise unaligned rows, simultaneous venue clocks, gap recovery and
    // the largest representable sequence without relying on debug assertions.
    constexpr std::array<std::uint8_t, 9> expected = {4, 1, 1, 3, 4, 5, 1, 2, 5};
    constexpr std::array<std::int64_t, 9> seq = {0, 0, 5, 8, 9, 8, 9, 10, 10};
    constexpr std::array<std::uint8_t, 9> snapshots = {0, 1, 1, 0, 0, 1, 1, 0, 0};
    std::vector<std::uint8_t> rows(33 * expected.size());
    auto out = expected;
    out.fill(0);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        auto* row = rows.data() + 33 * i;
        row[4] = static_cast<std::uint8_t>(i < 2);
        const std::int64_t n = INT64_MAX - 10 + seq[i];
        std::memcpy(row + 8, &n, sizeof(n));
        row[32] = snapshots[i];
    }
    if (scan(rows.data(), out.size(), out.data()) || expected != out) {
        return 2;
    }
    rows.back() = 2;
    if (scan(rows.data(), out.size(), out.data()) != out.size()) {
        return 3;
    }
    return 0;
}

int main() {
    if (const auto error = check(qfe_ticks_scan_v1)) {
        return error;
    }
    return check(quant_ticks_scan_v1);
}
