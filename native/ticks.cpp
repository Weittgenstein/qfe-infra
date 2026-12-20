#include "ticks.h"
#include <bit>
#include <cstring>
#include <unordered_map>

namespace {
static_assert(std::endian::native == std::endian::little);
constexpr std::size_t width = 33;
enum Status : std::uint8_t { snapshot = 1, apply, gap, wait, stale };

struct Channel {
    std::int64_t high = -1;
    std::int64_t stamp = -1;
    bool live = false;
};

template<class T>
T read(const std::uint8_t* bytes) {
    // Unaligned packed input, no aliasing or struct padding assumptions.
    T value;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}
}

std::size_t qfe_ticks_scan_v1(const std::uint8_t* data, std::size_t count,
                              std::uint8_t* output) noexcept {
    if (count > SIZE_MAX / width || (count && (!data || !output))) {
        return SIZE_MAX;
    }
    try {
        std::unordered_map<std::uint64_t, Channel> channels;
        std::int64_t last_received = -1;
        for (std::size_t i = 0; i < count; ++i) {
            const auto* row = data + width * i;
            const auto key = read<std::uint64_t>(row);  // two uint32 IDs
            const auto sequence = read<std::int64_t>(row + 8);
            const auto exchange = read<std::int64_t>(row + 16);
            const auto received = read<std::int64_t>(row + 24);
            const auto base = row[32];
            if (sequence < 0 || exchange < 0 || received < exchange ||
                received < last_received || base > 1) {
                return i + 1;
            }
            last_received = received;
            auto& state = channels[key];
            if (sequence < state.high || (sequence == state.high && (state.live || !base))) {
                output[i] = stale;
                continue;
            }
            if (exchange < state.stamp) {
                return i + 1;
            }
            // Subtract only when live and strictly advancing, including at INT64_MAX.
            const auto status = base ? snapshot : !state.live ? wait :
                                sequence - state.high == 1 ? apply : gap;
            state = {sequence, exchange, status == snapshot || status == apply};
            output[i] = status;
        }
        return 0;
    } catch (...) {
        return SIZE_MAX;
    }
}

std::size_t quant_ticks_scan_v1(const std::uint8_t* data, std::size_t count,
                                std::uint8_t* output) noexcept {
    return qfe_ticks_scan_v1(data, count, output);
}
