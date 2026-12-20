#pragma once
#include <cstddef>
#include <cstdint>

// Synchronous, non-overlapping, caller-owned arrays: 33 * count little-endian
// input bytes and count output bytes. No pointer survives the call.
// Success = 0. Otherwise discard all output. A positive index is 1-based,
// SIZE_MAX indicates an invalid buffer or internal failure.
extern "C" std::size_t qfe_ticks_scan_v1(const std::uint8_t* data, std::size_t count,
                                         std::uint8_t* output) noexcept;

// Retained for callers built against the original v1 header.
extern "C" std::size_t quant_ticks_scan_v1(const std::uint8_t* data, std::size_t count,
                                           std::uint8_t* output) noexcept;
