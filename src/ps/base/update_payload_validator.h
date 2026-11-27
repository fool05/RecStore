#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <stdexcept>
#include <vector>
#include <limits>

#include "ps/base/parameters.h"

namespace recstore {

inline bool ValidateUpdatePayload(std::string_view payload) {
  if (payload.size() < sizeof(int) ||
      payload.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return false;
  }

  int count = 0;
  std::memcpy(&count, payload.data(), sizeof(count));

  if (count <= 0) {
    return false;
  }

  const size_t n = static_cast<size_t>(count);

  if (n > (payload.size() - sizeof(int)) / sizeof(int)) {
    return false;
  }

  const size_t header_bytes = sizeof(int) + n * sizeof(int);
  const size_t data_bytes   = payload.size() - header_bytes;

  size_t previous_end = 0;

  for (size_t i = 0; i < n; ++i) {
    int raw_end = 0;

    std::memcpy(&raw_end,
                payload.data() + sizeof(int) + i * sizeof(int),
                sizeof(raw_end));

    if (raw_end < 0) {
      return false;
    }

    const size_t end = static_cast<size_t>(raw_end);

    if (end <= previous_end || end > data_bytes) {
      return false;
    }

    const size_t item_bytes = end - previous_end;

    if (item_bytes < sizeof(ParameterCompressItem)) {
      return false;
    }

    int dim = 0;

    std::memcpy(&dim,
                payload.data() + header_bytes + previous_end +
                    offsetof(ParameterCompressItem, dim),
                sizeof(dim));

    if (dim <= 0) {
      return false;
    }

    const size_t gradient_bytes = item_bytes - sizeof(ParameterCompressItem);

    if (gradient_bytes % sizeof(float) != 0 ||
        gradient_bytes / sizeof(float) != static_cast<size_t>(dim)) {
      return false;
    }

    previous_end = end;
  }

  return previous_end == data_bytes;
}

// Own typed objects instead of overlaying a Reader on RPC bytes. memcpy also
// supports deliberately unaligned input and starts no typed access in the wire
// buffer. A table update must have a single embedding dimension.
struct DecodedUpdatePayload {
  std::vector<uint64_t> keys;
  std::vector<float> gradients;
  int dim = 0;
};

inline DecodedUpdatePayload DecodeUpdatePayload(std::string_view payload) {
  if (!ValidateUpdatePayload(payload)) {
    throw std::invalid_argument("Invalid UpdateParameter gradients payload");
  }
  int count;
  std::memcpy(&count, payload.data(), sizeof(count));
  const size_t header_bytes = (static_cast<size_t>(count) + 1) * sizeof(int);
  DecodedUpdatePayload decoded;
  size_t start = header_bytes;
  for (int i = 0; i < count; ++i) {
    int dim;
    uint64_t key;
    std::memcpy(&key, payload.data() + start, sizeof(key));
    std::memcpy(&dim,
                payload.data() + start + offsetof(ParameterCompressItem, dim),
                sizeof(dim));
    if (i == 0) {
      decoded.dim = dim;
      decoded.keys.resize(count);
      if (static_cast<size_t>(dim) >
          (payload.size() - header_bytes) / sizeof(float) /
              static_cast<size_t>(count)) {
        throw std::invalid_argument("Mixed update dimensions");
      }
      decoded.gradients.resize(static_cast<size_t>(count) * dim);
    } else if (dim != decoded.dim) {
      throw std::invalid_argument("Mixed update dimensions");
    }
    decoded.keys[i]    = key;
    const size_t bytes = static_cast<size_t>(dim) * sizeof(float);
    std::memcpy(decoded.gradients.data() + static_cast<size_t>(i) * dim,
                payload.data() + start + sizeof(ParameterCompressItem),
                bytes);
    start += sizeof(ParameterCompressItem) + bytes;
  }
  return decoded;
}

} // namespace recstore
