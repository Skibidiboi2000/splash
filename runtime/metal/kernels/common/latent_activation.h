#pragma once
#include <metal_stdlib>

// NemoChonk's squared ReLU, its input clamped smoothly to 16.
inline float clamped_square(float x) {
  const float value = 16.0f * metal::precise::tanh(metal::max(0.0f, x) / 16.0f);
  return value * value;
}
