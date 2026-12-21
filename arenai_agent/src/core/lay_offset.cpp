#include "./lay_offset.h"

#include <cmath>
#include <numbers>

namespace arenai::agent {

    namespace {
        constexpr float TO_RADIANS = std::numbers::pi_v<float> / 180.f;
        constexpr float MIN_OFFSET = 0.1f * TO_RADIANS;
        constexpr float MAX_OFFSET = 180.f * TO_RADIANS;
    }// namespace

    float sample_lay_offset(std::mt19937 &rng) {
        const float u = std::uniform_real_distribution<float>(0.f, 1.f)(rng);
        const float magnitude = MIN_OFFSET * std::pow(MAX_OFFSET / MIN_OFFSET, u);
        return std::bernoulli_distribution(0.5)(rng) ? magnitude : -magnitude;
    }

}// namespace arenai::agent
