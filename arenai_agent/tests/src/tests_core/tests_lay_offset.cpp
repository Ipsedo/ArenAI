#include <cmath>
#include <numbers>
#include <random>

#include <core/lay_offset.h>
#include <gtest/gtest.h>

using namespace arenai::agent;

namespace {
    constexpr float TO_DEGREES = 180.f / std::numbers::pi_v<float>;
    constexpr int NB_DRAWS = 200000;
}// namespace

TEST(LayOffset, MagnitudeIsLogUniformBetweenATenthOfADegreeAndAHalfTurn) {
    std::mt19937 rng(11);

    int within_half = 0, within_two = 0, within_ten = 0, positive = 0;
    for (int i = 0; i < NB_DRAWS; i++) {
        const float offset = sample_lay_offset(rng) * TO_DEGREES;
        const float magnitude = std::abs(offset);

        ASSERT_GE(magnitude, 0.1f * (1.f - 1e-4f));
        ASSERT_LE(magnitude, 180.f * (1.f + 1e-4f));

        if (magnitude < 0.5f) within_half++;
        if (magnitude < 2.f) within_two++;
        if (magnitude < 10.f) within_ten++;
        if (offset > 0.f) positive++;
    }

    // ln(bound / 0.1) / ln(1800)
    EXPECT_NEAR(static_cast<float>(within_half) / NB_DRAWS, 0.215f, 0.005f);
    EXPECT_NEAR(static_cast<float>(within_two) / NB_DRAWS, 0.400f, 0.005f);
    EXPECT_NEAR(static_cast<float>(within_ten) / NB_DRAWS, 0.614f, 0.005f);
    EXPECT_NEAR(static_cast<float>(positive) / NB_DRAWS, 0.5f, 0.005f);
}
