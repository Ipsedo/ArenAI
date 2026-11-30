#include <cmath>
#include <numbers>

#include <core/shell_trajectory.h>
#include <gtest/gtest.h>

#include <arenai_model/constants.h>

using namespace arenai;
using namespace arenai::agent;

namespace {
    constexpr float SIGMA = 10.f * std::numbers::pi_v<float> / 180.f;
    // m, as the potential's tank footprint
    constexpr float HALF_WIDTH = 4.f;
    constexpr float HALF_HEIGHT = 2.4f;

    float centred_probability(const float half, const float distance) {
        return std::erf(half / (SIGMA * distance * std::numbers::sqrt2_v<float>) );
    }

    // launch from the origin toward +z, elevated to land on a target at distance on the ground
    ShellTrajectory laid_on(const float distance, const float yaw = 0.f) {
        const float elevation =
            0.5f * std::asin(model::GRAVITY * distance / (model::SHELL_SPEED * model::SHELL_SPEED));
        const glm::vec3 direction(
            std::sin(yaw) * std::cos(elevation), std::sin(elevation),
            std::cos(yaw) * std::cos(elevation));
        return {glm::vec3(0.f), model::SHELL_SPEED * direction};
    }
}// namespace

TEST(ShellTrajectoryTest, LaidShellIsTheCentredProductOfBothAxes) {
    for (const float distance: {30.f, 100.f, 400.f}) {
        const float expected =
            centred_probability(HALF_WIDTH, distance) * centred_probability(HALF_HEIGHT, distance);
        ASSERT_NEAR(
            laid_on(distance).hit_probability({0.f, 0.f, distance}, SIGMA), expected, 1e-4f);
    }
}

TEST(ShellTrajectoryTest, TargetBehindTheMuzzleIsNeverHit) {
    ASSERT_EQ(laid_on(100.f).hit_probability({0.f, 0.f, -100.f}, SIGMA), 0.f);
}

TEST(ShellTrajectoryTest, YawErrorLowersTheProbabilitySymmetrically) {
    const glm::vec3 target(0.f, 0.f, 100.f);
    const float centred = laid_on(100.f).hit_probability(target, SIGMA);
    const float left = laid_on(100.f, 0.1f).hit_probability(target, SIGMA);
    const float right = laid_on(100.f, -0.1f).hit_probability(target, SIGMA);

    ASSERT_LT(left, centred);
    ASSERT_NEAR(left, right, 1e-5f);
}

TEST(ShellTrajectoryTest, UncompensatedDropLowersTheProbability) {
    const glm::vec3 target(0.f, 0.f, 400.f);
    const ShellTrajectory level(glm::vec3(0.f), {0.f, 0.f, model::SHELL_SPEED});

    ASSERT_LT(level.hit_probability(target, SIGMA), laid_on(400.f).hit_probability(target, SIGMA));
}
