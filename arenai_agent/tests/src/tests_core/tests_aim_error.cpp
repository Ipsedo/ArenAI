#include <cmath>
#include <numbers>

#include <core/aim_error.h>
#include <gtest/gtest.h>

#include <arenai_model/constants.h>

using namespace arenai;
using namespace arenai::agent;

namespace {
    constexpr double PI = std::numbers::pi;

    struct Arcs {
        double low;
        double high;
    };

    // ballistic elevations from the origin to (horizontal, height), double precision
    Arcs elevations(const double horizontal, const double height) {
        const double v2 = model::SHELL_SPEED * model::SHELL_SPEED;
        const double g = model::GRAVITY;
        const double root =
            std::sqrt(v2 * v2 - g * (g * horizontal * horizontal + 2. * height * v2));
        return {
            .low = std::atan((v2 - root) / (g * horizontal)),
            .high = std::atan((v2 + root) / (g * horizontal))};
    }

    // heading along +z
    glm::vec3 axis(const double elevation) {
        return {
            0.f, static_cast<float>(std::sin(elevation)), static_cast<float>(std::cos(elevation))};
    }

    const SegmentClearance OPEN = [](glm::vec3, glm::vec3) { return true; };
    const SegmentClearance WALLED = [](glm::vec3, glm::vec3) { return false; };
    // everything under 10 m is blocked
    const SegmentClearance LOW_WALL = [](const glm::vec3 from, const glm::vec3 to) {
        return from.y > 10.f && to.y > 10.f;
    };

    const glm::vec3 PIVOT(0.f, 0.f, 0.f);
    const glm::vec3 TARGET(0.f, 5.f, 300.f);
}// namespace

TEST(AimError, IsZeroAlongTheLowArcWhenItClears) {
    EXPECT_NEAR(aim_error(PIVOT, axis(elevations(300., 5.).low), TARGET, OPEN), 0.f, 1e-4f);
}

TEST(AimError, IsTheAngleToTheLowArc) {
    const auto arcs = elevations(300., 5.);
    EXPECT_NEAR(aim_error(PIVOT, axis(0.), TARGET, OPEN), arcs.low, 1e-4f);
    EXPECT_NEAR(aim_error(PIVOT, axis(PI / 2.), TARGET, OPEN), PI / 2. - arcs.low, 1e-4f);
}

TEST(AimError, FallsBackToTheHighArcWhenTheLowOneIsBlocked) {
    EXPECT_NEAR(aim_error(PIVOT, axis(elevations(300., 5.).high), TARGET, LOW_WALL), 0.f, 1e-4f);
}

TEST(AimError, IsPiWhenNoArcClears) {
    EXPECT_FLOAT_EQ(
        aim_error(PIVOT, axis(elevations(300., 5.).low), TARGET, WALLED),
        std::numbers::pi_v<float>);
}

TEST(AimError, IsPiBeyondRange) {
    // range at 45 degrees: v^2 / g
    const float beyond = 1.1f * model::SHELL_SPEED * model::SHELL_SPEED / model::GRAVITY;
    EXPECT_FLOAT_EQ(
        aim_error(PIVOT, axis(PI / 4.), glm::vec3(0.f, 0.f, beyond), OPEN),
        std::numbers::pi_v<float>);
}

TEST(LowArcDirection, IsTheLowArcLaunchTowardTheTarget) {
    const auto direction = low_arc_direction(PIVOT, TARGET, OPEN);

    ASSERT_TRUE(direction.has_value());
    EXPECT_NEAR(glm::length(*direction), 1.f, 1e-5f);
    EXPECT_NEAR(direction->x, 0.f, 1e-6f);
    EXPECT_NEAR(std::asin(direction->y), elevations(300., 5.).low, 1e-4f);
    EXPECT_NEAR(aim_error(PIVOT, *direction, TARGET, OPEN), 0.f, 1e-4f);
}

TEST(LowArcDirection, IsAbsentWhenTheLowArcIsBlocked) {
    EXPECT_FALSE(low_arc_direction(PIVOT, TARGET, LOW_WALL).has_value());
    EXPECT_FALSE(low_arc_direction(PIVOT, TARGET, WALLED).has_value());
}

TEST(LowArcDirection, IsAbsentBeyondTheShellRange) {
    const float range = model::SHELL_SPEED * model::SHELL_SPEED / model::GRAVITY;
    EXPECT_FALSE(low_arc_direction(PIVOT, glm::vec3(0.f, 0.f, 1.01f * range), OPEN).has_value());
}
