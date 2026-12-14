#include <cmath>
#include <numbers>

#include <core/firing_solution.h>
#include <gtest/gtest.h>

#include <arenai_model/constants.h>

using namespace arenai;
using namespace arenai::agent;

namespace {
    constexpr double PI = std::numbers::pi;

    double degrees(const double angle) { return angle * PI / 180.; }

    // low ballistic elevation from the origin to (horizontal, height), double precision
    double low_elevation(const double horizontal, const double height) {
        const double v2 = model::SHELL_SPEED * model::SHELL_SPEED;
        const double g = model::GRAVITY;
        return std::atan(
            (v2 - std::sqrt(v2 * v2 - g * (g * horizontal * horizontal + 2. * height * v2)))
            / (g * horizontal));
    }

    glm::vec3 axis(const double yaw, const double elevation) {
        return {
            static_cast<float>(std::cos(elevation) * std::sin(yaw)),
            static_cast<float>(std::sin(elevation)),
            static_cast<float>(std::cos(elevation) * std::cos(yaw))};
    }

    // m, target on +z at distance and height, gun at yaw_error off and laid in elevation
    float miss(const float distance, const float height, const double yaw_error) {
        return FiringSolution(glm::vec3(0.f), {0.f, height, distance})
            .miss(axis(yaw_error, low_elevation(distance, height)));
    }

    // m, target on +z at distance, level, gun laid in yaw and elevation_error off in elevation
    float elevation_miss(const float distance, const double elevation_error) {
        return FiringSolution(glm::vec3(0.f), {0.f, 0.f, distance})
            .miss(axis(0., low_elevation(distance, 0.) + elevation_error));
    }
}// namespace

TEST(FiringSolutionTest, LaidGunMissesByZeroAtAnyDistance) {
    for (const float distance: {10.f, 100.f, 400.f, 1500.f})
        for (const float height: {-20.f, 0.f, 30.f})
            ASSERT_NEAR(miss(distance, height, 0.), 0.f, 5e-2f) << distance << " m";
}

TEST(FiringSolutionTest, LaidGunMissesByZeroFromAnyPivotAndHeading) {
    const glm::vec3 pivot(120.f, 7.f, -40.f);
    const double heading = degrees(-135.);
    const float distance = 300.f;
    const glm::vec3 target = pivot
                             + glm::vec3(
                                 distance * static_cast<float>(std::sin(heading)), -5.f,
                                 distance * static_cast<float>(std::cos(heading)));

    ASSERT_NEAR(
        FiringSolution(pivot, target).miss(axis(heading, low_elevation(distance, -5.))), 0.f,
        1e-2f);
}

TEST(FiringSolutionTest, OneDegreeAtHundredMetresMissesByRangeTimesAngle) {
    ASSERT_NEAR(miss(100.f, 0.f, degrees(1.)), 1.745f, 1e-3f);
    ASSERT_NEAR(elevation_miss(100.f, degrees(1.)), 1.745f, 1e-3f);
}

TEST(FiringSolutionTest, MissIsRangeTimesAngleAtAnyRange) {
    for (const float distance: {20.f, 100.f, 400.f, 1500.f})
        for (const double error: {0.001, 0.01, 0.05})
            ASSERT_NEAR(elevation_miss(distance, error), distance * error, 1e-3f * distance)
                << distance << " m, " << error << " rad";
}

TEST(FiringSolutionTest, GrowsMonotonicallyWithTheError) {
    float previous = miss(100.f, 0.f, 0.);
    for (int step = 1; step <= 60; step++) {
        const float current = miss(100.f, 0.f, degrees(0.1 * step));
        ASSERT_GT(current, previous) << 0.1 * step << " deg";
        previous = current;
    }
}

TEST(FiringSolutionTest, ErrorIsSymmetricAndWrapped) {
    ASSERT_NEAR(miss(60.f, 0.f, degrees(1.5)), miss(60.f, 0.f, degrees(-1.5)), 1e-4f);
    ASSERT_NEAR(miss(60.f, 0.f, degrees(358.5)), miss(60.f, 0.f, degrees(1.5)), 1e-3f);
    ASSERT_NEAR(elevation_miss(60.f, degrees(1.)), elevation_miss(60.f, degrees(-1.)), 1e-4f);
}

TEST(FiringSolutionTest, LevelGunMissesTheDropAtRange) {
    ASSERT_NEAR(
        elevation_miss(1500.f, -low_elevation(1500., 0.)), 1500. * low_elevation(1500., 0.), 1e-1f);
}

TEST(FiringSolutionTest, OutOfRangeTargetMissesByInfinity) {
    ASSERT_TRUE(std::isinf(FiringSolution(glm::vec3(0.f), {0.f, 0.f, 7000.f}).miss(axis(0., 0.))));
}

TEST(FiringSolutionTest, TargetStraightAboveMissesByInfinity) {
    ASSERT_TRUE(
        std::isinf(FiringSolution(glm::vec3(0.f), {0.f, 20.f, 0.f}).miss(axis(0., PI / 2.))));
}
