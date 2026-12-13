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

    // m
    constexpr double MISS_WIDTH = 2.;

    double bell(const double miss) {
        return std::exp(-miss * miss / (2. * MISS_WIDTH * MISS_WIDTH));
    }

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

    // target on +z at distance and height, gun at yaw_error off and laid in elevation
    float quality(const float distance, const float height, const double yaw_error) {
        return FiringSolution(glm::vec3(0.f), {0.f, height, distance})
            .aim_quality(axis(yaw_error, low_elevation(distance, height)));
    }

    // target on +z at distance, level, gun laid in yaw and elevation_error off in elevation
    float elevation_quality(const float distance, const double elevation_error) {
        return FiringSolution(glm::vec3(0.f), {0.f, 0.f, distance})
            .aim_quality(axis(0., low_elevation(distance, 0.) + elevation_error));
    }
}// namespace

TEST(FiringSolutionTest, LaidGunIsOneAtAnyDistance) {
    for (const float distance: {10.f, 100.f, 400.f, 1500.f})
        for (const float height: {-20.f, 0.f, 30.f})
            ASSERT_NEAR(quality(distance, height, 0.), 1.f, 1e-5f);
}

TEST(FiringSolutionTest, LaidGunIsOneFromAnyPivotAndHeading) {
    const glm::vec3 pivot(120.f, 7.f, -40.f);
    const double heading = degrees(-135.);
    const float distance = 300.f;
    const glm::vec3 target = pivot
                             + glm::vec3(
                                 distance * static_cast<float>(std::sin(heading)), -5.f,
                                 distance * static_cast<float>(std::cos(heading)));

    ASSERT_NEAR(
        FiringSolution(pivot, target).aim_quality(axis(heading, low_elevation(distance, -5.))), 1.f,
        1e-5f);
}

TEST(FiringSolutionTest, OneWidthMissAtAnyRange) {
    for (const float distance: {20.f, 100.f, 400.f, 1500.f})
        ASSERT_NEAR(elevation_quality(distance, MISS_WIDTH / distance), std::exp(-0.5), 1e-4f)
            << "at " << distance << " m";
}

TEST(FiringSolutionTest, BellOfTheMissAtTheRange) {
    for (const float miss: {0.5f, 1.f, 3.f, 6.f})
        ASSERT_NEAR(elevation_quality(250.f, miss / 250.), bell(miss), 1e-4f) << miss << " m";
}

TEST(FiringSolutionTest, FallsMonotonicallyWithTheError) {
    float previous = quality(100.f, 0.f, 0.);
    for (int step = 1; step <= 60; step++) {
        const float current = quality(100.f, 0.f, degrees(0.1 * step));
        ASSERT_LT(current, previous) << 0.1 * step << " deg";
        previous = current;
    }
}

TEST(FiringSolutionTest, ErrorIsSymmetricAndWrapped) {
    ASSERT_NEAR(quality(60.f, 0.f, degrees(1.5)), quality(60.f, 0.f, degrees(-1.5)), 1e-5f);
    ASSERT_NEAR(quality(60.f, 0.f, degrees(358.5)), quality(60.f, 0.f, degrees(1.5)), 1e-5f);
    ASSERT_NEAR(elevation_quality(60.f, degrees(1.)), elevation_quality(60.f, degrees(-1.)), 1e-5f);
}

TEST(FiringSolutionTest, LevelGunMissesTheDropAtRange) {
    ASSERT_NEAR(
        elevation_quality(1500.f, -low_elevation(1500., 0.)),
        bell(1500. * low_elevation(1500., 0.)), 1e-4f);
}

TEST(FiringSolutionTest, OffTheTargetIsZero) {
    ASSERT_NEAR(quality(80.f, 0.f, PI / 2.), 0.f, 1e-6f);
}

TEST(FiringSolutionTest, OutOfRangeTargetIsZero) {
    ASSERT_EQ(FiringSolution(glm::vec3(0.f), {0.f, 0.f, 7000.f}).aim_quality(axis(0., 0.)), 0.f);
}

TEST(FiringSolutionTest, TargetStraightAboveIsZero) {
    ASSERT_EQ(FiringSolution(glm::vec3(0.f), {0.f, 20.f, 0.f}).aim_quality(axis(0., PI / 2.)), 0.f);
}
