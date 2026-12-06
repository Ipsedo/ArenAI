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

    // knee profile, theta_c = 15 deg
    double knee(const double error) {
        return 1. - std::log1p(error / degrees(15.)) / std::log1p(PI / degrees(15.));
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

    // profile value of the yaw term when the elevation is laid
    float yaw_term(const double yaw_error) { return 2.f * quality(200.f, 0.f, yaw_error) - 1.f; }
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

TEST(FiringSolutionTest, QuarterTurnOffWithLaidElevation) {
    const float expected = 0.5f * (1.f + 1.f - std::log(7.f) / std::log(13.f));
    ASSERT_NEAR(quality(100.f, 0.f, degrees(90.)), expected, 1e-5f);
    ASSERT_NEAR(0.3f * expected, 0.1862f, 1e-4f);
}

TEST(FiringSolutionTest, YawTermAtTheKnee) {
    ASSERT_NEAR(yaw_term(degrees(15.)), 1.f - std::log(2.f) / std::log(13.f), 1e-5f);
}

TEST(FiringSolutionTest, YawTermFallsMonotonicallyFromOneToZero) {
    ASSERT_NEAR(yaw_term(0.), 1.f, 1e-5f);
    ASSERT_NEAR(yaw_term(PI), 0.f, 1e-5f);
    float previous = yaw_term(0.);
    for (int step = 1; step <= 180; step++) {
        const float current = yaw_term(degrees(step));
        ASSERT_LT(current, previous);
        ASSERT_NEAR(current, knee(degrees(step)), 1e-5f);
        previous = current;
    }
}

TEST(FiringSolutionTest, BehindTheGunIsHalfWithLaidElevation) {
    ASSERT_NEAR(quality(80.f, 0.f, PI), 0.5f, 1e-5f);
}

TEST(FiringSolutionTest, YawErrorIsSymmetricAndWrapped) {
    ASSERT_NEAR(yaw_term(degrees(30.)), yaw_term(degrees(-30.)), 1e-5f);
    ASSERT_NEAR(yaw_term(degrees(340.)), yaw_term(degrees(20.)), 1e-5f);
}

TEST(FiringSolutionTest, ElevationErrorIsSymmetric) {
    const FiringSolution solution(glm::vec3(0.f), {0.f, 0.f, 250.f});
    const double laid = low_elevation(250., 0.);
    const float above = solution.aim_quality(axis(0., laid + degrees(5.)));
    const float below = solution.aim_quality(axis(0., laid - degrees(5.)));
    ASSERT_NEAR(above, below, 1e-5f);
    ASSERT_NEAR(above, 0.5 * (1. + knee(degrees(5.))), 1e-5f);
}

TEST(FiringSolutionTest, LevelGunMissesTheDropAtRange) {
    const FiringSolution solution(glm::vec3(0.f), {0.f, 0.f, 1500.f});
    ASSERT_NEAR(
        solution.aim_quality(axis(0., 0.)), 0.5 * (1. + knee(low_elevation(1500., 0.))), 1e-5f);
}

TEST(FiringSolutionTest, OutOfRangeTargetIsZero) {
    ASSERT_EQ(FiringSolution(glm::vec3(0.f), {0.f, 0.f, 7000.f}).aim_quality(axis(0., 0.)), 0.f);
}

TEST(FiringSolutionTest, TargetStraightAboveIsZero) {
    ASSERT_EQ(FiringSolution(glm::vec3(0.f), {0.f, 20.f, 0.f}).aim_quality(axis(0., PI / 2.)), 0.f);
}
