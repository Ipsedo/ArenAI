#include <cmath>
#include <random>
#include <tuple>

#include <gtest/gtest.h>
#include <spawn_placement.h>

using namespace arenai::core;

class SpawnPlacementTest : public testing::TestWithParam<std::tuple<int, float, float>> {};

TEST_P(SpawnPlacementTest, PositionsAreSpacedAndInsideTheRectangle) {
    const auto [count, width, height] = GetParam();
    const float min_distance = SPACING_FRACTION * std::sqrt(width * height / count);

    for (unsigned int seed = 0; seed < 20; seed++) {
        std::mt19937 rng(seed);
        const auto positions =
            spaced_positions(count, {.center = {0.f, 0.f}, .width = width, .height = height}, rng);

        ASSERT_EQ(static_cast<int>(positions.size()), count);
        for (int i = 0; i < count; i++) {
            EXPECT_LE(std::abs(positions[i].x), width / 2.f) << seed;
            EXPECT_LE(std::abs(positions[i].y), height / 2.f) << seed;
            for (int j = i + 1; j < count; j++)
                EXPECT_GE(glm::distance(positions[i], positions[j]), min_distance)
                    << seed << " " << i << " " << j;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    SpawnPlacement, SpawnPlacementTest,
    testing::Values(
        std::make_tuple(32, 250.f, 250.f), std::make_tuple(32, 1000.f, 1000.f),
        std::make_tuple(16, 500.f, 500.f), std::make_tuple(8, 600.f, 150.f),
        std::make_tuple(2, 200.f, 200.f), std::make_tuple(1, 100.f, 100.f)));

TEST(SpawnPlacementSeedTest, FixedSeedGivesFixedLayout) {
    constexpr SpawnArea area{.center = {0.f, 0.f}, .width = 550.f, .height = 550.f};
    std::mt19937 rng_a(11), rng_b(11);
    const auto a = spaced_positions(32, area, rng_a);
    const auto b = spaced_positions(32, area, rng_b);

    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); i++) {
        EXPECT_FLOAT_EQ(a[i].x, b[i].x);
        EXPECT_FLOAT_EQ(a[i].y, b[i].y);
    }
}

TEST(SpawnPlacementCenterTest, CenterMovesTheWholeLayout) {
    const glm::vec2 center(700.f, -300.f);
    std::mt19937 rng_a(11), rng_b(11);
    const auto centred =
        spaced_positions(8, {.center = {0.f, 0.f}, .width = 60.f, .height = 90.f}, rng_a);
    const auto moved =
        spaced_positions(8, {.center = center, .width = 60.f, .height = 90.f}, rng_b);

    ASSERT_EQ(centred.size(), moved.size());
    for (size_t i = 0; i < centred.size(); i++) {
        EXPECT_FLOAT_EQ(moved[i].x, centred[i].x + center.x);
        EXPECT_FLOAT_EQ(moved[i].y, centred[i].y + center.y);
    }
}
