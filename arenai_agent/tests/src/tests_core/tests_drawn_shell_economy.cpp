#include <random>
#include <vector>

#include <core/drawn_shell_economy.h>
#include <gtest/gtest.h>

using namespace arenai::agent;

namespace {
    constexpr DrawnShellEconomy ECONOMY{
        .min_initial_shells = 1,
        .max_initial_shells = 19,
        .shells_per_hit = 2,
        .max_shells = 30};
    constexpr int NB_TANKS = 32;
    constexpr int NB_EPISODES = 6000;
}// namespace

TEST(DrawnShellEconomy, GivesEachTankTheRuleAndAReserveWithinTheBounds) {
    std::mt19937 rng(11);

    const auto economies = sample_shell_economies(ECONOMY, NB_TANKS, rng);

    ASSERT_EQ(static_cast<int>(economies.size()), NB_TANKS);
    for (const auto &economy: economies) {
        EXPECT_GE(economy.initial_shells, ECONOMY.min_initial_shells);
        EXPECT_LE(economy.initial_shells, ECONOMY.max_initial_shells);
        EXPECT_EQ(economy.shells_per_hit, ECONOMY.shells_per_hit);
        EXPECT_EQ(economy.max_shells, ECONOMY.max_shells);
    }
}

TEST(DrawnShellEconomy, StartingReserveIsUniformOnTheIntegersOfTheBounds) {
    std::mt19937 rng(11);

    // draws per starting reserve
    std::vector counts(ECONOMY.max_initial_shells + 1, 0);
    for (int episode = 0; episode < NB_EPISODES; episode++)
        for (const auto &economy: sample_shell_economies(ECONOMY, NB_TANKS, rng))
            counts[economy.initial_shells]++;

    constexpr float nb_draws = NB_EPISODES * NB_TANKS;
    constexpr float share = 1.f / 19.f;
    EXPECT_EQ(counts[0], 0);
    for (int shells = ECONOMY.min_initial_shells; shells <= ECONOMY.max_initial_shells; shells++)
        EXPECT_NEAR(static_cast<float>(counts[shells]) / nb_draws, share, 0.003f) << shells;
}

TEST(DrawnShellEconomy, EqualBoundsGiveEveryTankThatReserve) {
    std::mt19937 rng(11);

    for (const auto &economy: sample_shell_economies(
             {.min_initial_shells = 10,
              .max_initial_shells = 10,
              .shells_per_hit = 2,
              .max_shells = 30},
             NB_TANKS, rng))
        EXPECT_EQ(economy.initial_shells, 10);
}
