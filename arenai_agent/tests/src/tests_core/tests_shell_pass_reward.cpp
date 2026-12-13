#include <cmath>

#include <core/shell_pass_reward.h>
#include <gtest/gtest.h>

using namespace arenai::agent;

TEST(ShellPassRewardTest, PeakThroughTheCentre) { ASSERT_FLOAT_EQ(ShellPassReward()(0.f), 1.f); }

TEST(ShellPassRewardTest, ReplayValues) {
    const ShellPassReward reward;
    ASSERT_NEAR(reward(3.75f), 0.17f, 0.01f);
    ASSERT_NEAR(reward(15.f), -0.039f, 0.001f);
    ASSERT_NEAR(reward(30.f), -0.086f, 0.001f);
}

TEST(ShellPassRewardTest, CrossesZeroBetweenPeakAndWell) {
    const ShellPassReward reward;
    ASSERT_GT(reward(5.f), 0.f);
    ASSERT_LT(reward(8.f), 0.f);
}

TEST(ShellPassRewardTest, WellDepthFarFromAnyEnemy) {
    ASSERT_NEAR(ShellPassReward()(1000.f), -0.1f, 1e-6f);
}

TEST(ShellPassRewardTest, FallsMonotonically) {
    const ShellPassReward reward;
    float previous = reward(0.f);
    for (float distance = 0.25f; distance <= 60.f; distance += 0.25f) {
        const float current = reward(distance);
        ASSERT_LT(current, previous) << "at " << distance << " m";
        previous = current;
    }
}
