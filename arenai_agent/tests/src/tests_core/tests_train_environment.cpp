#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include <core/train_environment.h>
#include <gtest/gtest.h>

#include <arenai_model/shell_economy.h>
#include <arenai_view/backend.h>

using namespace arenai;
using namespace arenai::agent;

namespace {

    constexpr int NB_TANKS = 2;
    constexpr float FREQUENCY = 1.f / 60.f;
    constexpr int ACTION_REPEAT = 10;
    // frames
    constexpr int MAX_EPISODE_STEPS = 60 * 120;
    // m
    constexpr float SPAWN_SIDE = 200.f;
    // decisions, 60 s at ACTION_REPEAT
    constexpr int MAX_DECISIONS = 360;

    constexpr model::ShellEconomy ONE_SHELL{
        .initial_shells = 1,
        .shells_per_hit = 0,
        .max_shells = 1};

    std::unique_ptr<TrainTankEnvironment> make_environment() {
        auto env = std::make_unique<TrainTankEnvironment>(
            view::make_vulkan_backend(), NB_TANKS, ARENAI_ASSETS_DIR, FREQUENCY, MAX_EPISODE_STEPS,
            1, ACTION_REPEAT, 0.998f);
        env->seed(7);
        return env;
    }

    core::Action action(const bool fire) {
        return {
            .left_joystick = {.x = 0.f, .y = 0.f},
            .right_joystick = {.x = 0.f, .y = 0.f},
            .fire_button = {fire}};
    }

}// namespace

TEST(TrainEnvironmentTest, DryTankStaysAliveInPlaceWhileAnotherIsArmed) {
    const auto env = make_environment();
    env->reset(SPAWN_SIDE, SPAWN_SIDE, ONE_SHELL);

    const std::vector actions{action(true), action(false)};

    float max_jump = 0.f;
    auto previous = env->aim_geometry()[0];
    std::vector<std::tuple<core::State, core::Reward, core::IsDone, core::IsTruncated>> steps;

    for (int t = 0; t < MAX_DECISIONS; t++) {
        steps = env->step(FREQUENCY, actions);

        ASSERT_FALSE(std::get<2>(steps[0])) << t;
        ASSERT_FALSE(std::get<3>(steps[0])) << t;
        ASSERT_FALSE(std::get<3>(steps[1])) << t;
        ASSERT_FALSE(env->is_episode_terminated()) << t;

        const auto current = env->aim_geometry()[0];
        max_jump = std::max(
            max_jump, std::hypot(
                          current.position_x - previous.position_x,
                          current.position_z - previous.position_z));
        previous = current;
    }
    env->stop_drawing();

    EXPECT_FLOAT_EQ(std::get<0>(steps[0]).remaining_shells_ratio, 0.f);
    EXPECT_GT(std::get<0>(steps[1]).remaining_shells_ratio, 0.f);
    // m per decision (1/6 s): a teleport would jump
    EXPECT_LT(max_jump, 3.f) << "a dry tank is not moved";
}

TEST(TrainEnvironmentTest, EpisodeEndsTruncatedWhenEveryLivingTankIsDry) {
    const auto env = make_environment();
    env->reset(SPAWN_SIDE, SPAWN_SIDE, ONE_SHELL);

    const std::vector fire(NB_TANKS, action(true));

    std::vector<std::tuple<core::State, core::Reward, core::IsDone, core::IsTruncated>> steps;
    int t = 0;
    for (; t < MAX_DECISIONS && !env->is_episode_terminated(); t++) {
        steps = env->step(FREQUENCY, fire);
        if (env->is_episode_terminated()) break;
        for (int i = 0; i < NB_TANKS; i++) ASSERT_FALSE(std::get<3>(steps[i])) << t;
    }
    env->stop_drawing();

    ASSERT_LT(t, MAX_DECISIONS) << "the episode must end once every tank is dry";
    for (int i = 0; i < NB_TANKS; i++) {
        const auto &[state, reward, done, truncated] = steps[i];
        EXPECT_FLOAT_EQ(state.remaining_shells_ratio, 0.f) << i;
        EXPECT_EQ(truncated, !done) << i;
    }
}

TEST(TrainEnvironmentTest, PotentialsAreTheAimErrorAndTheGapToTheOptimalDistance) {
    const auto env = make_environment();
    env->reset(SPAWN_SIDE, SPAWN_SIDE, ONE_SHELL);

    const std::vector actions{action(false), action(false)};
    for (int t = 0; t < 20; t++) env->step(FREQUENCY, actions);
    const auto geometry = env->aim_geometry();
    env->stop_drawing();

    float aim = 1.f, distance = 1.f;
    for (const auto &metric: env->get_csv_only_metrics()) {
        if (metric->get_name() == "phi") aim = metric->compute_metric();
        if (metric->get_name() == "phi_dist") distance = metric->compute_metric();
    }

    // still tanks: d is the distance between the two, d* 50 m, D 250 m
    float expected = 0.f;
    for (const auto &tank: geometry) expected += -std::abs(tank.distance - 50.f) / 250.f;
    expected /= static_cast<float>(geometry.size());

    EXPECT_LE(aim, 0.f);
    EXPECT_GE(aim, -1.f);
    EXPECT_LT(distance, 0.f);
    EXPECT_NEAR(distance, expected, 0.02f);
}
