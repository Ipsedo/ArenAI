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

TEST(TrainEnvironmentTest, DisarmedTankDiesWhileAnotherIsArmed) {
    const auto env = make_environment();
    env->reset(SPAWN_SIDE, SPAWN_SIDE, ONE_SHELL);

    const std::vector actions{action(true), action(false)};

    std::vector<std::tuple<core::State, core::Reward, core::IsDone, core::IsTruncated>> steps;
    int t = 0;
    for (; t < MAX_DECISIONS; t++) {
        steps = env->step(FREQUENCY, actions);

        ASSERT_FALSE(std::get<2>(steps[1])) << t;
        ASSERT_FALSE(std::get<3>(steps[0])) << t;
        ASSERT_FALSE(std::get<3>(steps[1])) << t;
        ASSERT_FALSE(env->is_episode_terminated()) << t;

        if (std::get<2>(steps[0])) break;
    }
    const auto death = env->last_step_reward_details()[0].death;
    env->stop_drawing();

    ASSERT_LT(t, MAX_DECISIONS) << "the tank must die once its only shell has landed";
    EXPECT_FLOAT_EQ(std::get<0>(steps[0]).remaining_shells_ratio, 0.f);
    EXPECT_FLOAT_EQ(death, -1.f) << "the death penalty";
}

TEST(TrainEnvironmentTest, EpisodeEndsWhenEveryTankIsDisarmed) {
    const auto env = make_environment();
    env->reset(SPAWN_SIDE, SPAWN_SIDE, ONE_SHELL);

    const std::vector fire(NB_TANKS, action(true));

    std::vector<std::tuple<core::State, core::Reward, core::IsDone, core::IsTruncated>> steps;
    int t = 0;
    for (; t < MAX_DECISIONS && !env->is_episode_terminated(); t++)
        steps = env->step(FREQUENCY, fire);

    ASSERT_LT(t, MAX_DECISIONS) << "the episode must end once every tank is disarmed";
    for (int i = 0; i < NB_TANKS; i++) {
        const auto &[state, reward, done, truncated] = steps[i];
        EXPECT_FLOAT_EQ(state.remaining_shells_ratio, 0.f) << i;
        EXPECT_TRUE(done) << i;
        EXPECT_FALSE(truncated) << i;
    }

    // the starved share is sampled when the episode closes
    env->reset(SPAWN_SIDE, SPAWN_SIDE, ONE_SHELL);
    env->stop_drawing();

    float starved = 0.f;
    for (const auto &metric: env->get_metrics())
        if (metric->get_name() == "starved") starved = metric->compute_metric();
    EXPECT_FLOAT_EQ(starved, 1.f);
}

TEST(TrainEnvironmentTest, WithoutEventsTheRewardIsTheAimPotentialShaping) {
    const auto env = make_environment();
    env->reset(SPAWN_SIDE, SPAWN_SIDE, ONE_SHELL);

    const std::vector actions{action(false), action(false)};
    for (int t = 0; t < 20; t++) env->step(FREQUENCY, actions);
    env->stop_drawing();

    float potential = 1.f, share = 0.f;
    for (const auto &metric: env->get_csv_only_metrics()) {
        if (metric->get_name() == "phi") potential = metric->compute_metric();
        if (metric->get_name() == "phi_share") share = metric->compute_metric();
    }

    EXPECT_LE(potential, 0.f);
    EXPECT_GE(potential, -1.f);
    EXPECT_NEAR(share, 1.f, 1e-3f);
}
