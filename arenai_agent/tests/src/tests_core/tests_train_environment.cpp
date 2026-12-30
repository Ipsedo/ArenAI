#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>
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

    std::unique_ptr<TrainTankEnvironment>
    make_environment(const int nb_tanks = NB_TANKS, const unsigned int seed = 7) {
        auto env = std::make_unique<TrainTankEnvironment>(
            view::make_vulkan_backend(), nb_tanks, ARENAI_ASSETS_DIR, FREQUENCY, MAX_EPISODE_STEPS,
            1, ACTION_REPEAT, 0.998f);
        env->seed(seed);
        return env;
    }

    // m and seed of a two-tank spawn whose low arcs clear both ways
    constexpr float OPEN_SPAWN_SIDE = 100.f;
    constexpr unsigned int OPEN_SPAWN_SEED = 4;

    constexpr float TO_RADIANS = std::numbers::pi_v<float> / 180.f;
    // rad
    constexpr float LAY_TOLERANCE = 0.5f * TO_RADIANS;

    // rad from the bearing of the nearest enemy to the canon heading
    float yaw_off_nearest(const AimGeometry &geometry) {
        return std::remainder(
            geometry.canon_heading
                - std::atan2(
                    geometry.nearest_x - geometry.position_x,
                    geometry.nearest_z - geometry.position_z),
            2.f * std::numbers::pi_v<float>);
    }

    // mean aim potential of the first decision after the reset
    float first_potential(TrainTankEnvironment &env) {
        env.step(FREQUENCY, std::vector(NB_TANKS, core::Action{}));
        for (const auto &metric: env.get_csv_only_metrics())
            if (metric->get_name() == "phi") return metric->compute_metric();
        return 1.f;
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
    env->reset(
        {.center = {0.f, 0.f}, .width = SPAWN_SIDE, .height = SPAWN_SIDE},
        std::vector(NB_TANKS, ONE_SHELL));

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
    env->reset(
        {.center = {0.f, 0.f}, .width = SPAWN_SIDE, .height = SPAWN_SIDE},
        std::vector(NB_TANKS, ONE_SHELL));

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

TEST(TrainEnvironmentTest, WithoutEventsTheRewardIsTheAimPotentialShaping) {
    const auto env = make_environment();
    env->reset(
        {.center = {0.f, 0.f}, .width = SPAWN_SIDE, .height = SPAWN_SIDE},
        std::vector(NB_TANKS, ONE_SHELL));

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

TEST(TrainEnvironmentTest, ResetLaidPutsEachGunOnTheLowArcOfItsEnemy) {
    const auto env = make_environment(NB_TANKS, OPEN_SPAWN_SEED);
    env->reset_laid(
        {.center = {0.f, 0.f}, .width = OPEN_SPAWN_SIDE, .height = OPEN_SPAWN_SIDE},
        std::vector(NB_TANKS, ONE_SHELL), {0.f, 0.f});

    for (const auto &geometry: env->aim_geometry())
        EXPECT_NEAR(yaw_off_nearest(geometry), 0.f, LAY_TOLERANCE);

    const float potential = first_potential(*env);
    env->stop_drawing();

    EXPECT_NEAR(potential, 0.f, LAY_TOLERANCE / std::numbers::pi_v<float>);
}

TEST(TrainEnvironmentTest, ResetLaidPutsEachGunAtItsYawOffset) {
    const std::vector offsets{20.f * TO_RADIANS, -60.f * TO_RADIANS};

    const auto env = make_environment(NB_TANKS, OPEN_SPAWN_SEED);
    env->reset_laid(
        {.center = {0.f, 0.f}, .width = OPEN_SPAWN_SIDE, .height = OPEN_SPAWN_SIDE},
        std::vector(NB_TANKS, ONE_SHELL), offsets);

    const auto geometries = env->aim_geometry();
    for (int i = 0; i < NB_TANKS; i++)
        EXPECT_NEAR(yaw_off_nearest(geometries[i]), offsets[i], LAY_TOLERANCE) << i;
    env->stop_drawing();
}

TEST(TrainEnvironmentTest, ResetLaidStartsEachTankWithItsOwnReserve) {
    constexpr int max_shells = 4;
    const std::vector<model::ShellEconomy> economies{
        {.initial_shells = 1, .shells_per_hit = 0, .max_shells = max_shells},
        {.initial_shells = 3, .shells_per_hit = 0, .max_shells = max_shells}};

    const auto env = make_environment(NB_TANKS, OPEN_SPAWN_SEED);
    const auto states = env->reset_laid(
        {.center = {0.f, 0.f}, .width = OPEN_SPAWN_SIDE, .height = OPEN_SPAWN_SIDE}, economies,
        {0.f, 0.f});
    env->stop_drawing();

    for (int i = 0; i < NB_TANKS; i++)
        EXPECT_FLOAT_EQ(
            states[i].remaining_shells_ratio,
            static_cast<float>(economies[i].initial_shells) / static_cast<float>(max_shells))
            << i;
}

TEST(TrainEnvironmentTest, ResetLaidLaysTheGunsOfAFullArena) {
    constexpr int nb_tanks = 32;
    // rad: a gun this close to its nearest enemy was laid on it
    constexpr float on_nearest = 5.f * TO_RADIANS;

    std::vector<float> errors;
    for (const unsigned int seed: {1u, 2u, 3u, 4u}) {
        const auto env = make_environment(nb_tanks, seed);
        env->reset_laid(
            {.center = {0.f, 0.f}, .width = 500.f, .height = 500.f},
            std::vector(nb_tanks, model::GAME_SHELL_ECONOMY), std::vector(nb_tanks, 0.f));
        for (const auto &geometry: env->aim_geometry())
            if (const float error = std::abs(yaw_off_nearest(geometry)); error < on_nearest)
                errors.push_back(error);
        env->stop_drawing();
    }
    std::ranges::sort(errors);

    // most tanks reach their nearest enemy on its low arc
    ASSERT_GT(errors.size(), 4 * nb_tanks / 2);
    EXPECT_LT(errors[errors.size() / 2], 0.05f * TO_RADIANS);
    EXPECT_GE(
        std::ranges::count_if(errors, [](const float error) { return error < LAY_TOLERANCE; }),
        0.9f * static_cast<float>(errors.size()));
}

TEST(TrainEnvironmentTest, ResetLaidLeavesAGunWithoutReachableEnemyAsSpawned) {
    const auto spawned = make_environment(1);
    spawned->reset({.center = {0.f, 0.f}, .width = SPAWN_SIDE, .height = SPAWN_SIDE}, {ONE_SHELL});
    const auto expected = spawned->aim_geometry()[0];
    spawned->stop_drawing();

    const auto laid = make_environment(1);
    laid->reset_laid(
        {.center = {0.f, 0.f}, .width = SPAWN_SIDE, .height = SPAWN_SIDE}, {ONE_SHELL},
        {90.f * TO_RADIANS});
    const auto actual = laid->aim_geometry()[0];
    laid->stop_drawing();

    EXPECT_NEAR(actual.canon_heading, expected.canon_heading, LAY_TOLERANCE);
    EXPECT_NEAR(actual.canon_elevation, expected.canon_elevation, LAY_TOLERANCE);
}
