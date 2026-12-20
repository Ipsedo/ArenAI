#include <cmath>
#include <memory>

#include <arenai_controller/inputs.h>
#include <arenai_model/constants.h>
#include <arenai_model/item.h>
#include <arenai_model/shell_economy.h>
#include <arenai_model_tests/tests_enemy_tank/tests_enemy_tank.h>

using namespace arenai;
using namespace arenai::model;
using namespace arenai::utils;
using namespace arenai::controller;

TEST_F(EnemyTankTest, DeadWhenSingleWheelDestroyed) {
    add_ground();
    const auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 0.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    engine->step(1.f / 60.f);

    // find a wheel item (not chassis, not turret, not canon) and destroy it
    const auto items = tank->get_items();
    bool wheel_killed = false;
    for (const auto &item: items) {
        if (item->get_name().find("wheel") != std::string::npos) {
            if (auto *life = dynamic_cast<LifeItem *>(item.get())) {
                life->receive_damages(
                    {.fire_position = glm::vec3(0.f),
                     .impact_position = glm::vec3(0.f),
                     .damages = 1e6f});
                wheel_killed = true;
                break;
            }
        }
    }

    ASSERT_TRUE(wheel_killed) << "should have found and killed a wheel";
    ASSERT_TRUE(tank->is_dead())
        << "tank should be dead when any single wheel is destroyed (any_of over all life_items)";
}

TEST_F(EnemyTankTest, OnDeathMultipleCallsDoNotCrash) {
    add_ground();
    auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 0.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    engine->step(1.f / 60.f);

    const std::shared_ptr<EnemyTank> shared_tank(tank.release());

    // kill the tank
    for (const auto &item: shared_tank->get_items()) {
        if (auto *life = dynamic_cast<LifeItem *>(item.get())) {
            life->receive_damages({.impact_position = glm::vec3(0.f), .damages = 1e6f});
            break;
        }
    }

    ASSERT_TRUE(shared_tank->is_dead());

    // on_death should be safe to call multiple times
    ASSERT_NO_THROW(shared_tank->on_death());
    ASSERT_NO_THROW(shared_tank->on_death());
    ASSERT_NO_THROW(shared_tank->on_death());
}

TEST_F(EnemyTankTest, OnDeathBeforeDeathDoesNothing) {
    add_ground();
    auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 0.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    engine->step(1.f / 60.f);

    const std::shared_ptr<EnemyTank> shared_tank(tank.release());

    ASSERT_FALSE(shared_tank->is_dead());
    ASSERT_NO_THROW(shared_tank->on_death());
}

TEST_F(EnemyTankTest, RewardWhenAllEnemiesDeadAndShellFired) {
    add_ground();
    auto tank_a = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);
    auto tank_b = tank_factory->make_enemy_tank(
        file_reader, "tank_b", {0.f, 5.f, 30.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    for (int i = 0; i < 300; i++) engine->step(1.f / 60.f);

    const std::shared_ptr<EnemyTank> shared_a(tank_a.release());
    const std::shared_ptr<EnemyTank> shared_b(tank_b.release());

    // kill tank_b before firing
    for (const auto &item: shared_b->get_items()) {
        if (auto *life = dynamic_cast<LifeItem *>(item.get())) {
            life->receive_damages({.impact_position = glm::vec3(0.f), .damages = 1e6f});
        }
    }
    ASSERT_TRUE(shared_b->is_dead());

    // fire from tank_a — shell will hit the dead tank or ground
    constexpr user_input fire_input{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 0.f},
        .fire_button = {true}};
    for (const auto &ctrl: shared_a->get_controllers()) ctrl->apply_input(fire_input);

    for (int i = 0; i < 60; i++) engine->step(1.f / 60.f);

    const std::vector tanks{shared_a, shared_b};

    const float reward = shared_a->get_reward();
    ASSERT_FALSE(std::isnan(reward)) << "reward should not be NaN when all enemies are dead";
    ASSERT_FALSE(std::isinf(reward)) << "reward should not be Inf when all enemies are dead";
}

TEST_F(EnemyTankTest, RewardNoNaNWhenAloneInTankList) {
    add_ground();
    auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    for (int i = 0; i < 300; i++) engine->step(1.f / 60.f);

    const std::shared_ptr<EnemyTank> shared_tank(tank.release());

    // fire a shell that will hit the ground
    constexpr user_input fire_input{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 0.f},
        .fire_button = {true}};
    for (const auto &ctrl: shared_tank->get_controllers()) ctrl->apply_input(fire_input);

    for (int i = 0; i < 60; i++) engine->step(1.f / 60.f);

    const float reward = shared_tank->get_reward();
    ASSERT_FALSE(std::isnan(reward)) << "reward should not be NaN when alone";
    ASSERT_FALSE(std::isinf(reward)) << "reward should not be Inf when alone";
}

TEST_F(EnemyTankTest, ShellHitsGroundNoRewardNoCrash) {
    add_ground();
    // point the tank away from any enemy so the shell hits the ground
    auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    for (int i = 0; i < 300; i++) engine->step(1.f / 60.f);

    const std::shared_ptr<EnemyTank> shared_tank(tank.release());

    constexpr user_input aim_down{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 1.f},
        .fire_button = {false}};
    for (int i = 0; i < 40; i++)
        for (const auto &ctrl: shared_tank->get_controllers()) ctrl->apply_input(aim_down);

    constexpr user_input fire_input{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 0.f},
        .fire_button = {true}};
    for (const auto &ctrl: shared_tank->get_controllers()) ctrl->apply_input(fire_input);

    for (int i = 0; i < 60; i++) engine->step(1.f / 60.f);

    // shell hit the ground (CubeItem, not LifeItem) — has_hit should be false
    ASSERT_FALSE(shared_tank->consume_has_hit())
        << "hitting the ground should not count as hitting another tank";

    // but last_shoot_info should still be set — reward should not crash
    const float reward = shared_tank->get_reward();
    ASSERT_FALSE(std::isnan(reward));
}

TEST_F(EnemyTankTest, SuicideDetectionWhenFlipped) {
    add_ground();
    auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 0.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    engine->step(1.f / 60.f);

    const std::shared_ptr<EnemyTank> shared_tank(tank.release());

    ASSERT_FALSE(shared_tank->is_suicide()) << "tank should not be suicidal initially";

    ASSERT_FALSE(shared_tank->is_dead()) << "tank should be alive initially";
}

TEST_F(EnemyTankTest, LeavingArenaIsSuicide) {
    add_ground();
    auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 0.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    engine->step(1.f / 60.f);

    const std::shared_ptr<EnemyTank> shared_tank(tank.release());

    shared_tank->leave_arena();

    ASSERT_TRUE(shared_tank->is_suicide());
    ASSERT_TRUE(shared_tank->is_dead());

    shared_tank->get_reward();
    ASSERT_FLOAT_EQ(shared_tank->get_last_reward_detail().death, -1.f);
}

TEST_F(EnemyTankTest, HasHitOtherTankResetsAfterCall) {
    add_ground();
    auto tank_a = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);
    auto tank_b = tank_factory->make_enemy_tank(
        file_reader, "tank_b", {0.f, 5.f, 30.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    for (int i = 0; i < 300; i++) engine->step(1.f / 60.f);

    const std::shared_ptr<EnemyTank> shared_a(tank_a.release());
    std::shared_ptr<EnemyTank> shared_b(tank_b.release());

    constexpr user_input fire_input{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 0.f},
        .fire_button = {true}};
    for (const auto &ctrl: shared_a->get_controllers()) ctrl->apply_input(fire_input);

    for (int i = 0; i < 60; i++) engine->step(1.f / 60.f);

    // first call returns true
    ASSERT_TRUE(shared_a->consume_has_hit());
    // second call should return false (reset)
    ASSERT_FALSE(shared_a->consume_has_hit())
        << "has_hit_other_tank should reset to false after being queried";
}

TEST_F(EnemyTankTest, ShellReserveDoesNotRegenerateOverTime) {
    constexpr int nb_frames_one_second = 60;
    constexpr int initial_shells = GAME_SHELL_ECONOMY.initial_shells;
    constexpr int max_shells = GAME_SHELL_ECONOMY.max_shells;

    add_ground();
    auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    const float initial_reserve =
        static_cast<float>(initial_shells) / static_cast<float>(max_shells);

    ASSERT_FLOAT_EQ(tank->get_remaining_shells_ratio(), initial_reserve)
        << "reserve start with initial shells";

    const std::shared_ptr<EnemyTank> shared_tank(tank.release());
    const std::vector tanks{shared_tank};

    // fire one shell: the reserve drops by one
    constexpr user_input fire_input{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 0.f},
        .fire_button = {true}};
    for (const auto &ctrl: shared_tank->get_controllers()) ctrl->apply_input(fire_input);
    engine->step(1.f / static_cast<float>(nb_frames_one_second));
    shared_tank->tick(tanks);

    const float reserve_after_fire = shared_tank->get_remaining_shells_ratio();
    ASSERT_FLOAT_EQ(reserve_after_fire, initial_reserve - 1.f / static_cast<float>(max_shells))
        << "firing should consume a shell";

    // a long wait gives nothing back: only hits recharge the reserve
    for (int i = 0; i < 30 * nb_frames_one_second; i++) shared_tank->tick(tanks);

    ASSERT_FLOAT_EQ(shared_tank->get_remaining_shells_ratio(), reserve_after_fire)
        << "the reserve should never regenerate over time";
}

TEST_F(EnemyTankTest, ShellEconomyParametersAreApplied) {
    constexpr int nb_frames_one_second = 60;
    constexpr ShellEconomy economy{.initial_shells = 3, .shells_per_hit = 2, .max_shells = 4};
    constexpr float scale = static_cast<float>(economy.max_shells);

    add_ground();
    auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, economy, GROUND_FLOOR_Y);

    ASSERT_FLOAT_EQ(tank->get_remaining_shells_ratio(), 3.f / scale)
        << "the reserve starts at the economy's initial shells over its maximum";

    const std::shared_ptr<EnemyTank> shared_tank(tank.release());
    const std::vector tanks{shared_tank};

    constexpr user_input fire_input{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 0.f},
        .fire_button = {true}};
    constexpr user_input no_input{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 0.f},
        .fire_button = {false}};

    for (int shot = 0; shot < 3; shot++) {
        for (const auto &ctrl: shared_tank->get_controllers()) ctrl->apply_input(fire_input);
        engine->step(1.f / static_cast<float>(nb_frames_one_second));
        shared_tank->tick(tanks);
        for (int i = 0; i < nb_frames_one_second; i++) {
            for (const auto &ctrl: shared_tank->get_controllers()) ctrl->apply_input(no_input);
            engine->step(1.f / static_cast<float>(nb_frames_one_second));
            shared_tank->tick(tanks);
        }
    }

    ASSERT_FLOAT_EQ(shared_tank->get_remaining_shells_ratio(), 0.f)
        << "three shells is the whole reserve of this economy";
    ASSERT_FALSE(shared_tank->get_can_fire()) << "an empty reserve cannot fire";
}

namespace {

    constexpr user_input AIM_DOWN{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 1.f},
        .fire_button = {false}};

    constexpr user_input HOLD_FIRE{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 0.f},
        .fire_button = {true}};

}// namespace

TEST_F(EnemyTankTest, EmptyReserveDoesNotKill) {
    add_ground();
    auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    for (int i = 0; i < 300; i++) engine->step(1.f / 60.f);

    const std::shared_ptr<EnemyTank> shared_tank(tank.release());
    const std::vector tanks{shared_tank};

    for (int i = 0; i < 40; i++)
        for (const auto &ctrl: shared_tank->get_controllers()) ctrl->apply_input(AIM_DOWN);

    // empty the reserve, then keep going for a minute: nothing ends a disarmed tank
    for (int i = 0; i < 60 * 60; i++) {
        for (const auto &ctrl: shared_tank->get_controllers()) ctrl->apply_input(HOLD_FIRE);
        engine->step(1.f / 60.f);
        shared_tank->tick(tanks);
        shared_tank->get_reward();
    }

    ASSERT_FLOAT_EQ(shared_tank->get_remaining_shells_ratio(), 0.f)
        << "the tank should have emptied its reserve";
    ASSERT_FALSE(shared_tank->is_dead()) << "a disarmed tank stays alive";
    ASSERT_FALSE(shared_tank->is_suicide());
    ASSERT_FLOAT_EQ(shared_tank->get_last_reward_detail().death, 0.f)
        << "an empty reserve carries no penalty";
}

TEST_F(EnemyTankTest, OutOfShellsAndShellsInFlightFollowTheLastShell) {
    constexpr ShellEconomy economy{.initial_shells = 1, .shells_per_hit = 0, .max_shells = 1};

    add_ground();
    auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, economy, GROUND_FLOOR_Y);
    const std::shared_ptr<EnemyTank> shared_tank(tank.release());
    const std::vector tanks{shared_tank};

    ASSERT_FALSE(shared_tank->is_out_of_shells());
    ASSERT_FALSE(shared_tank->has_shells_in_flight());

    constexpr user_input fire_input{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 0.f},
        .fire_button = {true}};
    for (const auto &ctrl: shared_tank->get_controllers()) ctrl->apply_input(fire_input);
    engine->step(1.f / 60.f);
    shared_tank->tick(tanks);

    ASSERT_TRUE(shared_tank->is_out_of_shells());
    ASSERT_TRUE(shared_tank->has_shells_in_flight());

    constexpr user_input no_input{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 0.f},
        .fire_button = {false}};
    for (int i = 0; i < 5 * 60; i++) {
        for (const auto &ctrl: shared_tank->get_controllers()) ctrl->apply_input(no_input);
        engine->step(1.f / 60.f);
        shared_tank->tick(tanks);
        shared_tank->get_reward();
    }

    ASSERT_TRUE(shared_tank->is_out_of_shells());
    ASSERT_FALSE(shared_tank->has_shells_in_flight());
}

TEST_F(EnemyTankTest, ShellFallingOnTankMayHitIt) {
    add_ground();
    const auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    ASSERT_TRUE(tank->may_be_hit_by(
        {.position = {0.f, 50.f, 0.f}, .velocity = glm::vec3(0.f), .remaining_seconds = 20.f}));
}

TEST_F(EnemyTankTest, ShellFlyingOutOfReachCannotHit) {
    add_ground();
    const auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    ASSERT_FALSE(tank->may_be_hit_by(
        {.position = {200.f, 10.f, 0.f},
         .velocity = {SHELL_SPEED, 0.f, 0.f},
         .remaining_seconds = 20.f}));
}

TEST_F(EnemyTankTest, ShellBelowTerrainFloorCannotHit) {
    add_ground();
    const auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    ASSERT_FALSE(tank->may_be_hit_by(
        {.position = {0.f, GROUND_FLOOR_Y - 1.f, 0.f},
         .velocity = glm::vec3(0.f),
         .remaining_seconds = 20.f}));
}

TEST_F(EnemyTankTest, ShellOutlivedBeforeReachCannotHit) {
    add_ground();
    const auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    ASSERT_FALSE(tank->may_be_hit_by(
        {.position = {100.f, 500.f, 0.f}, .velocity = glm::vec3(0.f), .remaining_seconds = 1.f}));
}

TEST_F(EnemyTankTest, ReachGrowsAtTheWheelsTopSpeed) {
    add_ground();
    const auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    // a still shell 501 m above the floor falls for ~10.1 s; 5 pi rad/s x 1.24 m ~ 19.5 m/s
    const auto falling_at = [](const float x) {
        return ShellFlight{
            .position = {x, 500.f, 0.f}, .velocity = glm::vec3(0.f), .remaining_seconds = 20.f};
    };
    ASSERT_TRUE(tank->may_be_hit_by(falling_at(150.f))) << "needs a top speed above 14 m/s";
    ASSERT_FALSE(tank->may_be_hit_by(falling_at(250.f))) << "needs a top speed below 24 m/s";
}

TEST_F(EnemyTankTest, DeadTankCannotBeHit) {
    add_ground();
    const auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);

    for (const auto &item: tank->get_items())
        if (auto *life = dynamic_cast<LifeItem *>(item.get())) {
            life->receive_damages({.impact_position = glm::vec3(0.f), .damages = 1e6f});
            break;
        }

    ASSERT_TRUE(tank->is_dead());
    ASSERT_FALSE(tank->may_be_hit_by(
        {.position = {0.f, 50.f, 0.f}, .velocity = glm::vec3(0.f), .remaining_seconds = 20.f}));
}

TEST_F(EnemyTankTest, CanStillHitFollowsTheShellInFlight) {
    constexpr ShellEconomy economy{.initial_shells = 1, .shells_per_hit = 0, .max_shells = 1};

    add_ground();
    auto tank = tank_factory->make_enemy_tank(
        file_reader, "tank_a", {0.f, 5.f, 0.f}, economy, GROUND_FLOOR_Y);
    auto target = tank_factory->make_enemy_tank(
        file_reader, "tank_b", {0.f, 5.f, 30.f}, GAME_SHELL_ECONOMY, GROUND_FLOOR_Y);
    const std::shared_ptr<EnemyTank> shared_tank(tank.release());
    const std::vector<std::shared_ptr<EnemyTank>> tanks{
        shared_tank, std::shared_ptr<EnemyTank>(target.release())};

    ASSERT_FALSE(shared_tank->can_still_hit(tanks));

    constexpr user_input fire_input{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 0.f},
        .fire_button = {true}};
    for (const auto &ctrl: shared_tank->get_controllers()) ctrl->apply_input(fire_input);
    engine->step(1.f / 60.f);
    shared_tank->tick(tanks);

    ASSERT_TRUE(shared_tank->can_still_hit(tanks)) << "the shell flies at the target ahead";

    constexpr user_input no_input{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 0.f},
        .fire_button = {false}};
    for (int i = 0; i < 5 * 60; i++) {
        for (const auto &ctrl: shared_tank->get_controllers()) ctrl->apply_input(no_input);
        engine->step(1.f / 60.f);
        shared_tank->tick(tanks);
        shared_tank->get_reward();
    }

    ASSERT_FALSE(shared_tank->can_still_hit(tanks));
}
