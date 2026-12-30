#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <optional>
#include <set>

#include <nlohmann/json.hpp>

#include <arenai_controller/inputs.h>
#include <arenai_core_tests/tests_environment.h>
#include <arenai_model/item_factory.h>
#include <arenai_model/shell_economy.h>

using namespace arenai;
using namespace arenai::core;

TEST_F(EnvironmentTest, ResetReturnsCorrectNumberOfStates) {
    constexpr int nb_tanks = 3;
    constexpr float frequency = 1.f / 60.f;
    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    const auto states = env.reset(
        {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));

    ASSERT_EQ(static_cast<int>(states.size()), nb_tanks);

    env.stop_drawing();
}

TEST_F(EnvironmentTest, ResetBuildsEachTankWithItsOwnShellEconomy) {
    constexpr float frequency = 1.f / 60.f;
    const std::vector<model::ShellEconomy> economies{
        {.initial_shells = 1, .shells_per_hit = 0, .max_shells = 4},
        {.initial_shells = 3, .shells_per_hit = 0, .max_shells = 4},
        {.initial_shells = 5, .shells_per_hit = 0, .max_shells = 10}};
    const int nb_tanks = static_cast<int>(economies.size());
    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    const auto states =
        env.reset({.center = {0.f, 0.f}, .width = 100.f, .height = 100.f}, economies);
    env.stop_drawing();

    for (int i = 0; i < nb_tanks; i++)
        EXPECT_FLOAT_EQ(
            states[i].remaining_shells_ratio, static_cast<float>(economies[i].initial_shells)
                                                  / static_cast<float>(economies[i].max_shells))
            << i;
}

TEST_F(EnvironmentTest, ResetInitialVisionIsNotBlack) {
    constexpr int nb_tanks = 2;
    constexpr float frequency = 1.f / 60.f;
    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    for (const auto states = env.reset(
             {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
             std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));
         const auto &[vision, panorama, proprioception, shells_ratio, cooldown_ratio, can_fire]:
         states) {
        ASSERT_EQ(
            static_cast<int>(vision.pixels.size()), 3 * core::VISION_HEIGHT * core::VISION_WIDTH);

        const int pixel_sum = std::accumulate(
            vision.pixels.begin(), vision.pixels.end(), 0,
            [](const int acc, const uint8_t p) { return acc + static_cast<int>(p); });
        ASSERT_GT(pixel_sum, 0) << "initial vision should not be all black";
    }

    env.stop_drawing();
}

TEST_F(EnvironmentTest, ResetInitialPanoramaIsNotBlack) {
    constexpr int nb_tanks = 2;
    constexpr float frequency = 1.f / 60.f;
    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    for (const auto &state: env.reset(
             {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
             std::vector(nb_tanks, model::GAME_SHELL_ECONOMY))) {
        ASSERT_EQ(
            static_cast<int>(state.panorama.pixels.size()),
            3 * core::PANORAMA_HEIGHT * core::PANORAMA_WIDTH);

        // every view of the strip is drawn: no quarter of the width stays black
        constexpr int view_width = core::PANORAMA_WIDTH / core::PANORAMA_VIEWS;
        for (int view = 0; view < core::PANORAMA_VIEWS; view++) {
            int pixel_sum = 0;
            for (int row = 0; row < 3 * core::PANORAMA_HEIGHT; row++)
                for (int column = 0; column < view_width; column++)
                    pixel_sum +=
                        state.panorama
                            .pixels[row * core::PANORAMA_WIDTH + view * view_width + column];
            ASSERT_GT(pixel_sum, 0) << "panorama view " << view << " should not be all black";
        }
    }

    env.stop_drawing();
}

TEST_F(EnvironmentTest, ResetGoldenImage) {
#ifndef ARENAI_REGENERATE_GOLDEN_IMAGES
    if (std::getenv("ARENAI_PINNED_RENDER_ENV") == nullptr)
        GTEST_SKIP() << "golden comparison needs the pinned render environment: "
                        "run ./scripts/goldens_docker.sh";
#endif

    constexpr int nb_tanks = 2;
    constexpr float frequency = 1.f / 60.f;
    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    env.seed(42);

    const auto states = env.reset(
        {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));

    for (int tank_idx = 0; tank_idx < nb_tanks; tank_idx++) {
        const auto &[vision, panorama, proprioception, shells_ratio, cooldown_ratio, can_fire] =
            states[tank_idx];

        const auto golden_image_path =
            std::filesystem::path(__FILE__).parent_path().parent_path() / "resources"
            / "golden_images" / ("golden_env_reset_tank_" + std::to_string(tank_idx) + ".json");

#ifdef ARENAI_REGENERATE_GOLDEN_IMAGES
        // rebuild mode: always overwrite the golden below (see ARENAI_REGENERATE_GOLDEN_IMAGES)
        if (false) {
#else
        if (std::filesystem::exists(golden_image_path)) {
#endif
            std::ifstream input_file(golden_image_path);
            nlohmann::json golden_image_json;
            input_file >> golden_image_json;

            const auto golden_pixels = golden_image_json.get<std::vector<uint8_t>>();

            ASSERT_EQ(golden_pixels.size(), vision.pixels.size()) << "tank " << tank_idx;

            constexpr int outlier_threshold = 16;
            double absolute_error_sum = 0.0;
            int nb_outliers = 0;

            for (size_t i = 0; i < golden_pixels.size(); ++i) {
                const int diff = std::abs(golden_pixels[i] - vision.pixels[i]);
                absolute_error_sum += diff;
                if (diff > outlier_threshold) nb_outliers++;
            }

            EXPECT_LE(absolute_error_sum / static_cast<double>(golden_pixels.size()), 2.0)
                << "tank " << tank_idx << " mean absolute error too high";
            EXPECT_LE(nb_outliers, static_cast<int>(golden_pixels.size() / 100))
                << "tank " << tank_idx << " too many pixels differing by more than "
                << outlier_threshold;
        } else {
            std::filesystem::create_directories(golden_image_path.parent_path());
            nlohmann::json output_json(vision.pixels);
            std::ofstream output_file(golden_image_path);
            output_file << output_json;
        }
    }

    env.stop_drawing();
}

TEST_F(EnvironmentTest, ResetProprioceptionNonEmpty) {
    constexpr int nb_tanks = 2;
    constexpr float frequency = 1.f / 60.f;

    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    for (const auto states = env.reset(
             {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
             std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));
         const auto &[vision, panorama, proprioception, shells_ratio, cooldown_ratio, can_fire]:
         states) {
        ASSERT_FALSE(proprioception.empty());
    }

    env.stop_drawing();
}

TEST_F(EnvironmentTest, ResetCallsOnResetPhysics) {
    constexpr int nb_tanks = 1;
    constexpr float frequency = 1.f / 60.f;

    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    env.reset(
        {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));

    ASSERT_EQ(env.reset_physics_call_count, 1);

    env.stop_drawing();
}

TEST_F(EnvironmentTest, StepReturnsCorrectNumberOfTuples) {
    constexpr int nb_tanks = 2;
    constexpr float frequency = 1.f / 60.f;
    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    env.reset(
        {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));

    const std::vector<controller::user_input> actions(
        nb_tanks, {.left_joystick = {.x = 0.f, .y = 0.f},
                   .right_joystick = {.x = 0.f, .y = 0.f},
                   .fire_button = {false}});

    const auto results = env.step(frequency, actions);

    ASSERT_EQ(static_cast<int>(results.size()), nb_tanks);

    env.stop_drawing();
}

TEST_F(EnvironmentTest, StepRewardAndDoneAreValid) {
    constexpr int nb_tanks = 2;
    constexpr float frequency = 1.f / 60.f;

    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    env.reset(
        {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));

    const std::vector<controller::user_input> actions(
        nb_tanks, {.left_joystick = {.x = 0.f, .y = 0.f},
                   .right_joystick = {.x = 0.f, .y = 0.f},
                   .fire_button = {false}});

    for (const auto results = env.step(frequency, actions);
         const auto &[state, reward, is_done, is_truncated]: results) {
        ASSERT_FALSE(std::isnan(reward)) << "reward should not be NaN";
        ASSERT_FALSE(std::isinf(reward)) << "reward should not be Inf";
    }

    env.stop_drawing();
}

TEST_F(EnvironmentTest, StepCallsOnDraw) {
    constexpr int nb_tanks = 1;
    constexpr float frequency = 1.f / 60.f;

    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    env.reset(
        {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));

    const std::vector<controller::user_input> actions(
        nb_tanks, {.left_joystick = {.x = 0.f, .y = 0.f},
                   .right_joystick = {.x = 0.f, .y = 0.f},
                   .fire_button = {false}});

    const int draw_count_after_reset = env.draw_call_count;

    env.step(frequency, actions);
    ASSERT_EQ(env.draw_call_count, draw_count_after_reset + 1);

    env.step(frequency, actions);
    ASSERT_EQ(env.draw_call_count, draw_count_after_reset + 2);

    env.stop_drawing();
}

TEST_F(EnvironmentTest, MultipleStepsDoNotCrash) {
    constexpr int nb_tanks = 2;
    constexpr float frequency = 1.f / 60.f;

    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    env.reset(
        {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));

    const std::vector<controller::user_input> actions(
        nb_tanks, {.left_joystick = {.x = 0.5f, .y = -0.5f},
                   .right_joystick = {.x = 0.3f, .y = -0.2f},
                   .fire_button = {false}});

    for (int i = 0; i < 30; i++) {
        const auto results = env.step(frequency, actions);
        ASSERT_EQ(static_cast<int>(results.size()), nb_tanks);
    }

    env.stop_drawing();
}

TEST_F(EnvironmentTest, ResetCallsOnResetDrawables) {
    constexpr int nb_tanks = 1;
    constexpr float frequency = 1.f / 60.f;

    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    env.reset(
        {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));

    ASSERT_EQ(env.reset_drawables_call_count, 1);

    env.stop_drawing();
}

TEST_F(EnvironmentTest, FullLifecycle) {
    constexpr int nb_tanks = 2;
    constexpr float frequency = 1.f / 60.f;

    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    // First episode
    const auto initial_states = env.reset(
        {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));
    ASSERT_EQ(static_cast<int>(initial_states.size()), nb_tanks);

    const std::vector<controller::user_input> actions(
        nb_tanks, {.left_joystick = {.x = 0.f, .y = 0.f},
                   .right_joystick = {.x = 0.f, .y = 0.f},
                   .fire_button = {false}});
    for (int i = 0; i < 10; i++) env.step(frequency, actions);

    // Second episode (reset handles stop_drawing internally)
    const auto new_states = env.reset(
        {.center = {0.f, 0.f}, .width = 50.f, .height = 50.f},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));
    ASSERT_EQ(static_cast<int>(new_states.size()), nb_tanks);

    for (int i = 0; i < 10; i++) env.step(frequency, actions);

    env.stop_drawing();
}

TEST_F(EnvironmentTest, StopDrawingDoubleCallDoesNotCrash) {
    constexpr int nb_tanks = 1;
    constexpr float frequency = 1.f / 60.f;

    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    env.reset(
        {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));

    env.stop_drawing();
    ASSERT_NO_THROW(env.stop_drawing());
}

static std::optional<glm::vec3> terrain_hit(
    const std::unique_ptr<model::AbstractPhysicEngine> &engine, const float x, const float z) {
    for (const float offset: {0.f, 0.05f})
        if (const auto hit = engine->ray_cast(
                glm::vec3(x + offset, 300.f, z + offset), glm::vec3(x + offset, -300.f, z + offset),
                {}))
            return hit;
    return std::nullopt;
}

TEST_F(EnvironmentTest, SpawnedBodiesStartAboveTerrain) {
    constexpr int nb_tanks = 4;
    constexpr int nb_shapes_per_kind = 30;
    constexpr float frequency = 1.f / 60.f;

    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);

    // wide spawn zone so tanks land on varied terrain heights
    env.reset(
        {.center = {0.f, 0.f}, .width = 2000.f, .height = 2000.f},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));
    env.stop_drawing();

    // terrain-only world (the fixture's engine) to measure the ground height at each (x, z)
    engine->get_item_factory()->make_height_map_item(
        "height_map", file_reader, "heightmap/heightmap6.png", glm::vec3(0., 40., 0.),
        glm::vec3(10., 200., 10.));

    ASSERT_FALSE(env.spawn_positions.empty());

    int checked = 0;
    for (const auto &[name, pos]: env.spawn_positions) {
        const bool is_prop = name.starts_with("sphere_") || name.starts_with("cube_")
                             || name.starts_with("tetra_") || name.starts_with("cylinder_");
        if (!is_prop && !name.ends_with("_chassis")) continue;

        const auto ground = terrain_hit(engine, pos.x, pos.z);
        ASSERT_TRUE(ground.has_value()) << name;
        EXPECT_GT(pos.y, ground->y) << name;
        checked++;
    }

    EXPECT_EQ(checked, nb_tanks + 4 * nb_shapes_per_kind);
}

TEST_F(EnvironmentTest, TanksAreBornInsideAMovedSpawnArea) {
    constexpr int nb_tanks = 4;
    constexpr float frequency = 1.f / 60.f;
    constexpr float half_side = 30.f;
    const glm::vec2 center(700.f, -500.f);

    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);
    env.reset(
        {.center = center, .width = 2.f * half_side, .height = 2.f * half_side},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));
    env.stop_drawing();

    int checked = 0;
    for (const auto &[name, position]: env.spawn_positions) {
        if (!name.ends_with("_chassis")) continue;
        EXPECT_LE(std::abs(position.x - center.x), half_side) << name;
        EXPECT_LE(std::abs(position.z - center.y), half_side) << name;
        checked++;
    }

    EXPECT_EQ(checked, nb_tanks);
}

TEST_F(EnvironmentTest, ScenerySegmentPassesLivingTanksAndStopsOnTheRelief) {
    constexpr int nb_tanks = 4;
    constexpr float frequency = 1.f / 60.f;

    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);
    env.reset(
        {.center = {0.f, 0.f}, .width = 100.f, .height = 100.f},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));
    env.stop_drawing();

    // straight down onto tank 0's chassis centre
    const auto chassis = env.chassis_position(0);
    EXPECT_TRUE(env.clears_scenery(chassis + glm::vec3(0.f, 50.f, 0.f), chassis));

    // straight down through the relief under it
    EXPECT_FALSE(env.clears_scenery(
        chassis + glm::vec3(0.f, 50.f, 0.f), chassis - glm::vec3(0.f, 50.f, 0.f)));
}

namespace {
    // a spawn wider than the arena: some tanks start out of it
    constexpr float OUT_OF_ARENA_SPAWN_SIDE = 6000.f;
    constexpr int OUT_OF_ARENA_NB_TANKS = 8;
    constexpr unsigned int OUT_OF_ARENA_SEED = 3;
}// namespace

TEST_F(EnvironmentTest, TankLeavingArenaDiesAsSuicide) {
    constexpr int nb_tanks = OUT_OF_ARENA_NB_TANKS;
    constexpr float frequency = 1.f / 60.f;

    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);
    env.seed(OUT_OF_ARENA_SEED);
    env.reset(
        {.center = {0.f, 0.f}, .width = OUT_OF_ARENA_SPAWN_SIDE, .height = OUT_OF_ARENA_SPAWN_SIDE},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));

    const std::vector<controller::user_input> no_input(
        nb_tanks, {.left_joystick = {.x = 0.f, .y = 0.f},
                   .right_joystick = {.x = 0.f, .y = 0.f},
                   .fire_button = {false}});

    std::vector<bool> in_arena;
    for (int i = 0; i < nb_tanks; i++) in_arena.push_back(env.in_arena(i));
    const auto results = env.step(frequency, no_input);
    std::vector<bool> is_suicide;
    for (int i = 0; i < nb_tanks; i++) is_suicide.push_back(env.is_suicide(i));
    env.stop_drawing();

    ASSERT_TRUE(std::ranges::find(in_arena, false) != in_arena.end());
    ASSERT_TRUE(std::ranges::find(in_arena, true) != in_arena.end());

    for (int i = 0; i < nb_tanks; i++) {
        EXPECT_EQ(std::get<2>(results[i]), !in_arena[i]) << i;
        EXPECT_EQ(is_suicide[i], !in_arena[i]) << i;
        if (!in_arena[i]) EXPECT_FLOAT_EQ(std::get<1>(results[i]), -1.f) << i;
    }
}

TEST_F(EnvironmentTest, DeadTankPartsAreDrawnAsWreck) {
    constexpr int nb_tanks = OUT_OF_ARENA_NB_TANKS;
    constexpr float frequency = 1.f / 60.f;

    TestTanksEnvironment env(file_reader, graphics_backend, nb_tanks, frequency, 1, false);
    env.seed(OUT_OF_ARENA_SEED);
    env.reset(
        {.center = {0.f, 0.f}, .width = OUT_OF_ARENA_SPAWN_SIDE, .height = OUT_OF_ARENA_SPAWN_SIDE},
        std::vector(nb_tanks, model::GAME_SHELL_ECONOMY));

    const std::vector<controller::user_input> no_input(
        nb_tanks, {.left_joystick = {.x = 0.f, .y = 0.f},
                   .right_joystick = {.x = 0.f, .y = 0.f},
                   .fire_button = {false}});

    int dead = -1, alive = -1;
    for (int i = 0; i < nb_tanks; i++) (env.in_arena(i) ? alive : dead) = i;

    env.step(frequency, no_input);
    env.step(frequency, no_input);

    std::set<std::string> drawn_names;
    for (const auto &[name, matrix]: env.last_model_matrices) drawn_names.insert(name);
    env.stop_drawing();

    ASSERT_GE(dead, 0);
    ASSERT_GE(alive, 0);

    for (const auto &name: env.item_names(dead)) {
        EXPECT_TRUE(drawn_names.contains(core::wreck_drawable_name(name))) << name;
        EXPECT_FALSE(drawn_names.contains(name)) << name;
    }
    for (const auto &name: env.item_names(alive)) {
        EXPECT_TRUE(drawn_names.contains(name)) << name;
        EXPECT_FALSE(drawn_names.contains(core::wreck_drawable_name(name))) << name;
    }
}
