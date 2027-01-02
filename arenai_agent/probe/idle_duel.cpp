#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include <argparse/argparse.hpp>
#include <ATen/Context.h>
#include <nlohmann/json.hpp>

#include <arenai_model/constants.h>
#include <arenai_model/shell_economy.h>
#include <arenai_view/backend.h>
#include <arenai_view/renderer.h>

#include "./agents/agent_cli.h"
#include "./agents/ppo_liquid/liquid_ppo_agent.h"
#include "./agents/ppo_liquid/liquid_ppo_factory.h"
#include "./core/train_environment.h"
#include "./metrics/metric_saver.h"
#include "./networks_utils/torch_saver.h"

using namespace arenai;
using namespace arenai::agent;

namespace {
    constexpr float WANTED_FREQUENCY = 1.f / 30.f;
    constexpr int ACTION_REPEAT = 3;
    constexpr float TO_DEGREES = 180.f / std::numbers::pi_v<float>;

    constexpr int SHOOTER = 0;
    constexpr int TARGET = 1;
    constexpr int TANKS_PER_ARENA = 2;

    // m, the target's distance at the start
    constexpr float MIN_DISTANCE = 30.f;
    constexpr float MAX_DISTANCE = 60.f;

    constexpr int NB_WORKERS = 16;

    // an empty reserve: the arena ends once the shooter is dry and its last shell landed
    constexpr model::ShellEconomy TARGET_ECONOMY{
        .initial_shells = 0,
        .shells_per_hit = 0,
        .max_shells = 0};

    constexpr core::Action IDLE{
        .left_joystick = {.x = 0.f, .y = 0.f},
        .right_joystick = {.x = 0.f, .y = 0.f},
        .fire_button = {false},
        .zoom_button = {false}};

    typedef std::tuple<core::State, core::Reward, core::IsDone, core::IsTruncated> TankStep;

    struct DuelResult {
        float distance;
        float offset;
        int fired;
        int hits;
        bool killed;
        bool lost;
        bool dry;
        int decisions;
        // sum of the rewards given to the shooter
        float paid;
    };

    // the gun as it stands when a decision starts, which is when that decision's shell leaves
    struct GunPose {
        // m
        float distance;
        // rad, from the gun to the launch toward the target
        float yaw;
        float pitch;
        // rad above the horizon
        float elevation;
    };

    struct Decision {
        GunPose gun;
        core::Action action;
        int fired;
    };

    struct Shot {
        int decision;
        // empty when the duel ended before the shell landed
        std::optional<model::LandedShell> landed;
    };

    // gain and tolerance of the perfect shooter, on the angle left to the launch
    core::Action aim_action(const float yaw, const float pitch) {
        constexpr float gain = 0.3f;
        constexpr float tolerance = 0.5f / TO_DEGREES;
        constexpr float decision_seconds = ACTION_REPEAT * WANTED_FREQUENCY;

        const auto command = [&](const float error, const float radial_velocity) {
            return std::clamp(-gain * error / (radial_velocity * decision_seconds), -1.f, 1.f);
        };

        auto action = IDLE;
        action.right_joystick = {
            .x = command(yaw, model::ENEMY_TURRET_RADIAL_VELOCITY),
            .y = command(pitch, model::ENEMY_CANON_RADIAL_VELOCITY)};
        action.fire_button.pressed = std::abs(yaw) < tolerance && std::abs(pitch) < tolerance;
        return action;
    }

    // one shooter and one motionless target alone in their arena
    class IdleDuel {
    public:
        IdleDuel(
            const std::shared_ptr<view::AbstractGraphicBackend> &graphics_backend,
            const std::filesystem::path &resources_folder, const int max_episode_steps,
            const float discount_factor, const std::optional<float> shell_discount,
            const float site_reach, const std::optional<float> held_elevation)
            : env(graphics_backend, TANKS_PER_ARENA, resources_folder, WANTED_FREQUENCY,
                  max_episode_steps, TANKS_PER_ARENA, ACTION_REPEAT, discount_factor),
              shell_discount(shell_discount), held_elevation(held_elevation),
              site_rng(std::random_device{}()), site_distribution(-site_reach, site_reach),
              over(false), result() {}

        // redraws the arena and its site until the target stands in range on a clear line of fire
        core::State reset(const float side, const float lay_offset) {
            std::vector<core::State> states;
            AimGeometry geometry{};
            do {
                states = env.reset_laid(
                    {.center = {site_distribution(site_rng), site_distribution(site_rng)},
                     .width = side,
                     .height = side},
                    {model::GAME_SHELL_ECONOMY, TARGET_ECONOMY}, {lay_offset, 0.f});
                geometry = env.aim_geometry()[SHOOTER];
            } while (geometry.distance < MIN_DISTANCE || geometry.distance > MAX_DISTANCE
                     || !is_laid(geometry, lay_offset));

            over = false;
            result = {.distance = geometry.distance, .offset = lay_offset};
            last_action = IDLE;
            decisions.clear();
            shots.clear();
            last_state = states[SHOOTER];
            return last_state;
        }

        // a duel already over returns its last state, done, without reward
        TankStep step(const core::Action &asked) {
            if (over) return {last_state, 0.f, true, false};

            const auto gun = gun_pose();
            auto action = asked;
            if (held_elevation && std::abs(gun.yaw) > *held_elevation)
                action.right_joystick.y = 0.f;
            const auto steps = env.step(WANTED_FREQUENCY, {action, IDLE});
            const auto &[state, game_reward, lost, dry] = steps[SHOOTER];
            const auto detail = env.last_step_reward_details()[SHOOTER];
            const float reward =
                shell_discount ? discounted_hits(detail, *shell_discount) : game_reward;

            for (int k = 0; k < detail.nb_fired_shells; k++)
                shots.push_back({.decision = result.decisions, .landed = std::nullopt});
            for (const auto &shell: detail.landed_shells) shots.at(shell.fire_rank).landed = shell;
            decisions.push_back({.gun = gun, .action = action, .fired = detail.nb_fired_shells});
            last_action = action;

            last_state = state;
            result.decisions++;
            result.fired += detail.nb_fired_shells;
            result.hits += static_cast<int>(std::ranges::count_if(
                detail.landed_shells, [](const auto &shell) { return shell.has_hit; }));
            result.killed = std::get<2>(steps[TARGET]);
            result.lost = lost;
            result.dry = dry;
            result.paid += reward;

            // nothing can be earned after the target's death or an empty reserve
            over = result.killed || lost || dry;
            if (!result.killed && (over || env.is_episode_terminated()))
                decisions.push_back({.gun = gun_pose(), .action = IDLE, .fired = 0});
            return {last_state, reward, over, false};
        }

        // turns the gun on the target, fires once within the tolerance
        core::Action perfect_action() {
            if (over) return IDLE;

            const auto geometry = env.aim_geometry()[SHOOTER];
            return aim_action(geometry.yaw, geometry.pitch + shell_drop(geometry.distance));
        }

        // the gun at the coming decision, or as the duel left it
        GunPose current_gun() { return over ? decisions.back().gun : gun_pose(); }

        bool is_over() { return over || env.is_episode_terminated(); }

        const DuelResult &get_result() const { return result; }

        // the last one holds the gun at the end of the duel, when the target outlived it
        const std::vector<Decision> &get_decisions() const { return decisions; }

        // in firing order
        const std::vector<Shot> &get_shots() const { return shots; }

        void stop_drawing() const { env.stop_drawing(); }

    private:
        TrainTankEnvironment env;
        // empty: the shooter gets the environment's reward
        std::optional<float> shell_discount;
        // rad, the yaw to the target past which the elevation command is replaced by 0
        std::optional<float> held_elevation;
        std::mt19937 site_rng;
        // m, from the centre of the map to the centre of the spawn square, on each axis
        std::uniform_real_distribution<float> site_distribution;
        bool over;
        DuelResult result;
        core::State last_state;
        core::Action last_action{IDLE};
        std::vector<Decision> decisions;
        std::vector<Shot> shots;

        // 1 per hit, times the discount once per shell fired before the one that hits
        static float discounted_hits(const model::RewardDetail &detail, const float discount) {
            float paid = 0.f;
            for (const auto &shell: detail.landed_shells)
                if (shell.has_hit) paid += std::pow(discount, static_cast<float>(shell.fire_rank));
            return paid;
        }

        // rad, how far above a target the gun points to hit it
        static float shell_drop(const float distance) {
            return std::atan(
                model::GRAVITY * distance / (2.f * model::SHELL_SPEED * model::SHELL_SPEED));
        }

        // the geometry read is one frame late: that frame's aim command is added
        GunPose gun_pose() {
            const auto geometry = env.aim_geometry()[SHOOTER];
            const auto turned = [](const float command, const float radial_velocity) {
                return std::clamp(command, -1.f, 1.f) * radial_velocity * WANTED_FREQUENCY;
            };
            return {
                .distance = geometry.distance,
                .yaw = std::remainder(
                    geometry.yaw
                        + turned(last_action.right_joystick.x, model::ENEMY_TURRET_RADIAL_VELOCITY),
                    2.f * std::numbers::pi_v<float>),
                .pitch = geometry.pitch + shell_drop(geometry.distance)
                         + turned(last_action.right_joystick.y, model::ENEMY_CANON_RADIAL_VELOCITY),
                .elevation =
                    geometry.canon_elevation
                    - turned(last_action.right_joystick.y, model::ENEMY_CANON_RADIAL_VELOCITY)};
        }

        // the environment lays a gun only on a target its shells can reach
        static bool is_laid(const AimGeometry &geometry, const float lay_offset) {
            constexpr float tolerance = 1.f / TO_DEGREES;
            const float bearing = std::atan2(
                geometry.nearest_x - geometry.position_x, geometry.nearest_z - geometry.position_z);
            return std::abs(
                       std::remainder(
                           geometry.canon_heading - bearing - lay_offset,
                           2.f * std::numbers::pi_v<float>))
                   < tolerance;
        }
    };

    // draws nothing: black frames of the asked size
    class BlindRenderer final : public view::AbstractOffscreenRenderer {
    public:
        BlindRenderer(const int width, const int height) : width(width), height(height) {}

        void add_drawable(const std::string &, std::unique_ptr<view::AbstractDrawable>) override {}
        void remove_drawable(const std::string &) override {}
        void draw(const std::vector<std::tuple<std::string, glm::mat4>> &) override {}

        int get_width() const override { return width; }
        int get_height() const override { return height; }

        void make_current() const override {}
        void release_current() const override {}

        glm::mat4 last_view_projection() const override { return glm::mat4(1.f); }

        view::image<uint8_t>
        draw_and_get_frame(const std::vector<std::tuple<std::string, glm::mat4>> &) override {
            return {std::vector<uint8_t>(3 * width * height, 0)};
        }

    private:
        int width;
        int height;
    };

    class BlindContext final : public view::AbstractRenderContext {
    public:
        void make_current() override {}
        void release_current() override {}
    };

    class BlindDrawableFactory final : public view::AbstractDrawableFactory {
    public:
        std::shared_ptr<view::AbstractMesh>
        make_mesh(const std::vector<std::tuple<float, float, float>> &) override {
            return nullptr;
        }
        std::shared_ptr<view::AbstractCubeTexture> make_cube_texture(
            const std::shared_ptr<utils::AbstractResourceFileReader> &,
            const std::filesystem::path &) override {
            return nullptr;
        }
        std::unique_ptr<view::AbstractDrawable>
        make_cube_map(const std::shared_ptr<view::AbstractCubeTexture> &) override {
            return nullptr;
        }
        std::unique_ptr<view::AbstractDrawable>
        make_diffuse(const std::shared_ptr<view::AbstractMesh> &, glm::vec4) override {
            return nullptr;
        }
        std::unique_ptr<view::AbstractDrawable>
        make_hatched(const std::shared_ptr<view::AbstractMesh> &, glm::vec4) override {
            return nullptr;
        }
        std::unique_ptr<view::AbstractDrawable>
        make_pbr(const std::shared_ptr<view::AbstractMesh> &, const view::PbrMaterial &) override {
            return nullptr;
        }
    };

    class BlindBackend final : public view::AbstractGraphicBackend {
    public:
        std::shared_ptr<view::AbstractRenderContext> render_context() override {
            return std::make_shared<BlindContext>();
        }
        std::unique_ptr<view::AbstractOffscreenRenderer> make_offscreen_renderer(
            const int width, const int height, glm::vec3,
            const std::shared_ptr<view::AbstractCamera> &) override {
            return std::make_unique<BlindRenderer>(width, height);
        }
        std::shared_ptr<view::AbstractDrawableFactory> drawable_factory() override {
            return std::make_shared<BlindDrawableFactory>();
        }
        std::string renderer_info() override { return "blind"; }
        void release_thread() override {}
    };

    // the state vector, each component centred on its usual value and divided by its usual spread
    class StateScale {
    public:
        StateScale() {
            std::vector<float> usual, spread;
            const auto add = [&](const std::vector<float> &values, const float block_spread) {
                usual.insert(usual.end(), values.begin(), values.end());
                spread.insert(spread.end(), values.size(), block_spread);
            };

            // chassis: velocity (m/s), forward and up (half length), angular velocity (rad/s)
            add({0.f, 0.f, 0.f}, 2.f);
            add({0.f, 0.f, 0.f}, 0.3f);
            add({0.f, 0.5f, 0.f}, 0.1f);
            add({0.f, 0.f, 0.f}, 0.15f);

            // part relative to the chassis: position (m) and its spread
            const auto add_part = [&](const std::vector<float> &position,
                                      const float position_spread, const float spin_spread) {
                add(position, position_spread);
                add({0.f, 0.f, 0.f}, 0.5f);
                add({0.f, 0.f, 0.f}, 0.8f);
                add({0.f, 0.f, 0.f}, 0.8f);
                add({0.f, 0.f, 0.f}, spin_spread);
            };
            for (const float z: {6.f, 0.f, -6.f})
                for (const float x: {-5.4f, 5.4f}) add_part({x, -2.25f, z}, 0.15f, 2.f);
            add_part({0.f, 2.6f, 2.4f}, 0.15f, 0.8f);
            add_part({0.f, 3.6f, 2.4f}, 2.4f, 0.8f);

            // life ratios, hit direction
            add(std::vector(9, 1.f), 1.f);
            add({0.f, 0.f, 0.f}, 1.f);

            // shells left and cooldown ratios
            add({0.2f}, 0.2f);
            add({0.8f}, 0.2f);

            TORCH_CHECK(usual.size() == model::ENEMY_STATE_VECTOR_SIZE, "state vector layout");
            usual_state = torch::tensor(usual);
            state_spread = torch::tensor(spread);
        }

        torch::Tensor scale(const torch::Tensor &state) const {
            return (state - usual_state) / state_spread;
        }

        TorchState observe(const TorchState &seen) const {
            return {
                seen.get_vision(), seen.get_panorama(), scale(seen.get_state()),
                seen.get_fire_mask()};
        }

    private:
        // [ENEMY_STATE_VECTOR_SIZE]
        torch::Tensor usual_state;
        torch::Tensor state_spread;
    };

    // the learner's input when the angle is given: [scaled state vector, angle columns], no image
    class GivenAngle {
    public:
        static constexpr int NB_COLUMNS = 5;

        TorchState observe(const TorchState &seen, const std::vector<GunPose> &guns) const {
            const auto nb_duels = static_cast<int64_t>(guns.size());

            std::vector<float> columns;
            for (const auto &gun: guns)
                columns.insert(
                    columns.end(),
                    {std::sin(gun.yaw), std::cos(gun.yaw), std::tanh(gun.yaw / NEAR_ANGLE),
                     gun.pitch / PITCH_SPREAD, std::tanh(gun.pitch / NEAR_ANGLE)});

            const auto no_image = torch::zeros({nb_duels, 3, 1, 1}, torch::kUInt8);
            return {
                no_image, no_image,
                torch::cat(
                    {state_scale.scale(seen.get_state()),
                     torch::tensor(columns).reshape({nb_duels, NB_COLUMNS})},
                    1),
                seen.get_fire_mask()};
        }

        // the perfect shooter, on the learner's columns alone
        static std::vector<core::Action> perfect_actions(const TorchState &state) {
            const auto columns = state.get_state().slice(1, -NB_COLUMNS).contiguous();
            const auto values = columns.accessor<float, 2>();

            std::vector<core::Action> actions;
            for (int i = 0; i < columns.size(0); i++)
                actions.push_back(aim_action(
                    std::atan2(values[i][0], values[i][1]), values[i][3] * PITCH_SPREAD));
            return actions;
        }

        // ppo_liquid with the wider input, its image encoders cut down to one 1x1 channel
        static std::unique_ptr<AbstractTorchAgentFactory>
        create_factory(const argparse::ArgumentParser &parser, const torch::Device device) {
            // halvings from the vision and the panorama down to 1x1
            constexpr int vision_layers = 8;
            constexpr int panorama_layers = 10;

            const auto channels = [](const int nb_layers) {
                std::vector<std::tuple<int, int>> result(nb_layers, {1, 1});
                result.front() = {3, 1};
                return result;
            };

            auto params = read_cli_fields(parser, liquid_ppo_cli_fields());
            params.vision_channels = channels(vision_layers);
            params.group_norm_nums = std::vector(vision_layers, 1);
            params.panorama_channels = channels(panorama_layers);
            params.panorama_group_norm_nums = std::vector(panorama_layers, 1);
            params.panorama_output_channels = 1;

            return std::make_unique<LiquidPpoTorchAgentFactory>(
                model::ENEMY_STATE_VECTOR_SIZE + NB_COLUMNS, model::ENEMY_NB_CONTINUOUS_ACTION,
                model::ENEMY_NB_DISCRETE_ACTION, device, params);
        }

    private:
        // rad, the angle past which a shell starts to miss
        static constexpr float NEAR_ANGLE = 4.f / TO_DEGREES;
        // rad
        static constexpr float PITCH_SPREAD = 0.15f;

        StateScale state_scale;
    };

    // runs the task of every duel on NB_WORKERS threads
    void for_each_duel(
        const std::shared_ptr<view::AbstractGraphicBackend> &graphics_backend, const int nb_duels,
        const std::function<void(int)> &task) {
        std::atomic next = 0;
        std::vector<std::future<void>> workers;
        for (int w = 0; w < NB_WORKERS; w++)
            workers.push_back(std::async(std::launch::async, [&] {
                for (int i = next++; i < nb_duels; i = next++) task(i);
                graphics_backend->release_thread();
            }));
        for (auto &worker: workers) worker.get();
    }

    // the gun at every decision and the outcome of every shell, of the duels a shooter only plays
    class AimCsv {
    public:
        explicit AimCsv(const std::filesystem::path &output_folder)
            : aim(output_folder / "aim.csv"), shots(output_folder / "shots.csv") {
            aim << "episode;duel;decision;distance;yaw_deg;pitch_deg;elevation_deg;"
                   "aim_x;aim_y;fired;zoom\n";
            shots << "episode;duel;offset_deg;rank;decision;distance;yaw_deg;pitch_deg;landed;hit;"
                     "miss_distance\n";
        }

        void append(const int episode, const int duel_index, const IdleDuel &duel) {
            const auto &decisions = duel.get_decisions();
            for (int d = 0; d < decisions.size(); d++) {
                const auto &[gun, action, fired] = decisions[d];
                aim << episode << ';' << duel_index << ';' << d << ';' << gun.distance << ';'
                    << gun.yaw * TO_DEGREES << ';' << gun.pitch * TO_DEGREES << ';'
                    << gun.elevation * TO_DEGREES << ';' << action.right_joystick.x << ';'
                    << action.right_joystick.y << ';' << fired << ';' << action.zoom_button.pressed
                    << '\n';
            }

            for (int rank = 0; rank < duel.get_shots().size(); rank++) {
                const auto &[decision, landed] = duel.get_shots()[rank];
                const auto &gun = decisions[decision].gun;
                shots << episode << ';' << duel_index << ';'
                      << duel.get_result().offset * TO_DEGREES << ';' << rank << ';' << decision
                      << ';' << gun.distance << ';' << gun.yaw * TO_DEGREES << ';'
                      << gun.pitch * TO_DEGREES << ';' << landed.has_value() << ';'
                      << (landed && landed->has_hit) << ';';
                if (landed) shots << landed->miss_distance;
                shots << '\n';
            }
        }

    private:
        std::ofstream aim;
        std::ofstream shots;
    };

    double seconds_since(const std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
}// namespace

// Idle duel: the current learner against a motionless target that never fires.
int main(const int argc, char **argv) {
    // declared before the parser: add_subparser keeps references on the subparsers
    const auto algorithms = make_agent_clis();

    argparse::ArgumentParser parser("arenai_agent_idle_duel");
    parser.add_argument("--output_folder").required();
    parser.add_argument("--resources_folder").required();
    parser.add_argument("--shooter")
        .default_value(std::string("learning"))
        .choices("learning", "saved", "untrained", "perfect");
    parser.add_argument("--save").default_value(std::string());
    parser.add_argument("--nb_duels").scan<'i', int>().default_value(32);
    parser.add_argument("--spawn_side").scan<'g', float>().default_value(60.f);
    parser.add_argument("--site_reach").scan<'g', float>().default_value(0.f);
    parser.add_argument("--min_offset_deg").scan<'g', float>().default_value(0.f);
    parser.add_argument("--max_episode_steps").scan<'i', int>().default_value(30 * 30);
    parser.add_argument("--nb_steps").scan<'i', int>().default_value(100000);
    parser.add_argument("--save_every").scan<'i', int>().default_value(10000);
    parser.add_argument("--seed").scan<'i', int>().default_value(1337);
    parser.add_argument("--given_angle").default_value(false).implicit_value(true);
    parser.add_argument("--scaled_state").default_value(false).implicit_value(true);
    parser.add_argument("--shell_discount").scan<'g', float>();
    parser.add_argument("--held_elevation_deg").scan<'g', float>();
    parser.add_argument("--cuda").default_value(false).implicit_value(true);
    for (const auto &[name, subparser, create_agent]: algorithms) parser.add_subparser(*subparser);
    parser.parse_args(argc, argv);

    const AgentCli *selected_algorithm = &algorithms.front();
    for (const auto &algorithm: algorithms)
        if (parser.is_subcommand_used(algorithm.name)) selected_algorithm = &algorithm;

    const std::filesystem::path output_folder(parser.get<std::string>("--output_folder"));
    const std::filesystem::path resources_folder(parser.get<std::string>("--resources_folder"));
    const auto shooter = parser.get<std::string>("--shooter");
    const bool learning = shooter == "learning";
    const int nb_duels = parser.get<int>("--nb_duels");
    const float spawn_side = parser.get<float>("--spawn_side");
    const float site_reach = parser.get<float>("--site_reach");
    if (site_reach < 0.f) throw std::runtime_error("--site_reach must not be negative");
    const float min_offset = parser.get<float>("--min_offset_deg") / TO_DEGREES;
    if (min_offset >= std::numbers::pi_v<float>)
        throw std::runtime_error("--min_offset_deg must be under 180");
    const int max_episode_steps = parser.get<int>("--max_episode_steps");
    const int nb_steps = parser.get<int>("--nb_steps");
    const int seed = parser.get<int>("--seed");
    const auto shell_discount = parser.present<float>("--shell_discount");
    if (shell_discount && (*shell_discount <= 0.f || *shell_discount > 1.f))
        throw std::runtime_error("--shell_discount must be in ]0, 1]");
    const auto held_elevation_deg = parser.present<float>("--held_elevation_deg");
    if (held_elevation_deg && learning)
        throw std::runtime_error("--held_elevation_deg holds the gun of a shooter that only plays");
    const auto held_elevation =
        held_elevation_deg ? std::optional(*held_elevation_deg / TO_DEGREES) : std::nullopt;

    // a save is loaded, and played, on the CPU
    const auto device = parser.get<bool>("--cuda") && shooter != "saved"
                            ? torch::Device(torch::kCUDA)
                            : torch::Device(torch::kCPU);
    if (device.is_cuda()) at::globalContext().setBenchmarkCuDNN(true);
    torch::manual_seed(seed);

    std::optional<GivenAngle> given_angle;
    if (parser.get<bool>("--given_angle")) {
        if (selected_algorithm->name != "ppo_liquid")
            throw std::runtime_error("--given_angle trains and plays ppo_liquid only");
        given_angle.emplace();
    }

    std::optional<StateScale> state_scale;
    if (parser.get<bool>("--scaled_state")) {
        if (given_angle) throw std::runtime_error("--given_angle already scales the state vector");
        state_scale.emplace();
    }

    const auto factory = given_angle
                             ? GivenAngle::create_factory(*selected_algorithm->parser, device)
                             : selected_algorithm->create_factory(device);
    const auto agent = factory->get_agent();
    const auto collector = factory->get_collector();
    const auto trainer = factory->get_trainer();

    if (shooter == "saved") {
        const auto loadable = std::dynamic_pointer_cast<TorchLiquidPpoAgent>(agent);
        if (!loadable) throw std::runtime_error("--shooter saved plays ppo_liquid saves only");
        loadable->load(parser.get<std::string>("--save"));
    }

    std::filesystem::create_directories(output_folder);
    if (std::filesystem::exists(output_folder / "duels.csv"))
        throw std::runtime_error((output_folder / "duels.csv").string() + " already exists");

    nlohmann::json config = {
        {"train",
         {{"output_folder", output_folder.string()},
          {"resources_folder", resources_folder.string()},
          {"max_episode_steps", max_episode_steps},
          {"nb_steps", nb_steps},
          {"save_every", parser.get<int>("--save_every")},
          {"cuda", device.is_cuda()}}},
        {"environment",
         {{"wanted_frequency", WANTED_FREQUENCY},
          {"action_repeat", ACTION_REPEAT},
          {"nb_tanks", nb_duels},
          {"idle_duel", true},
          {"min_spawn_side", spawn_side},
          {"max_spawn_side", spawn_side},
          {"site_reach", site_reach},
          {"min_offset_deg", parser.get<float>("--min_offset_deg")}}},
        {"shooter", shooter},
        {"seed", seed},
        {"agent", factory->get_config()}};
    if (given_angle) config["environment"]["given_angle"] = true;
    if (state_scale) config["environment"]["scaled_state"] = true;
    if (shell_discount) config["environment"]["shell_discount"] = *shell_discount;
    if (held_elevation_deg) config["environment"]["held_elevation_deg"] = *held_elevation_deg;
    std::ofstream(output_folder / "config.json") << config.dump(4) << std::endl;

    std::shared_ptr<view::AbstractGraphicBackend> graphics_backend;
    if (given_angle) graphics_backend = std::make_shared<BlindBackend>();
    else graphics_backend = view::make_vulkan_backend();
    std::vector<std::unique_ptr<IdleDuel>> duels;
    for (int i = 0; i < nb_duels; i++)
        duels.push_back(
            std::make_unique<IdleDuel>(
                graphics_backend, resources_folder, max_episode_steps, factory->discount_factor(),
                shell_discount, site_reach, held_elevation));

    auto metrics = trainer->get_metrics();
    const auto csv_only_metrics = trainer->get_csv_only_metrics();
    metrics.insert(metrics.end(), csv_only_metrics.begin(), csv_only_metrics.end());
    std::unique_ptr<MetricCsvSaver> metric_csv_saver;
    std::unique_ptr<AgentSaver> saver;
    if (learning) {
        metric_csv_saver = std::make_unique<MetricCsvSaver>(output_folder, metrics, 900);
        saver =
            std::make_unique<AgentSaver>(trainer, output_folder, parser.get<int>("--save_every"));
    }

    std::ofstream duels_csv(output_folder / "duels.csv");
    duels_csv
        << "index;episode;duel;distance;offset_deg;fired;hits;killed;lost;dry;decisions;paid\n";

    std::unique_ptr<AimCsv> aim_csv;
    if (!learning) aim_csv = std::make_unique<AimCsv>(output_folder);

    const auto observe = [&](const TorchState &seen) {
        if (state_scale) return state_scale->observe(seen);
        if (!given_angle) return seen;
        std::vector<GunPose> guns;
        for (const auto &duel: duels) guns.push_back(duel->current_gun());
        return given_angle->observe(seen, guns);
    };

    std::mt19937 lay_rng(seed);
    std::uniform_real_distribution lay_distribution(
        -std::numbers::pi_v<float>, std::numbers::pi_v<float>);
    const auto start = std::chrono::steady_clock::now();
    double reset_seconds = 0.;

    int step = 0;
    for (int episode = 0; step < nb_steps; episode++) {
        const auto reset_start = std::chrono::steady_clock::now();
        std::vector<float> lay_offsets(nb_duels);
        for (auto &lay_offset: lay_offsets) do
                lay_offset = lay_distribution(lay_rng);
            while (std::abs(lay_offset) < min_offset);
        std::vector<core::State> first_states(nb_duels);
        // the first reset fills the shared shape caches alone
        if (episode == 0) duels[0]->reset(spawn_side, lay_offsets[0]);
        for_each_duel(graphics_backend, nb_duels, [&](const int i) {
            first_states[i] = duels[i]->reset(spawn_side, lay_offsets[i]);
        });
        reset_seconds += seconds_since(reset_start);

        auto state = observe(TorchState(first_states));
        const auto is_over = [](const auto &duel) { return duel->is_over(); };

        while (!std::ranges::all_of(duels, is_over)) {
            std::vector<core::Action> actions;
            if (shooter == "perfect" && given_angle) actions = GivenAngle::perfect_actions(state);
            else if (shooter == "perfect")
                for (const auto &duel: duels) actions.push_back(duel->perfect_action());
            else actions = agent->act(state.to(device), learning).to_actions();

            std::vector<TankStep> steps(nb_duels);
            for_each_duel(graphics_backend, nb_duels, [&](const int i) {
                steps[i] = duels[i]->step(actions[i]);
            });
            const TorchStep torch_step(steps);
            state = observe(torch_step.get_states());

            step++;
            if (!learning) continue;

            collector->on_transition(
                torch_step.get_rewards(), torch_step.get_is_done(), torch_step.get_is_truncated());
            trainer->step();
            saver->attempt_save();
            metric_csv_saver->attempt_append_to_csv();
        }

        // re-draws the recurrent states too
        collector->on_episode_end(state);

        int fired = 0, hits = 0, killed = 0;
        for (int i = 0; i < nb_duels; i++) {
            const auto &result = duels[i]->get_result();
            fired += result.fired;
            hits += result.hits;
            killed += result.killed;
            duels_csv << step << ';' << episode << ';' << i << ';' << result.distance << ';'
                      << result.offset * TO_DEGREES << ';' << result.fired << ';' << result.hits
                      << ';' << result.killed << ';' << result.lost << ';' << result.dry << ';'
                      << result.decisions << ';' << result.paid << '\n';
            if (aim_csv) aim_csv->append(episode, i, *duels[i]);
            duels[i]->stop_drawing();
        }
        duels_csv.flush();

        std::cout << "index " << step << " episode " << episode << " hit/shell "
                  << static_cast<float>(hits) / static_cast<float>(std::max(fired, 1)) << " killed "
                  << killed << '/' << nb_duels << " elapsed "
                  << static_cast<int>(seconds_since(start)) << " s (resets "
                  << static_cast<int>(reset_seconds) << " s)" << std::endl;
    }

    return 0;
}
