#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numbers>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <argparse/argparse.hpp>
#include <nlohmann/json.hpp>
#include <torch/torch.h>

#include <arenai_model/constants.h>
#include <arenai_model/shell_economy.h>
#include <arenai_view/backend.h>

#include "./agents/ppo_liquid/liquid_hidden_state.h"
#include "./agents/sac/sac_discrete.h"
#include "./agents/torch_types.h"
#include "./core/drawn_shell_economy.h"
#include "./core/lay_offset.h"
#include "./core/train_environment.h"
#include "./distributions/bernoulli.h"
#include "./distributions/gaussian_tanh.h"
#include "./networks/actor.h"
#include "./networks/q_function.h"
#include "./networks/recurrent/liquid_actor.h"
#include "./networks/recurrent/liquid_critic.h"
#include "./networks_utils/torch_loader.h"

using namespace arenai;
using namespace arenai::agent;

namespace {
    // dir_x, dir_y lead the continuous actions, the aim ones follow
    constexpr int NB_DIRECTION_ACTIONS = 2;
}// namespace

int main(const int argc, char **argv) {
    argparse::ArgumentParser parser("arenai probe");

    parser.add_argument("--run_folder").required();
    parser.add_argument("--save").required();
    parser.add_argument("--resources_folder").required();
    parser.add_argument("--output").required();
    parser.add_argument("--nb_episodes").scan<'i', int>().default_value(4);
    parser.add_argument("--spawn_side").scan<'g', float>().default_value(550.f);
    parser.add_argument("--min_initial_shells")
        .scan<'i', int>()
        .default_value(model::GAME_SHELL_ECONOMY.initial_shells);
    parser.add_argument("--max_initial_shells")
        .scan<'i', int>()
        .default_value(model::GAME_SHELL_ECONOMY.initial_shells);
    parser.add_argument("--shells_per_hit")
        .scan<'i', int>()
        .default_value(model::GAME_SHELL_ECONOMY.shells_per_hit);
    parser.add_argument("--max_shells")
        .scan<'i', int>()
        .default_value(model::GAME_SHELL_ECONOMY.max_shells);
    parser.add_argument("--cuda").default_value(false).implicit_value(true);
    parser.add_argument("--deterministic").default_value(false).implicit_value(true);
    parser.add_argument("--features").default_value(std::string());
    parser.add_argument("--panorama_features").default_value(std::string());
    parser.add_argument("--frames").default_value(std::string());
    parser.add_argument("--panoramas").default_value(std::string());
    parser.add_argument("--shadow_save").default_value(std::string());
    parser.add_argument("--frames_every").scan<'i', int>().default_value(5);
    parser.add_argument("--zoom")
        .default_value(std::string("policy"))
        .choices("policy", "on", "off");
    parser.add_argument("--oracle").default_value(false).implicit_value(true);
    parser.add_argument("--oracle_fov").scan<'g', float>().default_value(360.f);
    parser.add_argument("--oracle_policy_yaw").default_value(false).implicit_value(true);
    parser.add_argument("--oracle_policy_pitch").default_value(false).implicit_value(true);
    parser.add_argument("--oracle_policy_fire").default_value(false).implicit_value(true);
    parser.add_argument("--oracle_camera_center").default_value(false).implicit_value(true);
    parser.add_argument("--oracle_tolerance").scan<'g', float>().default_value(1.f);
    parser.add_argument("--detrend_canon_x_steps").scan<'i', int>().default_value(0);
    parser.add_argument("--reset_hidden_at").scan<'i', int>().default_value(-1);
    parser.add_argument("--jump_every").scan<'i', int>().default_value(0);
    parser.add_argument("--jump_deg").scan<'g', float>().default_value(45.f);
    parser.add_argument("--jump_sd").scan<'g', float>().default_value(0.f);
    parser.add_argument("--swap_panorama").default_value(false).implicit_value(true);
    parser.add_argument("--sde_every").scan<'i', int>().default_value(0);
    parser.add_argument("--aim_period").scan<'i', int>().default_value(1);
    parser.add_argument("--brake_below").scan<'g', float>().default_value(0.f);
    parser.add_argument("--vernier").scan<'g', float>().default_value(0.f);
    parser.add_argument("--idle_every").scan<'i', int>().default_value(0);
    parser.add_argument("--fire_within").scan<'g', float>().default_value(0.f);
    parser.add_argument("--fire_under").scan<'g', float>().default_value(0.f);
    parser.add_argument("--fire_under_tanks").scan<'i', int>().default_value(0);
    parser.add_argument("--fire_hold_seconds")
        .scan<'g', float>()
        .nargs(argparse::nargs_pattern::at_least_one)
        .default_value(std::vector<float>{});
    parser.add_argument("--fire_draw_every").scan<'i', int>().default_value(0);
    parser.add_argument("--spawn")
        .default_value(std::string("built"))
        .choices("built", "laid", "laid_drawn");
    parser.add_argument("--max_steps").scan<'i', int>().default_value(0);
    parser.add_argument("--seed").scan<'i', int>().default_value(0);
    parser.add_argument("--vision_num_threads")
        .scan<'i', int>()
        .default_value(static_cast<int>(std::thread::hardware_concurrency()));

    parser.parse_args(argc, argv);

    const std::filesystem::path run_folder(parser.get<std::string>("--run_folder"));
    const std::filesystem::path save_folder = run_folder / parser.get<std::string>("--save");
    const std::filesystem::path resources_folder(parser.get<std::string>("--resources_folder"));
    const std::filesystem::path output(parser.get<std::string>("--output"));
    const int nb_episodes = parser.get<int>("--nb_episodes");
    const float spawn_side = parser.get<float>("--spawn_side");
    const DrawnShellEconomy shell_economy{
        .min_initial_shells = parser.get<int>("--min_initial_shells"),
        .max_initial_shells = parser.get<int>("--max_initial_shells"),
        .shells_per_hit = parser.get<int>("--shells_per_hit"),
        .max_shells = parser.get<int>("--max_shells")};
    const bool deterministic = parser.get<bool>("--deterministic");
    const int detrend_canon_x_steps = parser.get<int>("--detrend_canon_x_steps");
    const int reset_hidden_at = parser.get<int>("--reset_hidden_at");
    const int jump_every = parser.get<int>("--jump_every");
    const float jump_deg = parser.get<float>("--jump_deg");
    const float jump_sd = parser.get<float>("--jump_sd");
    const bool swap_panorama = parser.get<bool>("--swap_panorama");
    const int sde_every = parser.get<int>("--sde_every");
    const int aim_period = parser.get<int>("--aim_period");
    const float brake_below =
        parser.get<float>("--brake_below") * std::numbers::pi_v<float> / 180.f;
    const float vernier = parser.get<float>("--vernier") * std::numbers::pi_v<float> / 180.f;
    const int idle_every = parser.get<int>("--idle_every");
    const float fire_within = parser.get<float>("--fire_within");
    const float fire_under = parser.get<float>("--fire_under") * std::numbers::pi_v<float> / 180.f;
    const int fire_under_tanks = parser.get<int>("--fire_under_tanks");
    const auto fire_hold_seconds = parser.get<std::vector<float>>("--fire_hold_seconds");
    const int fire_draw_every = parser.get<int>("--fire_draw_every");
    const auto spawn = parser.get<std::string>("--spawn");
    const int max_steps = parser.get<int>("--max_steps");
    const int seed = parser.get<int>("--seed");
    // 0 keeps the default stream of torch
    if (seed != 0) torch::manual_seed(seed);
    const auto panorama_features_path = parser.get<std::string>("--panorama_features");
    const auto zoom_mode = parser.get<std::string>("--zoom");
    const bool oracle = parser.get<bool>("--oracle");
    const bool oracle_policy_yaw = parser.get<bool>("--oracle_policy_yaw");
    const bool oracle_policy_pitch = parser.get<bool>("--oracle_policy_pitch");
    const bool oracle_policy_fire = parser.get<bool>("--oracle_policy_fire");
    const bool oracle_camera_center = parser.get<bool>("--oracle_camera_center");
    const float oracle_tolerance =
        parser.get<float>("--oracle_tolerance") * std::numbers::pi_v<float> / 180.f;
    const float oracle_half_yaw =
        std::min(parser.get<float>("--oracle_fov"), 360.f) * std::numbers::pi_v<float> / 360.f;

    const torch::Device device =
        parser.get<bool>("--cuda") ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);

    nlohmann::json config;
    std::ifstream(run_folder / "config.json") >> config;
    const auto &agent_config = config.at("agent");
    const auto &env_config = config.at("environment");

    const float wanted_frequency = env_config.at("wanted_frequency").get<float>();
    const int nb_tanks = env_config.at("nb_tanks").get<int>();
    const int action_repeat = env_config.at("action_repeat").get<int>();
    const int max_episode_steps = config.at("train").at("max_episode_steps").get<int>();

    // what the probe needs from an actor, whatever its family (ppo_liquid, sac or ppg)
    struct ProbeActorOutput {
        torch::Tensor mu, sigma, discrete;
        // empty for actors without an exposed feature layer (ppg)
        torch::Tensor features, vision_features;
        // actor panorama encoding, empty unless --panorama_features (ppo_liquid)
        torch::Tensor panorama_features;
        // [N, 1] critic state value in scaled-return units, empty without a state-value critic
        torch::Tensor value;
        // [N, 1] the same critic step with one shell less in the reserve input, empty without one
        torch::Tensor value_one_shell_less;
        // second checkpoint fed the same observations, never acting; empty without --shadow_save
        torch::Tensor shadow_mu, shadow_sigma, shadow_discrete;
        // actor σ head on the shadow's features, shadow σ head on the actor's; empty without shadow
        torch::Tensor cross_sigma, shadow_cross_sigma;
    };
    std::function<ProbeActorOutput(
        const torch::Tensor &, const torch::Tensor &, const torch::Tensor &)>
        act;
    std::function<void()> reset_hidden = [] {};
    // [N, 3 × nb_aim] ∂E[min Q], ∂E[Q1], ∂E[Q2] /∂a_aim at the mode, undefined without a critic
    std::function<torch::Tensor(const TorchState &, const torch::Tensor &, const torch::Tensor &)>
        canon_q_gradient = [](const TorchState &, const torch::Tensor &, const torch::Tensor &) {
            return torch::Tensor();
        };

    const auto vision_channels =
        agent_config.at("vision_channels").get<std::vector<std::tuple<int, int>>>();
    const auto group_norm_nums = agent_config.at("group_norm_nums").get<std::vector<int>>();
    const auto panorama_channels =
        agent_config.at("panorama_channels").get<std::vector<std::tuple<int, int>>>();
    const auto panorama_group_norm_nums =
        agent_config.at("panorama_group_norm_nums").get<std::vector<int>>();
    const int panorama_output_channels = agent_config.at("panorama_output_channels").get<int>();
    const std::vector initial_discrete_probas{
        agent_config.at("initial_fire_proba").get<float>(),
        agent_config.at("initial_zoom_proba").get<float>()};

    const bool is_ppg = agent_config.contains("beta_clone");
    const bool is_sac = !is_ppg && !agent_config.contains("neuron_number");
    std::cout << "actor family : " << (is_ppg ? "ppg" : is_sac ? "sac" : "ppo_liquid") << std::endl;

    if (is_ppg) {
        const auto actor = std::make_shared<DistillationActor>(
            model::ENEMY_STATE_VECTOR_SIZE, model::ENEMY_NB_CONTINUOUS_ACTION,
            model::ENEMY_NB_DISCRETE_ACTION, agent_config.at("hidden_size_sensors").get<int>(),
            agent_config.at("actor_hidden_sizes").get<std::vector<int>>(), vision_channels,
            group_norm_nums, panorama_channels, panorama_group_norm_nums, panorama_output_channels,
            agent_config.at("initial_sigma").get<float>(), initial_discrete_probas);
        load_torch(save_folder, actor, "actor.pt");
        actor->to(device);
        actor->eval();

        act = [actor](
                  const torch::Tensor &vision, const torch::Tensor &panorama,
                  const torch::Tensor &sensors) {
            auto out = actor->act(vision, panorama, sensors);
            return ProbeActorOutput{.mu = out.mu, .sigma = out.sigma, .discrete = out.discrete};
        };
    } else if (is_sac) {
        const auto make_encoder = [&] {
            return std::make_shared<StateEncoder>(
                model::ENEMY_STATE_VECTOR_SIZE, agent_config.at("hidden_size_sensors").get<int>(),
                vision_channels, group_norm_nums, panorama_channels, panorama_group_norm_nums,
                panorama_output_channels);
        };
        const auto actor_encoder = make_encoder();
        const auto actor = std::make_shared<SacActor>(
            actor_encoder, model::ENEMY_NB_CONTINUOUS_ACTION, model::ENEMY_NB_DISCRETE_ACTION,
            agent_config.at("actor_hidden_sizes").get<std::vector<int>>(),
            agent_config.at("initial_sigma").get<float>(), initial_discrete_probas);
        load_torch(save_folder, actor, "actor.pt");
        actor->to(device);
        actor->eval();

        const auto critic = std::make_shared<TwinQNetwork>(
            make_encoder(), model::ENEMY_NB_CONTINUOUS_ACTION, model::ENEMY_NB_DISCRETE_ACTION,
            agent_config.at("critic_hidden_sizes").get<std::vector<int>>());
        load_torch(save_folder, critic, "critic.pt");
        critic->to(device);
        critic->eval();

        act = [actor, actor_encoder, critic](
                  const torch::Tensor &vision, const torch::Tensor &panorama,
                  const torch::Tensor &sensors) {
            auto out = actor->act(vision, panorama, sensors);
            // features: encoding saved with the actor, vision_features: saved with the critic
            return ProbeActorOutput{
                .mu = out.mu,
                .sigma = out.sigma,
                .discrete = out.discrete,
                .features = actor_encoder->forward(vision, panorama, sensors),
                .vision_features = critic->encode(vision, panorama, sensors)};
        };

        canon_q_gradient = [critic, device](
                               const TorchState &state, const torch::Tensor &mu,
                               const torch::Tensor &discrete) {
            const auto vision = state.get_vision().to(device);
            const auto panorama = state.get_panorama().to(device);
            const auto sensors = state.get_state().to(device);
            const auto mask =
                TorchState::discrete_action_mask(state.get_fire_mask(), discrete.size(-1))
                    .to(device);
            const auto action = gaussian_tanh_mode(mu.to(device)).detach().requires_grad_(true);
            const auto [q1, q2] = critic->q(vision, panorama, sensors, action);
            const auto joint = discrete_joint(discrete.to(device), mask);
            const auto value = (joint.probas * torch::min(q1, q2)).sum();
            const auto value_1 = (joint.probas * q1).sum();
            const auto value_2 = (joint.probas * q2).sum();
            const auto gradient_of = [&action](const torch::Tensor &v) {
                return torch::autograd::grad({v}, {action}, {}, true)[0].slice(
                    1, NB_DIRECTION_ACTIONS);
            };
            return torch::cat({gradient_of(value), gradient_of(value_1), gradient_of(value_2)}, 1)
                .cpu();
        };
    } else {
        const auto actor = std::make_shared<LiquidActor>(
            model::ENEMY_STATE_VECTOR_SIZE, model::ENEMY_NB_CONTINUOUS_ACTION,
            model::ENEMY_NB_DISCRETE_ACTION, agent_config.at("hidden_size_sensors").get<int>(),
            vision_channels, group_norm_nums, panorama_channels, panorama_group_norm_nums,
            panorama_output_channels, agent_config.at("neuron_number").get<int>(),
            agent_config.at("unfolding_steps").get<int>(), agent_config.at("delta_t").get<float>(),
            agent_config.at("initial_sigma").get<float>(), initial_discrete_probas);
        load_torch(save_folder, actor, "actor.pt");
        actor->to(device);
        actor->eval();

        const auto critic = std::make_shared<LiquidCritic>(
            model::ENEMY_STATE_VECTOR_SIZE, agent_config.at("hidden_size_sensors").get<int>(),
            vision_channels, group_norm_nums, panorama_channels, panorama_group_norm_nums,
            panorama_output_channels, agent_config.at("neuron_number").get<int>(),
            agent_config.at("unfolding_steps").get<int>(), agent_config.at("delta_t").get<float>());
        load_torch(save_folder, critic, "critic.pt");
        critic->to(device);
        critic->eval();

        const auto shadow_save = parser.get<std::string>("--shadow_save");
        std::shared_ptr<LiquidActor> shadow;
        if (!shadow_save.empty()) {
            shadow = std::make_shared<LiquidActor>(
                model::ENEMY_STATE_VECTOR_SIZE, model::ENEMY_NB_CONTINUOUS_ACTION,
                model::ENEMY_NB_DISCRETE_ACTION, agent_config.at("hidden_size_sensors").get<int>(),
                vision_channels, group_norm_nums, panorama_channels, panorama_group_norm_nums,
                panorama_output_channels, agent_config.at("neuron_number").get<int>(),
                agent_config.at("unfolding_steps").get<int>(),
                agent_config.at("delta_t").get<float>(),
                agent_config.at("initial_sigma").get<float>(), initial_discrete_probas);
            load_torch(run_folder / shadow_save, shadow, "actor.pt");
            shadow->to(device);
            shadow->eval();
        }
        const auto shadow_hidden = shadow ? std::make_shared<LiquidHiddenState>(shadow) : nullptr;

        const auto hidden_state = std::make_shared<LiquidHiddenState>(actor);
        const auto critic_x = std::make_shared<torch::Tensor>();
        reset_hidden = [hidden_state, shadow_hidden, critic_x] {
            hidden_state->reset();
            if (shadow_hidden) shadow_hidden->reset();
            *critic_x = torch::Tensor();
        };
        const auto panorama_encoder = panorama_features_path.empty()
                                          ? nullptr
                                          : std::dynamic_pointer_cast<PanoramaEncoder>(
                                                actor->named_children()["panorama_encoder"]);
        const float one_shell_ratio = 1.f / static_cast<float>(shell_economy.max_shells);
        act = [actor, hidden_state, shadow, shadow_hidden, critic, critic_x, panorama_encoder,
               one_shell_ratio](
                  const torch::Tensor &vision, const torch::Tensor &panorama,
                  const torch::Tensor &sensors) {
            const auto x_t = hidden_state->get(vision.size(0));
            auto out = actor->act(vision, panorama, sensors, x_t);
            hidden_state->set(out.next_x);

            torch::Tensor shadow_mu, shadow_sigma, shadow_discrete, cross_sigma, shadow_cross_sigma;
            if (shadow) {
                const auto shadow_out =
                    shadow->act(vision, panorama, sensors, shadow_hidden->get(vision.size(0)));
                shadow_hidden->set(shadow_out.next_x);
                shadow_mu = shadow_out.mu;
                shadow_sigma = shadow_out.sigma;
                shadow_discrete = shadow_out.discrete;
                const auto sigma_head = [](LiquidActor &a) {
                    return a.named_children()["sigma"]->as<torch::nn::Sequential>();
                };
                cross_sigma = sigma_head(*actor)->forward(shadow_out.features);
                shadow_cross_sigma = sigma_head(*shadow)->forward(out.features);
            }

            if (!critic_x->defined())
                *critic_x = critic->initial_state(static_cast<int>(vision.size(0)));
            const auto [value, next_critic_x] = critic->value(vision, panorama, sensors, *critic_x);
            auto sensors_less = sensors.clone();
            auto shells_less = sensors_less.select(1, model::ENEMY_PROPRIOCEPTION_SIZE);
            shells_less.copy_((shells_less - one_shell_ratio).clamp_min(0.f));
            const auto value_less = critic->value(vision, panorama, sensors_less, *critic_x).value;
            *critic_x = next_critic_x;

            return ProbeActorOutput{
                .mu = out.mu,
                .sigma = out.sigma,
                .discrete = out.discrete,
                .features = out.features,
                .vision_features = out.vision_features,
                .panorama_features =
                    panorama_encoder ? panorama_encoder->forward(panorama) : torch::Tensor(),
                .value = value,
                .value_one_shell_less = value_less,
                .shadow_mu = shadow_mu,
                .shadow_sigma = shadow_sigma,
                .shadow_discrete = shadow_discrete,
                .cross_sigma = cross_sigma,
                .shadow_cross_sigma = shadow_cross_sigma};
        };
    }

    auto graphics_backend = view::make_vulkan_backend();
    std::cout << "Vulkan device : " << graphics_backend->renderer_info() << std::endl;

    const auto env = std::make_unique<TrainTankEnvironment>(
        std::move(graphics_backend), nb_tanks, resources_folder, wanted_frequency,
        max_episode_steps, parser.get<int>("--vision_num_threads"), action_repeat,
        agent_config.at("gamma").get<float>());

    std::ofstream csv(output);
    const auto &action_names = TorchAction::continuous_action_names();
    const std::vector aim_names(action_names.begin() + NB_DIRECTION_ACTIONS, action_names.end());

    csv << "episode;step;tank;distance;yaw;pitch;best_angle;best_distance;can_fire;shells;cooldown;"
           "p_fire;p_zoom;fire";
    for (const auto &name: action_names) csv << ";mu_" << name;
    for (const auto &prefix: {";sigma_", ";act_", ";dq_", ";dq1_", ";dq2_"})
        for (const auto &name: aim_names) csv << prefix << name;
    csv << ";turret_yaw;canon_elevation;canon_relative_elevation;chassis_pitch;chassis_roll;"
           "value;wreck_angle;wreck_distance";
    for (int a = 0; a < NB_DIRECTION_ACTIONS; a++) csv << ";drive_sigma_" << action_names[a];
    csv << ";position_x;position_z;chassis_heading;shadow_p_fire;shadow_p_zoom";
    for (const auto &name: action_names) csv << ";shadow_mu_" << name;
    for (const auto &name: action_names) csv << ";shadow_sigma_" << name;
    for (const auto &name: action_names) csv << ";cross_sigma_" << name;
    for (const auto &name: action_names) csv << ";shadow_cross_sigma_" << name;
    csv << ";nearest_x;nearest_z;value_one_shell_less;fire_draw;fire_gated;"
           "fire_hold_seconds;fire_blocked\n";

    std::ofstream shots_csv(output.parent_path() / (output.stem().string() + "_shots.csv"));
    shots_csv
        << "episode;tank;fire_step;land_step;fire_best_angle;fire_best_distance;fire_distance;"
           "fire_yaw;fire_pitch;shells_at_fire;hit;miss\n";

    std::ofstream rewards_csv(output.parent_path() / (output.stem().string() + "_rewards.csv"));
    std::ofstream jumps_csv;
    if (jump_every > 0) {
        jumps_csv.open(output.parent_path() / (output.stem().string() + "_jumps.csv"));
        jumps_csv << "episode;step;tank;toward;deg;yaw;distance\n";
    }
    std::mt19937 jump_rng(seed);
    std::mt19937 lay_rng(seed);
    std::mt19937 reserve_rng(seed);
    std::mt19937 gate_rng(seed);
    rewards_csv << "episode;step;tank;reward;done;truncated;hit;kill;received;death;fired;hits\n";

    const auto features_path = parser.get<std::string>("--features");
    std::ofstream features_out;
    if (!features_path.empty()) features_out.open(features_path, std::ios::binary);

    std::ofstream panorama_features_out;
    if (!panorama_features_path.empty())
        panorama_features_out.open(panorama_features_path, std::ios::binary);

    const auto frames_path = parser.get<std::string>("--frames");
    const int frames_every = parser.get<int>("--frames_every");
    std::ofstream frames_out;
    if (!frames_path.empty()) frames_out.open(frames_path, std::ios::binary);
    std::ofstream panoramas_out;
    if (const auto panoramas_path = parser.get<std::string>("--panoramas"); !panoramas_path.empty())
        panoramas_out.open(panoramas_path, std::ios::binary);
    constexpr float frames_half_yaw = 39.5f * std::numbers::pi_v<float> / 180.f;

    // a shell at its fire decision
    struct FiredShot {
        int step;
        AimGeometry geometry;
        float shells;
    };

    constexpr float to_degrees = 180.f / std::numbers::pi_v<float>;

    for (int episode = 0; episode < nb_episodes; episode++) {
        reset_hidden();

        // rad off each gun's launch direction on its nearest reachable enemy
        std::vector<float> lay_offsets(nb_tanks, 0.f);
        if (spawn == "laid_drawn")
            for (auto &lay_offset: lay_offsets) lay_offset = sample_lay_offset(lay_rng);

        const auto shell_economies = sample_shell_economies(shell_economy, nb_tanks, reserve_rng);

        // --fire_under_tanks tanks (0: half), drawn per episode, fire only under --fire_under
        std::vector<bool> fire_gated(nb_tanks, false);
        // the one hold of each gated tank: its length (-1: the whole episode), its first decision
        std::vector<float> hold_seconds(nb_tanks, -1.f);
        std::vector<int> hold_start(nb_tanks, -1);
        if (fire_under > 0.f) {
            std::vector<int> order(nb_tanks);
            std::iota(order.begin(), order.end(), 0);
            std::ranges::shuffle(order, gate_rng);
            const int nb_gated = fire_under_tanks > 0 ? fire_under_tanks : nb_tanks / 2;
            for (int k = 0; k < std::min(nb_gated, nb_tanks); k++) {
                fire_gated[order[k]] = true;
                if (!fire_hold_seconds.empty())
                    hold_seconds[order[k]] = fire_hold_seconds[k % fire_hold_seconds.size()];
            }
        }

        const core::SpawnArea spawn_area{
            .center = {0.f, 0.f}, .width = spawn_side, .height = spawn_side};
        auto state = TorchState(
            spawn == "built" ? env->reset(spawn_area, shell_economies)
                             : env->reset_laid(spawn_area, shell_economies, lay_offsets));

        int step = 0;
        bool is_done = false;
        float episode_kills = 0.f;
        int episode_hits = 0, episode_fired = 0;
        auto slow_mu_canon_x = torch::zeros({nb_tanks});
        // per tank, its shots in fire order: the index is the shell's fire rank
        std::vector<std::vector<FiredShot>> shots(nb_tanks);
        // held yaw jump of one tank in four: degrees left to turn, signed command
        std::vector<float> jump_left(nb_tanks, 0.f), jump_command(nb_tanks, 0.f);
        // state-dependent canon noise: weights [tanks, features, 2] redrawn every sde_every decisions
        torch::Tensor sde_weights;
        // canon command held between aim decisions, [tanks, 2]
        torch::Tensor held_canon;
        // uniform number each tank's fire probability is compared to, [tanks], held fire_draw_every decisions
        torch::Tensor fire_draws;

        while (!is_done) {
            if (step == reset_hidden_at) reset_hidden();

            torch::Tensor continuous_action, discrete_action, mu, sigma, discrete, features,
                vision_features, panorama_features, value, value_one_shell_less, shadow_mu,
                shadow_sigma, shadow_discrete, cross_sigma, shadow_cross_sigma;
            {
                torch::NoGradGuard guard;

                // each tank reads the panorama of the previous one
                const auto panorama =
                    swap_panorama ? state.get_panorama().roll(1, 0) : state.get_panorama();

                auto out =
                    act(state.get_vision().to(device), panorama.to(device),
                        state.get_state().to(device));

                mu = out.mu.cpu();
                sigma = out.sigma.cpu();
                discrete = out.discrete.cpu();
                if (out.value.defined()) value = out.value.cpu().reshape({-1});
                if (out.value_one_shell_less.defined())
                    value_one_shell_less = out.value_one_shell_less.cpu().reshape({-1});
                if (out.shadow_mu.defined()) {
                    shadow_mu = out.shadow_mu.cpu();
                    shadow_sigma = out.shadow_sigma.cpu();
                    shadow_discrete = out.shadow_discrete.cpu();
                    cross_sigma = out.cross_sigma.cpu();
                    shadow_cross_sigma = out.shadow_cross_sigma.cpu();
                }
                if (out.features.defined()) {
                    features = out.features.cpu().contiguous();
                    vision_features = out.vision_features.cpu().contiguous();
                }
                if (out.panorama_features.defined())
                    panorama_features = out.panorama_features.cpu().contiguous();

                auto acted_mu = mu;
                if (detrend_canon_x_steps > 0) {
                    slow_mu_canon_x += (mu.select(1, 2) - slow_mu_canon_x)
                                       / static_cast<float>(detrend_canon_x_steps);
                    acted_mu = mu.clone();
                    acted_mu.select(1, 2) -= slow_mu_canon_x;
                }

                if (deterministic) {
                    continuous_action = gaussian_tanh_mode(acted_mu);
                    discrete_action = bernoulli_max_action(discrete);
                } else {
                    continuous_action = gaussian_tanh_sample(acted_mu, sigma).first;
                    discrete_action = bernoulli_sample(discrete);

                    if (fire_draw_every > 0) {
                        if (step % fire_draw_every == 0) fire_draws = torch::rand({nb_tanks});
                        // fire iff the held draw is under the fire probability: probability p across tanks
                        discrete_action.select(1, 0).copy_(
                            (fire_draws < discrete.select(1, 0)).to(discrete_action.dtype()));
                    }

                    if (sde_every > 0 && features.defined()) {
                        if (step % sde_every == 0)
                            sde_weights = torch::randn({nb_tanks, features.size(1), 2});
                        // unit-variance noise, a fixed function of the features inside a window
                        const auto phi = features / features.norm(2, 1, true).clamp_min(1e-6);
                        const auto eps = torch::einsum("tf,tfc->tc", {phi, sde_weights});
                        const auto canon = torch::indexing::Slice(2, 4);
                        continuous_action.index_put_(
                            {torch::indexing::Slice(), canon},
                            torch::tanh(
                                acted_mu.index({torch::indexing::Slice(), canon})
                                + sigma.index({torch::indexing::Slice(), canon}) * eps));
                    }
                    if (aim_period > 1) {
                        const auto canon = torch::indexing::Slice(2, 4);
                        if (step % aim_period == 0 || !held_canon.defined())
                            held_canon =
                                continuous_action.index({torch::indexing::Slice(), canon}).clone();
                        else
                            continuous_action.index_put_(
                                {torch::indexing::Slice(), canon}, held_canon);
                    }
                }

                // discrete actions : fire, zoom
                if (zoom_mode != "policy")
                    discrete_action.select(1, 1).fill_(zoom_mode == "on" ? 1.f : 0.f);
            }

            const auto q_gradient = canon_q_gradient(state, mu, discrete);

            const auto geometry = env->aim_geometry(oracle_half_yaw);
            const auto wrecks = env->wreck_sightings();
            const bool write_frames = frames_out.is_open() && step % frames_every == 0;
            const auto frame_geometry =
                write_frames ? env->aim_geometry(frames_half_yaw) : std::vector<AimGeometry>();
            const auto frames =
                write_frames ? state.get_vision().cpu().contiguous() : torch::Tensor();
            const bool write_panoramas = panoramas_out.is_open() && step % frames_every == 0;
            const auto panoramas =
                write_panoramas ? state.get_panorama().cpu().contiguous() : torch::Tensor();

            // oracle: the canon servoes on the nearest enemy in view and fires once aligned
            if (oracle) {
                const float decision_seconds = static_cast<float>(action_repeat) * wanted_frequency;
                const float turret_step = model::ENEMY_TURRET_RADIAL_VELOCITY * decision_seconds;
                const float canon_step = model::ENEMY_CANON_RADIAL_VELOCITY * decision_seconds;
                constexpr float gain = 0.3f;

                auto cont = continuous_action.accessor<float, 2>();
                auto disc = discrete_action.accessor<float, 2>();
                for (int i = 0; i < nb_tanks; i++) {
                    if (!oracle_policy_fire) disc[i][0] = 0.f;
                    if (!geometry[i].alive || geometry[i].view_distance < 0.f) continue;

                    const float drop = std::atan(
                        model::GRAVITY * geometry[i].view_distance
                        / (2.f * model::SHELL_SPEED * model::SHELL_SPEED));
                    const float yaw_error = geometry[i].view_yaw;
                    float pitch_error = geometry[i].view_pitch + drop;

                    // the vision camera sits at (0, 4, -20) in the canon frame, looking at (0, 0, 100)
                    if (oracle_camera_center) {
                        const float d = geometry[i].view_distance;
                        const float height = d * std::sin(geometry[i].view_pitch);
                        const float depth =
                            d * std::cos(geometry[i].view_pitch) * std::cos(geometry[i].view_yaw);
                        pitch_error =
                            std::atan2(height - 4.f, depth + 20.f) - std::atan2(-4.f, 120.f);
                    }

                    if (!oracle_policy_yaw)
                        cont[i][NB_DIRECTION_ACTIONS] =
                            std::clamp(-gain * yaw_error / turret_step, -1.f, 1.f);
                    if (!oracle_policy_pitch)
                        cont[i][NB_DIRECTION_ACTIONS + 1] =
                            std::clamp(-gain * pitch_error / canon_step, -1.f, 1.f);
                    if (!oracle_policy_fire)
                        disc[i][0] = std::abs(yaw_error) < oracle_tolerance
                                             && std::abs(pitch_error) < oracle_tolerance
                                         ? 1.f
                                         : 0.f;
                }
            }

            // brake (canon command 0) or vernier (oracle fine lay) once both errors are under the bound
            if (brake_below > 0.f || vernier > 0.f) {
                const float decision_seconds = static_cast<float>(action_repeat) * wanted_frequency;
                const float turret_step = model::ENEMY_TURRET_RADIAL_VELOCITY * decision_seconds;
                const float canon_step = model::ENEMY_CANON_RADIAL_VELOCITY * decision_seconds;
                constexpr float gain = 0.3f;
                auto cont = continuous_action.accessor<float, 2>();
                for (int i = 0; i < nb_tanks; i++) {
                    if (!geometry[i].alive || geometry[i].view_distance < 0.f) continue;
                    const float drop = std::atan(
                        model::GRAVITY * geometry[i].view_distance
                        / (2.f * model::SHELL_SPEED * model::SHELL_SPEED));
                    const float yaw_error = geometry[i].view_yaw;
                    const float pitch_error = geometry[i].view_pitch + drop;
                    const float bound = std::max(brake_below, vernier);
                    if (std::abs(yaw_error) >= bound || std::abs(pitch_error) >= bound) continue;
                    if (vernier > 0.f) {
                        cont[i][NB_DIRECTION_ACTIONS] =
                            std::clamp(-gain * yaw_error / turret_step, -1.f, 1.f);
                        cont[i][NB_DIRECTION_ACTIONS + 1] =
                            std::clamp(-gain * pitch_error / canon_step, -1.f, 1.f);
                    } else {
                        cont[i][NB_DIRECTION_ACTIONS] = 0.f;
                        cont[i][NB_DIRECTION_ACTIONS + 1] = 0.f;
                    }
                }
            }

            // fire blocked while the nearest living enemy is beyond fire_within metres
            if (fire_within > 0.f)
                for (int i = 0; i < nb_tanks; i++)
                    if (geometry[i].distance < 0.f || geometry[i].distance > fire_within)
                        discrete_action[i][0] = 0.f;

            // gated tanks: fire blocked while the gun is fire_under or more off its best enemy
            std::vector<bool> fire_blocked(nb_tanks, false);
            if (fire_under > 0.f)
                for (int i = 0; i < nb_tanks; i++) {
                    if (!fire_gated[i] || geometry[i].best_angle < fire_under) continue;

                    const bool shot = geometry[i].alive && discrete_action[i][0].item<float>() > 0.f
                                      && state.get_fire_mask()[i][0].item<float>() > 0.f;
                    if (hold_start[i] < 0 && shot) hold_start[i] = step;

                    // a timed hold opens on the first shot it blocks and never opens again
                    const float held_seconds = static_cast<float>(step - hold_start[i])
                                               * static_cast<float>(action_repeat)
                                               * wanted_frequency;
                    if (hold_seconds[i] >= 0.f
                        && (hold_start[i] < 0 || held_seconds > hold_seconds[i] - 1e-3f))
                        continue;

                    fire_blocked[i] = shot;
                    discrete_action[i][0] = 0.f;
                }

            // idle tanks (index multiple of idle_every): no drive, no aim, no fire, like the game's player
            if (idle_every > 0) {
                for (int i = 0; i < nb_tanks; i += idle_every) {
                    continuous_action[i].zero_();
                    discrete_action[i].zero_();
                }
            }

            // held yaw jumps toward or away from the off-field nearest enemy, policy everywhere else
            if (jump_every > 0) {
                const float turret_step_deg = model::ENEMY_TURRET_RADIAL_VELOCITY
                                              * static_cast<float>(action_repeat) * wanted_frequency
                                              * to_degrees;
                std::uniform_real_distribution<float> uniform(0.f, 1.f);
                std::normal_distribution<float> gaussian(0.f, 1.f);
                auto cont = continuous_action.accessor<float, 2>();
                for (int i = 0; i < nb_tanks; i += 4) {
                    if (!geometry[i].alive) {
                        jump_left[i] = 0.f;
                        continue;
                    }
                    const float yaw_deg = geometry[i].yaw * to_degrees;
                    if (jump_left[i] <= 0.f && step >= 10 && std::abs(yaw_deg) >= 30.f
                        && std::abs(yaw_deg) <= 150.f && uniform(jump_rng) * jump_every < 1.f) {
                        // signed jump toward the enemy: Gaussian of sd jump_sd, else 50 / 50 of a fixed size
                        const float drawn = jump_sd > 0.f ? gaussian(jump_rng) * jump_sd : 0.f;
                        const bool toward = jump_sd > 0.f ? drawn > 0.f : uniform(jump_rng) < 0.5f;
                        jump_left[i] = jump_sd > 0.f    ? std::min(std::abs(drawn), 180.f)
                                       : jump_deg > 0.f ? jump_deg
                                                        : std::abs(yaw_deg);
                        jump_command[i] = (yaw_deg > 0.f ? -1.f : 1.f) * (toward ? 1.f : -1.f);
                        jumps_csv << episode << ';' << step << ';' << i << ';' << (toward ? 1 : 0)
                                  << ';' << jump_left[i] << ';' << yaw_deg << ';'
                                  << geometry[i].distance << '\n';
                    }
                    if (jump_left[i] > 0.f) {
                        const float rate = std::min(jump_left[i] / turret_step_deg, 1.f);
                        cont[i][NB_DIRECTION_ACTIONS] = jump_command[i] * rate;
                        jump_left[i] -= rate * turret_step_deg;
                    }
                }
            }

            const auto mu_acc = mu.accessor<float, 2>();
            const auto sigma_acc = sigma.accessor<float, 2>();
            const auto discrete_acc = discrete.accessor<float, 2>();
            const auto cont_acc = continuous_action.accessor<float, 2>();
            const auto disc_acc = discrete_action.accessor<float, 2>();
            const auto shells_ratio = state.get_remaining_shells_ratio();
            const auto cooldown_ratio = state.get_cooldown_ratio();
            const auto mask_acc = state.get_fire_mask().accessor<float, 2>();

            for (int i = 0; i < nb_tanks; i++) {
                if (!geometry[i].alive) continue;

                csv << episode << ';' << step << ';' << i << ';' << geometry[i].distance << ';'
                    << geometry[i].yaw * to_degrees << ';' << geometry[i].pitch * to_degrees << ';'
                    << geometry[i].best_angle * to_degrees << ';' << geometry[i].best_distance
                    << ';' << mask_acc[i][0] << ';' << shells_ratio[i] << ';' << cooldown_ratio[i]
                    << ';' << discrete_acc[i][0] << ';' << discrete_acc[i][1] << ';'
                    << disc_acc[i][0];
                for (int a = 0; a < model::ENEMY_NB_CONTINUOUS_ACTION; a++)
                    csv << ';' << mu_acc[i][a];
                for (const auto &acc: {sigma_acc, cont_acc})
                    for (int a = NB_DIRECTION_ACTIONS; a < model::ENEMY_NB_CONTINUOUS_ACTION; a++)
                        csv << ';' << acc[i][a];
                for (int a = 0; a < 3 * static_cast<int>(aim_names.size()); a++)
                    csv << ';' << (q_gradient.defined() ? q_gradient[i][a].item<float>() : 0.f);
                csv << ';' << geometry[i].turret_yaw * to_degrees << ';'
                    << geometry[i].canon_elevation * to_degrees << ';'
                    << geometry[i].canon_relative_elevation * to_degrees << ';'
                    << geometry[i].chassis_pitch * to_degrees << ';'
                    << geometry[i].chassis_roll * to_degrees << ';'
                    << (value.defined() ? value[i].item<float>() : 0.f) << ';'
                    << (wrecks[i] ? wrecks[i]->angle * to_degrees : 180.f) << ';'
                    << (wrecks[i] ? wrecks[i]->distance : -1.f);
                for (int a = 0; a < NB_DIRECTION_ACTIONS; a++) csv << ';' << sigma_acc[i][a];
                csv << ';' << geometry[i].position_x << ';' << geometry[i].position_z << ';'
                    << geometry[i].chassis_heading * to_degrees;
                for (int a = 0; a < model::ENEMY_NB_DISCRETE_ACTION; a++)
                    csv << ';'
                        << (shadow_discrete.defined() ? shadow_discrete[i][a].item<float>() : 0.f);
                for (const auto &shadow_values:
                     {shadow_mu, shadow_sigma, cross_sigma, shadow_cross_sigma})
                    for (int a = 0; a < model::ENEMY_NB_CONTINUOUS_ACTION; a++)
                        csv << ';'
                            << (shadow_values.defined() ? shadow_values[i][a].item<float>() : 0.f);
                csv << ';' << geometry[i].nearest_x << ';' << geometry[i].nearest_z << ';'
                    << (value_one_shell_less.defined() ? value_one_shell_less[i].item<float>()
                                                       : 0.f)
                    << ';' << (fire_draws.defined() ? fire_draws[i].item<float>() : -1.f) << ';'
                    << fire_gated[i] << ';' << hold_seconds[i] << ';' << fire_blocked[i] << '\n';

                if (features_out.is_open() && features.defined()) {
                    const float header[3] = {
                        static_cast<float>(episode), static_cast<float>(step),
                        static_cast<float>(i)};
                    features_out.write(reinterpret_cast<const char *>(header), sizeof(header));
                    features_out.write(
                        reinterpret_cast<const char *>(features[i].data_ptr<float>()),
                        features.size(1) * sizeof(float));
                    features_out.write(
                        reinterpret_cast<const char *>(vision_features[i].data_ptr<float>()),
                        vision_features.size(1) * sizeof(float));
                }

                if (panorama_features_out.is_open() && panorama_features.defined()) {
                    const float header[3] = {
                        static_cast<float>(episode), static_cast<float>(step),
                        static_cast<float>(i)};
                    panorama_features_out.write(
                        reinterpret_cast<const char *>(header), sizeof(header));
                    panorama_features_out.write(
                        reinterpret_cast<const char *>(panorama_features[i].data_ptr<float>()),
                        panorama_features.size(1) * sizeof(float));
                }

                if (write_frames) {
                    const float header[10] = {
                        static_cast<float>(episode),
                        static_cast<float>(step),
                        static_cast<float>(i),
                        frame_geometry[i].view_distance,
                        frame_geometry[i].view_yaw * to_degrees,
                        frame_geometry[i].view_pitch * to_degrees,
                        frame_geometry[i].best_distance,
                        frame_geometry[i].best_yaw * to_degrees,
                        frame_geometry[i].best_pitch * to_degrees,
                        static_cast<float>(frame_geometry[i].view_count)};
                    frames_out.write(reinterpret_cast<const char *>(header), sizeof(header));
                    frames_out.write(
                        reinterpret_cast<const char *>(frames[i].data_ptr<uint8_t>()),
                        frames[i].numel());
                }

                // header v2, see panorama_export.py: nearest, gun yaw and heading, tanks alive/x/z
                if (write_panoramas) {
                    std::vector<float> header = {
                        static_cast<float>(episode),
                        static_cast<float>(step),
                        static_cast<float>(i),
                        geometry[i].distance,
                        geometry[i].yaw * to_degrees,
                        geometry[i].turret_yaw * to_degrees,
                        geometry[i].canon_heading * to_degrees};
                    for (const auto &other: geometry)
                        header.insert(
                            header.end(),
                            {other.alive ? 1.f : 0.f, other.position_x, other.position_z});
                    panoramas_out.write(
                        reinterpret_cast<const char *>(header.data()),
                        static_cast<std::streamsize>(header.size() * sizeof(float)));
                    panoramas_out.write(
                        reinterpret_cast<const char *>(panoramas[i].data_ptr<uint8_t>()),
                        panoramas[i].numel());
                }
            }

            const auto steps = env->step(
                wanted_frequency, TorchAction{continuous_action, discrete_action}.to_actions());

            const TorchStep torch_step(steps);
            state = torch_step.get_states();

            const auto step_rewards = torch_step.get_rewards().to(torch::kFloat).reshape({-1});
            const auto step_dones = torch_step.get_is_done().to(torch::kFloat).reshape({-1});
            const auto step_truncateds =
                torch_step.get_is_truncated().to(torch::kFloat).reshape({-1});
            const auto details = env->last_step_reward_details();
            for (int i = 0; i < nb_tanks; i++)
                rewards_csv << episode << ';' << step << ';' << i << ';'
                            << step_rewards[i].item<float>() << ';' << step_dones[i].item<float>()
                            << ';' << step_truncateds[i].item<float>() << ';' << details[i].hit
                            << ';' << details[i].kill << ';' << details[i].received << ';'
                            << details[i].death << ';' << details[i].nb_fired_shells << ';'
                            << std::ranges::count_if(
                                   details[i].landed_shells, &model::LandedShell::has_hit)
                            << '\n';

            for (int i = 0; i < nb_tanks; i++) {
                episode_kills += details[i].kill;
                episode_fired += details[i].nb_fired_shells;

                for (int k = 0; k < details[i].nb_fired_shells; k++)
                    shots[i].push_back({step, geometry[i], shells_ratio[i]});

                for (const auto &landed: details[i].landed_shells) {
                    episode_hits += landed.has_hit ? 1 : 0;

                    const auto &shot = shots[i].at(landed.fire_rank);
                    shots_csv << episode << ';' << i << ';' << shot.step << ';' << step << ';'
                              << shot.geometry.best_angle * to_degrees << ';'
                              << shot.geometry.best_distance << ';' << shot.geometry.distance << ';'
                              << shot.geometry.yaw * to_degrees << ';'
                              << shot.geometry.pitch * to_degrees << ';' << shot.shells << ';'
                              << (landed.has_hit ? 1 : 0) << ';' << landed.miss_distance << '\n';
                }
            }
            step++;
            is_done = env->is_episode_terminated() || (max_steps > 0 && step >= max_steps);
        }

        env->stop_drawing();
        std::cout << "episode " << episode << " : " << step << " steps, kill reward "
                  << episode_kills << ", hits " << episode_hits << ", fired " << episode_fired
                  << std::endl;
    }

    return 0;
}
