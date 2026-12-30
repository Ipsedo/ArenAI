#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include <argparse/argparse.hpp>
#include <nlohmann/json.hpp>
#include <torch/torch.h>

#include <arenai_model/constants.h>
#include <arenai_view/backend.h>

#include "./agents/ppo_liquid/liquid_ppo_hyperparams.h"
#include "./agents/torch_types.h"
#include "./core/drawn_shell_economy.h"
#include "./core/train_environment.h"
#include "./distributions/bernoulli.h"
#include "./distributions/gaussian_tanh.h"
#include "./networks/recurrent/liquid_actor.h"
#include "./networks/recurrent/liquid_critic.h"
#include "./networks_utils/torch_loader.h"

// per row: act-time policy and value against the trainer's chunk re-run, which must match

using namespace arenai;
using namespace arenai::agent;

namespace {
    LiquidPpoHyperParams read_params(const nlohmann::json &agent_config) {
        LiquidPpoHyperParams params{};
        for (const auto &field: liquid_ppo_cli_fields())
            std::visit(
                [&](const auto member) {
                    const auto name = field.name.substr(field.name.find_first_not_of('-'));
                    if (agent_config.contains(name))
                        params.*member =
                            agent_config.at(name).get<std::decay_t<decltype(params.*member)>>();
                },
                field.member);
        return params;
    }

    struct StepRow {
        int64_t global_step;
        int episode;
        int episode_step;
        TorchState state;
        torch::Tensor actor_opening_x;
        torch::Tensor critic_opening_x;
        torch::Tensor pre_tanh;
        torch::Tensor act_log_prob;
        torch::Tensor act_p_fire;
        torch::Tensor seq_value;
        std::vector<bool> alive;
    };
}// namespace

int main(const int argc, char **argv) {
    argparse::ArgumentParser parser("arenai chunk reset check");
    parser.add_argument("--run_folder").required();
    parser.add_argument("--save").required();
    parser.add_argument("--resources_folder").required();
    parser.add_argument("--output").required();
    parser.add_argument("--nb_steps").scan<'i', int>().default_value(1500);
    parser.add_argument("--spawn_side").scan<'g', float>().default_value(500.f);
    parser.add_argument("--cuda").default_value(false).implicit_value(true);
    parser.add_argument("--vision_num_threads")
        .scan<'i', int>()
        .default_value(static_cast<int>(std::thread::hardware_concurrency()));
    parser.parse_args(argc, argv);

    const std::filesystem::path run_folder(parser.get<std::string>("--run_folder"));
    const std::filesystem::path save_folder = run_folder / parser.get<std::string>("--save");
    const torch::Device device =
        parser.get<bool>("--cuda") ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    const int nb_steps = parser.get<int>("--nb_steps");
    const float spawn_side = parser.get<float>("--spawn_side");

    nlohmann::json config;
    std::ifstream(run_folder / "config.json") >> config;
    const auto &env_config = config.at("environment");
    const auto params = read_params(config.at("agent"));
    const int chunk_size = params.chunk_size;
    const float wanted_frequency = env_config.at("wanted_frequency").get<float>();
    const int nb_tanks = env_config.at("nb_tanks").get<int>();
    const DrawnShellEconomy shell_economy{
        .min_initial_shells = env_config.at("min_initial_shells").get<int>(),
        .max_initial_shells = env_config.at("max_initial_shells").get<int>(),
        .shells_per_hit = env_config.at("shells_per_hit").get<int>(),
        .max_shells = env_config.at("max_shells").get<int>()};
    std::mt19937 reserve_rng(1339);

    const auto actor = std::make_shared<LiquidActor>(
        model::ENEMY_STATE_VECTOR_SIZE, model::ENEMY_NB_CONTINUOUS_ACTION,
        model::ENEMY_NB_DISCRETE_ACTION, params.hidden_size_sensors, params.vision_channels,
        params.group_norm_nums, params.panorama_channels, params.panorama_group_norm_nums,
        params.panorama_output_channels, params.neuron_number, params.unfolding_steps,
        params.delta_t, params.initial_sigma,
        std::vector{params.initial_fire_proba, params.initial_zoom_proba});
    load_torch(save_folder, actor, "actor.pt");
    actor->to(device);
    actor->eval();

    const auto critic = std::make_shared<LiquidCritic>(
        model::ENEMY_STATE_VECTOR_SIZE, params.hidden_size_sensors, params.vision_channels,
        params.group_norm_nums, params.panorama_channels, params.panorama_group_norm_nums,
        params.panorama_output_channels, params.neuron_number, params.unfolding_steps,
        params.delta_t);
    load_torch(save_folder, critic, "critic.pt");
    critic->to(device);
    critic->eval();

    auto graphics_backend = view::make_vulkan_backend();
    const auto env = std::make_unique<TrainTankEnvironment>(
        std::move(graphics_backend), nb_tanks,
        std::filesystem::path(parser.get<std::string>("--resources_folder")), wanted_frequency,
        config.at("train").at("max_episode_steps").get<int>(),
        parser.get<int>("--vision_num_threads"), env_config.at("action_repeat").get<int>(),
        params.gamma);

    std::ofstream csv(parser.get<std::string>("--output"));
    csv << "global_step;episode;episode_step;tank;alive;armed;chunk_offset;start_in_chunk;"
           "log_ratio;act_p_fire;chunk_p_fire;seq_value;chunk_value\n";

    torch::NoGradGuard no_grad;

    std::vector<StepRow> chunk;
    torch::Tensor actor_x, critic_x;

    const auto flush_chunk = [&] {
        if (chunk.empty()) return;
        const auto stack = [&](auto getter) {
            std::vector<torch::Tensor> tensors;
            for (const auto &row: chunk) tensors.push_back(getter(row));
            return torch::stack(tensors, 1);
        };
        const auto vision = stack([](const StepRow &r) { return r.state.get_vision(); });
        const auto panorama = stack([](const StepRow &r) { return r.state.get_panorama(); });
        const auto sensors = stack([](const StepRow &r) { return r.state.get_state(); });
        const auto episode_starts = stack([&](const StepRow &r) {
            return torch::full(
                {nb_tanks}, r.episode_step == 0, torch::TensorOptions(device).dtype(torch::kBool));
        });
        const auto out = actor->act_sequence(
            vision, panorama, sensors, stack([](const StepRow &r) { return r.actor_opening_x; }),
            episode_starts);
        const auto values =
            critic
                ->value_sequence(
                    vision, panorama, sensors,
                    stack([](const StepRow &r) { return r.critic_opening_x; }), episode_starts)
                .value;

        int start_offset = -1;
        for (int t = 0; t < static_cast<int>(chunk.size()); t++)
            if (t > 0 && chunk[t].episode_step == 0) start_offset = t;

        for (int t = 0; t < static_cast<int>(chunk.size()); t++) {
            const auto &row = chunk[t];
            const auto mu = out.mu.select(1, t);
            const auto sigma = out.sigma.select(1, t);
            const auto chunk_log_prob = gaussian_tanh_log_pdf(row.pre_tanh, mu, sigma).sum(-1);
            const auto log_ratio = (chunk_log_prob - row.act_log_prob).cpu();
            const auto chunk_p_fire = out.discrete.select(1, t).select(-1, 0).cpu();
            const auto chunk_value = values.select(1, t).reshape({-1}).cpu();
            const auto act_p_fire = row.act_p_fire.cpu();
            const auto seq_value = row.seq_value.cpu();
            const auto fire_mask = row.state.get_fire_mask().reshape({-1}).cpu();
            const bool start_in_chunk = start_offset >= 0 && t >= start_offset;

            for (int i = 0; i < nb_tanks; i++)
                csv << row.global_step << ';' << row.episode << ';' << row.episode_step << ';' << i
                    << ';' << row.alive[i] << ';' << fire_mask[i].item<float>() << ';' << t << ';'
                    << start_in_chunk << ';' << log_ratio[i].item<float>() << ';'
                    << act_p_fire[i].item<float>() << ';' << chunk_p_fire[i].item<float>() << ';'
                    << seq_value[i].item<float>() << ';' << chunk_value[i].item<float>() << '\n';
        }
        chunk.clear();
    };

    int64_t global_step = 0;
    int episode = 0;
    while (global_step < nb_steps) {
        auto state =
            TorchState(env->reset(
                           {.center = {0.f, 0.f}, .width = spawn_side, .height = spawn_side},
                           sample_shell_economies(shell_economy, nb_tanks, reserve_rng)))
                .to(device);
        actor_x = actor->initial_state(nb_tanks).to(device);
        critic_x = critic->initial_state(nb_tanks).to(device);
        int episode_step = 0;
        bool is_done = false;

        while (!is_done && global_step < nb_steps) {
            if (global_step % chunk_size == 0) flush_chunk();

            const auto geometry = env->aim_geometry();
            std::vector<bool> alive;
            for (const auto &g: geometry) alive.push_back(g.alive);

            const auto out =
                actor->act(state.get_vision(), state.get_panorama(), state.get_state(), actor_x);
            const auto value = critic->value(
                state.get_vision(), state.get_panorama(), state.get_state(), critic_x);
            const auto [continuous_action, pre_tanh] = gaussian_tanh_sample(out.mu, out.sigma);
            const auto discrete_action = bernoulli_sample(out.discrete);

            chunk.push_back(
                {.global_step = global_step,
                 .episode = episode,
                 .episode_step = episode_step,
                 .state = state,
                 .actor_opening_x = actor_x,
                 .critic_opening_x = critic_x,
                 .pre_tanh = pre_tanh,
                 .act_log_prob = gaussian_tanh_log_pdf(pre_tanh, out.mu, out.sigma).sum(-1),
                 .act_p_fire = out.discrete.select(-1, 0),
                 .seq_value = value.value.reshape({-1}),
                 .alive = alive});

            actor_x = out.next_x;
            critic_x = value.next_x;

            const auto steps = env->step(
                wanted_frequency,
                TorchAction{continuous_action.cpu(), discrete_action.cpu()}.to_actions());
            const TorchStep torch_step(steps);
            state = torch_step.get_states().to(device);
            is_done = env->is_episode_terminated();
            episode_step++;
            global_step++;
        }
        std::cout << "episode " << episode << " : " << episode_step << " steps" << std::endl;
        env->stop_drawing();
        episode++;
    }
    flush_chunk();

    return 0;
}
