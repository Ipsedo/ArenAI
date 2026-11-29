#include <algorithm>
#include <filesystem>
#include <fstream>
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

#include "./agents/entropy_alphas.h"
#include "./agents/ppo_liquid/liquid_hidden_state.h"
#include "./agents/ppo_liquid/liquid_ppo_agent.h"
#include "./agents/ppo_liquid/liquid_ppo_collector.h"
#include "./agents/ppo_liquid/liquid_ppo_hyperparams.h"
#include "./agents/ppo_liquid/liquid_ppo_rollout_buffer.h"
#include "./agents/ppo_objective.h"
#include "./agents/return_scaler.h"
#include "./agents/torch_types.h"
#include "./core/aim_mask_labels.h"
#include "./core/train_environment.h"
#include "./distributions/bernoulli.h"
#include "./distributions/gaussian_tanh.h"
#include "./networks/aim_mask.h"
#include "./networks/constants.h"
#include "./networks/recurrent/liquid_actor.h"
#include "./networks/recurrent/liquid_critic.h"
#include "./networks_utils/torch_loader.h"

using namespace arenai;
using namespace arenai::agent;

namespace {
    constexpr int NB_DRIVE_ACTIONS = 2;
    const std::vector<std::string> VARIANTS{"full", "drive_cut"};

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

    // LiquidPpoTrainer::compute_gae advantages under the fixed critic of the save
    torch::Tensor rollout_advantages(
        const LiquidPpoRollout &rollout, const std::shared_ptr<LiquidCritic> &critic,
        const std::shared_ptr<ReturnScaler> &scaler, torch::Tensor &carry, const float gamma,
        const float lambda, const torch::Device device) {
        torch::NoGradGuard no_grad;
        const auto nb_steps = rollout.rewards.size(0);
        const auto nb_tanks = rollout.rewards.size(1);
        const auto starts = rollout.episode_starts.accessor<bool, 1>();
        const auto ends = rollout.episode_ends.accessor<bool, 1>();
        if (!carry.defined()) carry = critic->initial_state(static_cast<int>(nb_tanks));

        std::vector<torch::Tensor> values, closing_values;
        for (int64_t t = 0; t < nb_steps; t++) {
            if (starts[t]) carry = critic->initial_state(static_cast<int>(nb_tanks));
            const auto out = critic->value(
                rollout.states.get_vision()[t].to(device),
                rollout.states.get_panorama()[t].to(device),
                rollout.states.get_state()[t].to(device), carry);
            values.push_back(out.value.cpu());
            carry = out.next_x;
            if (!ends[t]) continue;
            const auto &closing = rollout.closing_states[closing_values.size()];
            closing_values.push_back(critic
                                         ->value(
                                             closing.get_vision().to(device),
                                             closing.get_panorama().to(device),
                                             closing.get_state().to(device), carry)
                                         .value.cpu());
        }
        const auto bootstrap = critic
                                   ->value(
                                       rollout.bootstrap_state.get_vision().to(device),
                                       rollout.bootstrap_state.get_panorama().to(device),
                                       rollout.bootstrap_state.get_state().to(device), carry)
                                   .value.cpu();

        const auto value_tensor = torch::stack(values, 0);
        const auto next_values = closed_next_values(
            torch::cat({value_tensor.slice(0, 1), bootstrap.unsqueeze(0)}, 0), rollout.episode_ends,
            closing_values);
        const auto cuts = episode_cuts(rollout.dones, rollout.truncateds);
        const auto segment_ends = with_episode_ends(cuts, rollout.episode_ends);
        const auto rewards = scaler->scale(rollout.rewards, segment_ends, rollout.valids);
        const auto deltas = rewards + gamma * next_values * (1.f - cuts) - value_tensor;
        const auto advantages = generalized_advantages(deltas, segment_ends, gamma * lambda);
        return normalized(advantages, rollout.valids.to(torch::kFloat));
    }

    // one trained copy of the actor with its own Adam state
    struct Copy {
        std::shared_ptr<LiquidActor> actor;
        std::unique_ptr<torch::optim::Adam> optim;
        std::vector<torch::Tensor> head_params;
        std::vector<torch::Tensor> trunk_params;
    };

    // [units, chunk, ...] rows of the (start step, tank) units
    torch::Tensor gather(
        const torch::Tensor &tensor, const std::vector<std::pair<int64_t, int64_t>> &units,
        const int64_t chunk, const torch::Device device) {
        std::vector<torch::Tensor> parts;
        for (const auto &[start, tank]: units)
            parts.push_back(tensor.slice(0, start, start + chunk).select(1, tank));
        return torch::stack(parts, 0).to(device);
    }
}// namespace

int main(const int argc, char **argv) {
    argparse::ArgumentParser parser("arenai drive cut replay");

    parser.add_argument("--run_folder").required();
    parser.add_argument("--save").required();
    parser.add_argument("--resources_folder").required();
    parser.add_argument("--output").required();
    parser.add_argument("--nb_episodes").scan<'i', int>().default_value(2);
    parser.add_argument("--spawn_side").scan<'g', float>().default_value(1000.f);
    parser.add_argument("--units_per_block").scan<'i', int>().default_value(8);
    parser.add_argument("--seed").scan<'i', int>().default_value(0);
    parser.add_argument("--cuda").default_value(false).implicit_value(true);
    parser.add_argument("--vision_num_threads")
        .scan<'i', int>()
        .default_value(static_cast<int>(std::thread::hardware_concurrency()));

    parser.parse_args(argc, argv);

    const std::filesystem::path run_folder(parser.get<std::string>("--run_folder"));
    const std::filesystem::path save_folder = run_folder / parser.get<std::string>("--save");
    const std::filesystem::path resources_folder(parser.get<std::string>("--resources_folder"));
    const int nb_episodes = parser.get<int>("--nb_episodes");
    const float spawn_side = parser.get<float>("--spawn_side");
    const int units_per_block = parser.get<int>("--units_per_block");
    const torch::Device device =
        parser.get<bool>("--cuda") ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    std::mt19937 rng(parser.get<int>("--seed"));

    nlohmann::json config;
    std::ifstream(run_folder / "config.json") >> config;
    const auto &env_config = config.at("environment");
    const auto params = read_params(config.at("agent"));
    const float wanted_frequency = env_config.at("wanted_frequency").get<float>();
    const int nb_tanks = env_config.at("nb_tanks").get<int>();
    const model::ShellEconomy shell_economy{
        .initial_shells = env_config.at("shells").get<int>(),
        .shells_per_hit = env_config.at("shells_per_hit").get<int>(),
        .max_shells = env_config.at("max_shells").get<int>()};

    const auto make_actor = [&] {
        const auto panorama_encoder = std::make_shared<PanoramaMaskNetwork>(
            params.panorama_channels, params.panorama_group_norm_nums,
            params.panorama_output_channels);
        auto actor = std::make_shared<LiquidActor>(
            model::ENEMY_STATE_VECTOR_SIZE, model::ENEMY_NB_CONTINUOUS_ACTION,
            model::ENEMY_NB_DISCRETE_ACTION, params.hidden_size_sensors, params.vision_channels,
            params.group_norm_nums, panorama_encoder, params.neuron_number, params.unfolding_steps,
            params.delta_t, params.initial_sigma,
            std::vector{params.initial_fire_proba, params.initial_zoom_proba});
        load_torch(save_folder, actor, "actor.pt");
        return actor;
    };

    // behaviour policy: the save, never trained
    const auto behaviour = make_actor();
    const auto panorama_encoder = std::make_shared<PanoramaMaskNetwork>(
        params.panorama_channels, params.panorama_group_norm_nums, params.panorama_output_channels);
    const auto critic = std::make_shared<LiquidCritic>(
        model::ENEMY_STATE_VECTOR_SIZE, params.hidden_size_sensors, params.vision_channels,
        params.group_norm_nums, panorama_encoder, params.neuron_number, params.unfolding_steps,
        params.delta_t);
    const auto scaler = std::make_shared<ReturnScaler>(params.gamma);
    const EntropyAlphas alphas(
        model::ENEMY_NB_CONTINUOUS_ACTION, model::ENEMY_NB_DISCRETE_ACTION, params.initial_alpha,
        params.alpha_learning_rate, params.continuous_target_entropy, params.discrete_target_proba);
    load_torch(save_folder, critic, "critic.pt");
    load_torch(save_folder, scaler, "return_scaler.pt");
    alphas.load(save_folder);
    behaviour->to(device);
    critic->to(device);
    alphas.to(device);
    critic->eval();
    behaviour->eval();

    std::vector<Copy> copies;
    for (size_t v = 0; v < VARIANTS.size(); v++) {
        Copy copy;
        copy.actor = make_actor();
        copy.optim = std::make_unique<torch::optim::Adam>(
            copy.actor->parameters(), params.actor_learning_rate);
        torch::load(*copy.optim, (save_folder / "actor_optim.pt").string());
        copy.actor->to(device);
        for (const auto &item: copy.actor->named_parameters()) {
            const auto &key = item.key();
            const bool head = key.rfind("mu.", 0) == 0 || key.rfind("sigma.", 0) == 0
                              || key.rfind("drive_mu.", 0) == 0
                              || key.rfind("drive_sigma.", 0) == 0;
            (head ? copy.head_params : copy.trunk_params).push_back(item.value());
        }
        copies.push_back(std::move(copy));
    }

    const auto hidden_state = std::make_shared<LiquidHiddenState>(behaviour);
    const auto rollout_buffer = std::make_shared<LiquidPpoRolloutBuffer>();
    const auto collector = std::make_shared<LiquidPpoStepCollector>(rollout_buffer, hidden_state);
    const auto agent =
        std::make_shared<TorchLiquidPpoAgent>(behaviour, hidden_state, device, collector);

    auto graphics_backend = view::make_vulkan_backend();
    std::cout << "Vulkan device : " << graphics_backend->renderer_info() << std::endl;
    const auto env = std::make_unique<TrainTankEnvironment>(
        std::move(graphics_backend), nb_tanks, resources_folder, wanted_frequency,
        config.at("train").at("max_episode_steps").get<int>(),
        parser.get<int>("--vision_num_threads"), env_config.at("action_repeat").get<int>());

    constexpr float aligned_radians = 5.f * std::numbers::pi_v<float> / 180.f;
    constexpr float off_radians = 20.f * std::numbers::pi_v<float> / 180.f;
    const int64_t chunk = params.chunk_size;

    torch::Tensor critic_carry;
    // [T][tank] aim geometry of the steps waiting in the rollout buffer
    std::vector<std::vector<AimGeometry>> geometries;
    // per variant, per rollout: indicators on the fresh rollout before training on it
    std::vector<nlohmann::json> series(VARIANTS.size(), nlohmann::json::array());

    const auto consume_rollout = [&] {
        auto rollout = rollout_buffer->get_rollout();
        const auto nb_steps = rollout.rewards.size(0);
        const auto advantages = rollout_advantages(
            rollout, critic, scaler, critic_carry, params.gamma, params.gae_lambda, device);
        // [T, tanks, 1] 0 aligned close, 1 aligned, 2 off-axis, 3 other
        const auto zone = torch::full({nb_steps, nb_tanks, 1}, 3.f);
        for (int64_t t = 0; t < nb_steps; t++)
            for (int i = 0; i < nb_tanks; i++) {
                const auto &geometry = geometries[t][i];
                if (geometry.best_angle < aligned_radians)
                    zone[t][i][0] = geometry.best_distance < 40.f ? 0.f : 1.f;
                else if (geometry.best_angle >= off_radians) zone[t][i][0] = 2.f;
            }
        geometries.erase(geometries.begin(), geometries.begin() + nb_steps);

        std::vector<std::pair<int64_t, int64_t>> units;
        for (int64_t start = 0; start + chunk <= nb_steps; start += chunk)
            for (int64_t tank = 0; tank < nb_tanks; tank++) units.emplace_back(start, tank);
        std::vector<std::vector<std::pair<int64_t, int64_t>>> blocks;
        for (size_t b = 0; b < units.size(); b += units_per_block)
            blocks.emplace_back(
                units.begin() + static_cast<int64_t>(b),
                units.begin() + static_cast<int64_t>(std::min(b + units_per_block, units.size())));

        const auto rows_of = [&](const torch::Tensor &tensor, const auto &block) {
            return gather(tensor, block, chunk, device).flatten(0, 1);
        };
        const auto forward = [&](const Copy &copy, const auto &block) {
            std::vector<torch::Tensor> hiddens;
            for (const auto &[start, tank]: block)
                hiddens.push_back(rollout.actor_hiddens[start][tank]);
            return copy.actor->act_sequence(
                gather(rollout.states.get_vision(), block, chunk, device),
                gather(rollout.states.get_panorama(), block, chunk, device),
                gather(rollout.states.get_state(), block, chunk, device),
                torch::stack(hiddens, 0).to(device));
        };

        // indicators on unseen data, then old log-probs of each copy (PPO re-anchors on its policy)
        std::vector<std::vector<torch::Tensor>> old_log_probs(copies.size());
        for (size_t v = 0; v < copies.size(); v++) {
            torch::NoGradGuard no_grad;
            copies[v].actor->eval();
            std::vector<double> sums(8, 0.);
            for (const auto &block: blocks) {
                const auto out = forward(copies[v], block);
                const auto proba = out.discrete.flatten(0, 1);
                const auto valid = rows_of(rollout.valids, block).to(torch::kFloat);
                const auto armed =
                    rows_of(rollout.states.get_fire_mask(), block).slice(1, 0, 1) * valid;
                const auto z = rows_of(zone, block);
                const auto p_fire = proba.slice(1, 0, 1);
                for (int k = 0; k < 3; k++) {
                    const auto w =
                        armed
                        * (k == 1 ? (z <= 1.f).to(torch::kFloat)
                                  : (z == static_cast<float>(k == 0 ? 0 : 2)).to(torch::kFloat));
                    sums[2 * k] += (p_fire * w).sum().item<double>();
                    sums[2 * k + 1] += w.sum().item<double>();
                }
                const auto sigma = out.sigma.flatten(0, 1);
                sums[6] += (sigma.slice(1, 1, 2) * valid).sum().item<double>();
                sums[7] += valid.sum().item<double>();

                const auto mask = TorchState::discrete_action_mask(
                    rows_of(rollout.states.get_fire_mask(), block), proba.size(-1));
                old_log_probs[v].push_back(
                    (gaussian_tanh_log_pdf(
                         rows_of(rollout.continuous_pre_tanhs, block), out.mu.flatten(0, 1), sigma)
                         .sum(-1, true)
                     + (bernoulli_log_proba(rows_of(rollout.actions.discrete_action, block), proba)
                        * mask)
                           .sum(-1, true))
                        .detach());
            }
            series[v].push_back(
                {{"p_aligned_close", sums[0] / std::max(sums[1], 1.)},
                 {"n_aligned_close", sums[1]},
                 {"p_aligned", sums[2] / std::max(sums[3], 1.)},
                 {"n_aligned", sums[3]},
                 {"p_off", sums[4] / std::max(sums[5], 1.)},
                 {"sigma_dir_y", sums[6] / std::max(sums[7], 1.)}});
        }

        // actor epochs, same batches for every copy
        const int64_t blocks_per_batch =
            std::max<int64_t>(1, params.actor_batch_size / (units_per_block * chunk));
        for (size_t v = 0; v < copies.size(); v++) {
            auto &copy = copies[v];
            copy.actor->train(true);
            std::mt19937 batch_rng(rng());
            KlStop kl_stop(params.target_kl);
            int nb_taken = 0;
            for (int e = 0; e < params.actor_epochs && !kl_stop.stopped(); e++) {
                std::vector<size_t> order(blocks.size());
                std::iota(order.begin(), order.end(), 0);
                std::shuffle(order.begin(), order.end(), batch_rng);
                const int nb_batches =
                    static_cast<int>((order.size() + blocks_per_batch - 1) / blocks_per_batch);
                kl_stop.on_planned_steps(nb_batches);
                for (int b = 0; b < nb_batches && !kl_stop.stopped(); b++) {
                    copy.optim->zero_grad();
                    const auto first = static_cast<size_t>(b * blocks_per_batch);
                    const auto last = std::min(first + blocks_per_batch, order.size());
                    double batch_rows = 0.;
                    for (size_t k = first; k < last; k++)
                        batch_rows +=
                            rows_of(rollout.valids, blocks[order[k]]).sum().item<double>();
                    std::vector<torch::Tensor> kls;
                    for (size_t k = first; k < last; k++) {
                        const auto &block = blocks[order[k]];
                        const auto out = forward(copy, block);
                        const auto valid_idx =
                            torch::nonzero(rows_of(rollout.valids, block).squeeze(-1)).squeeze(-1);
                        const auto live = [&](const torch::Tensor &t) {
                            return t.index_select(0, valid_idx);
                        };
                        const auto mu = live(out.mu.flatten(0, 1));
                        const auto sigma = live(out.sigma.flatten(0, 1));
                        const auto proba = live(out.discrete.flatten(0, 1));
                        const auto mask = TorchState::discrete_action_mask(
                            live(rows_of(rollout.states.get_fire_mask(), block)), proba.size(-1));
                        const auto log_probs =
                            gaussian_tanh_log_pdf(
                                live(rows_of(rollout.continuous_pre_tanhs, block)), mu, sigma)
                                .sum(-1, true)
                            + (bernoulli_log_proba(
                                   live(rows_of(rollout.actions.discrete_action, block)), proba)
                               * mask)
                                  .sum(-1, true);
                        const auto [surrogate, log_ratio, ratio, kl] = clipped_surrogate(
                            log_probs, live(old_log_probs[v][order[k]]),
                            live(rows_of(advantages, block)), params.clip_epsilon);
                        const auto bonus =
                            (alphas.continuous().detach() * gaussian_tanh_entropy(mu, sigma))
                                .sum(-1, true)
                            + (alphas.discrete().detach() * bernoulli_entropy(proba) * mask)
                                  .sum(-1, true);
                        const float fraction = static_cast<float>(valid_idx.size(0) / batch_rows);
                        const auto loss =
                            (-torch::mean(surrogate + bonus)
                             + AIM_MASK_COEFFICIENT
                                   * aim_mask_loss(
                                       live(out.aim_mask_logits.flatten(0, 1)),
                                       live(rows_of(rollout.aim_mask_labels, block)),
                                       live(rows_of(rollout.aim_mask_weights, block))))
                            * fraction;
                        kls.push_back(kl.detach());

                        if (VARIANTS[v] == "full") {
                            loss.backward();
                            continue;
                        }
                        // drive path: the loss through the drive outputs only, h detached for them
                        const auto out_grads = torch::autograd::grad({loss}, {mu, sigma}, {}, true);
                        const auto drive_path =
                            (out_grads[0].slice(1, 0, NB_DRIVE_ACTIONS).detach()
                             * mu.slice(1, 0, NB_DRIVE_ACTIONS))
                                .sum()
                            + (out_grads[1].slice(1, 0, NB_DRIVE_ACTIONS).detach()
                               * sigma.slice(1, 0, NB_DRIVE_ACTIONS))
                                  .sum();
                        const auto head_grads = torch::autograd::grad(
                            {drive_path}, copy.head_params, {}, true, false, true);
                        (loss - drive_path).backward();
                        for (size_t p = 0; p < copy.head_params.size(); p++)
                            if (head_grads[p].defined())
                                copy.head_params[p].mutable_grad() += head_grads[p];
                    }
                    const float kl = torch::cat(kls).mean().item<float>();
                    if (kl_stop.stop_exceeded(kl)) break;
                    torch::nn::utils::clip_grad_norm_(
                        copy.actor->parameters(), params.grad_norm_max);
                    copy.optim->step();
                    kl_stop.on_step();
                    nb_taken++;
                }
            }
            copy.actor->train(false);
            series[v].back()["steps"] = nb_taken;
        }
        std::cout << "rollout " << series[0].size() << " : p_al_close full "
                  << series[0].back()["p_aligned_close"] << " drive_cut "
                  << series[1].back()["p_aligned_close"] << ", steps " << series[0].back()["steps"]
                  << " / " << series[1].back()["steps"] << std::endl;
    };

    const auto [aim_mask_rows, aim_mask_columns] =
        aim_mask_grid(static_cast<int>(params.vision_channels.size()));

    for (int episode = 0; episode < nb_episodes; episode++) {
        auto state = TorchState(env->reset(spawn_side, spawn_side, shell_economy));
        bool is_done = false;
        while (!is_done) {
            geometries.push_back(env->aim_geometry());
            collector->on_aim_mask(
                aim_mask_labels(env->view_sightings(), aim_mask_rows, aim_mask_columns));
            const auto action = agent->act(state.to(device), true);
            const auto steps = env->step(wanted_frequency, action.to_actions());
            const TorchStep torch_step(steps);
            collector->on_transition(
                torch_step.get_rewards(), torch_step.get_is_done(), torch_step.get_is_truncated());
            if (rollout_buffer->nb_complete_steps() >= static_cast<size_t>(params.rollout_size))
                consume_rollout();
            is_done = env->is_episode_terminated();
            state = torch_step.get_states();
        }
        collector->on_episode_end(state);
        env->stop_drawing();
        std::cout << "episode " << episode << " done" << std::endl;
    }

    nlohmann::json result;
    for (size_t v = 0; v < VARIANTS.size(); v++) result[VARIANTS[v]] = series[v];
    std::ofstream(parser.get<std::string>("--output")) << result.dump(2) << std::endl;
    return 0;
}
