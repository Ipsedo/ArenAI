#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <string>
#include <thread>
#include <vector>

#include <argparse/argparse.hpp>
#include <nlohmann/json.hpp>
#include <torch/torch.h>

#include <arenai_model/constants.h>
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
#include "./core/drawn_shell_economy.h"
#include "./core/train_environment.h"
#include "./distributions/bernoulli.h"
#include "./distributions/gaussian_tanh.h"
#include "./networks/recurrent/liquid_actor.h"
#include "./networks/recurrent/liquid_critic.h"
#include "./networks_utils/torch_loader.h"

using namespace arenai;
using namespace arenai::agent;

namespace {
    // objective terms whose ascent direction on the liquid cell is projected on the fire logit
    const std::vector<std::string> TERMS{
        "pg_drive", "pg_canon", "pg_fire", "pg_zoom", "h_drive", "h_canon", "h_fire", "h_zoom",
        // fire PG split by best-target angle (< 5°) x distance (m)
        "pg_fire_al_0_100", "pg_fire_al_100_200", "pg_fire_al_200_inf", "pg_fire_off_0_100",
        "pg_fire_off_100_200", "pg_fire_off_200_inf"};
    // canon terms: PG per axis, PG by nearest-enemy distance (m), entropy bonus per axis
    const std::vector<std::string> CANON_TERMS{
        "pg_canon_x",
        "pg_canon_y",
        "pg_canon_near_0_100",
        "pg_canon_near_100_200",
        "pg_canon_near_200_inf",
        "h_canon_x",
        "h_canon_y",
        "h_dir_x",
        "h_dir_y"};
    // targets: mean fire logit over armed rows, over armed rows with a target within 5°, off-axis far;
    // mean log sigma of canon x / y with the nearest enemy < 100 m within 5° of the gun;
    // mean canon_x mu toward the nearest enemy < 100 m at 2.5-20° from the gun
    const std::vector<std::string> TARGETS{"z_armed",        "z_aligned",      "z_off_far",
                                           "log_sigma_x_on", "log_sigma_y_on", "mu_toward"};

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

    torch::Tensor flat_grad(const torch::Tensor &scalar, const std::vector<torch::Tensor> &params) {
        const auto grads = torch::autograd::grad(
            {scalar}, params, {}, /*retain_graph=*/true, /*create_graph=*/false,
            /*allow_unused=*/true);
        std::vector<torch::Tensor> flat;
        for (size_t i = 0; i < params.size(); i++)
            flat.push_back(
                grads[i].defined() ? grads[i].flatten() : torch::zeros_like(params[i]).flatten());
        return torch::cat(flat).detach();
    }

    // LiquidPpoTrainer::compute_gae advantages, one per impact scale (rewards + scale * impact)
    std::vector<torch::Tensor> rollout_advantages(
        const LiquidPpoRollout &rollout, const torch::Tensor &impact,
        const std::vector<float> &impact_scales, const std::shared_ptr<LiquidCritic> &critic,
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
        // the scaler divides every reward by one factor: recover it from a non-zero reward
        const auto raw = rollout.rewards.to(torch::kFloat);
        const auto nonzero = raw.abs() > 1e-6f;
        const float factor =
            nonzero.any().item<bool>()
                ? (rewards.masked_select(nonzero) / raw.masked_select(nonzero)).mean().item<float>()
                : 1.f;
        std::vector<torch::Tensor> result;
        for (const auto scale: impact_scales) {
            const auto deltas = rewards + factor * scale * impact.reshape(rewards.sizes())
                                + gamma * next_values * (1.f - cuts) - value_tensor;
            const auto advantages = generalized_advantages(deltas, segment_ends, gamma * lambda);
            result.push_back(normalized(advantages, rollout.valids.to(torch::kFloat)));
        }
        return result;
    }
}// namespace

int main(const int argc, char **argv) {
    argparse::ArgumentParser parser("arenai trigger gradients");

    parser.add_argument("--run_folder").required();
    parser.add_argument("--save").required();
    parser.add_argument("--resources_folder").required();
    parser.add_argument("--output").required();
    parser.add_argument("--nb_episodes").scan<'i', int>().default_value(2);
    parser.add_argument("--spawn_side").scan<'g', float>().default_value(1000.f);
    parser.add_argument("--tanks_per_block").scan<'i', int>().default_value(8);
    parser.add_argument("--impact_scales")
        .nargs(argparse::nargs_pattern::at_least_one)
        .scan<'g', float>()
        .default_value(std::vector<float>{0.f});
    parser.add_argument("--impact_sigma").scan<'g', float>().default_value(10.f);
    parser.add_argument("--scope").default_value(std::string("cell")).choices("cell", "actor");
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
    const int tanks_per_block = parser.get<int>("--tanks_per_block");
    // first scale is the reference the base terms use; each other adds the fire terms under it
    const auto impact_scales = parser.get<std::vector<float>>("--impact_scales");
    const float impact_sigma = parser.get<float>("--impact_sigma");
    std::vector<std::string> names(TERMS);
    for (size_t v = 1; v < impact_scales.size(); v++)
        for (size_t k = 2; k < TERMS.size(); k++)
            if (k == 2 || k >= 8)
                names.push_back(TERMS[k] + "@" + std::to_string(impact_scales[v]));
    names.insert(names.end(), CANON_TERMS.begin(), CANON_TERMS.end());
    const bool whole_actor = parser.get<std::string>("--scope") == "actor";
    const torch::Device device =
        parser.get<bool>("--cuda") ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);

    nlohmann::json config;
    std::ifstream(run_folder / "config.json") >> config;
    const auto &env_config = config.at("environment");
    const auto params = read_params(config.at("agent"));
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
    const auto critic = std::make_shared<LiquidCritic>(
        model::ENEMY_STATE_VECTOR_SIZE, params.hidden_size_sensors, params.vision_channels,
        params.group_norm_nums, params.panorama_channels, params.panorama_group_norm_nums,
        params.panorama_output_channels, params.neuron_number, params.unfolding_steps,
        params.delta_t);
    const auto scaler = std::make_shared<ReturnScaler>(params.gamma);
    const EntropyAlphas alphas(
        model::ENEMY_NB_CONTINUOUS_ACTION, model::ENEMY_NB_DISCRETE_ACTION, params.initial_alpha,
        params.alpha_learning_rate, params.continuous_target_entropy, params.discrete_target_proba);
    load_torch(save_folder, actor, "actor.pt");
    load_torch(save_folder, critic, "critic.pt");
    load_torch(save_folder, scaler, "return_scaler.pt");
    alphas.load(save_folder);

    // Adam second moments of the run, the preconditioner of the real update
    torch::optim::Adam actor_optim(actor->parameters(), params.actor_learning_rate);
    torch::load(actor_optim, (save_folder / "actor_optim.pt").string());

    // projected parameters: the liquid cell, or every actor parameter the run's Adam has stepped
    std::vector<torch::Tensor> cell_params;
    std::vector<std::string> projected;
    std::vector<torch::Tensor> preconditioners;
    for (const auto &item: actor->named_parameters()) {
        const auto &param = item.value();
        if (!whole_actor && item.key().rfind("liquid.", 0) != 0) continue;
        const auto found = actor_optim.state().find(param.unsafeGetTensorImpl());
        if (found == actor_optim.state().end()) continue;
        projected.push_back(item.key());
        const auto &state = static_cast<torch::optim::AdamParamState &>(*found->second);
        preconditioners.push_back((1.f / (state.exp_avg_sq().sqrt() + 1e-8f)).flatten());
    }
    const auto preconditioner = torch::cat(preconditioners).to(device);

    actor->to(device);
    critic->to(device);
    alphas.to(device);
    critic->eval();
    for (const auto &item: actor->named_parameters())
        if (std::ranges::find(projected, item.key()) != projected.end())
            cell_params.push_back(item.value());

    const auto hidden_state = std::make_shared<LiquidHiddenState>(actor);
    // the rows below are scored one by one: independent draws, whatever the run kept
    const LastingNoise noise(std::vector(model::ENEMY_NB_CONTINUOUS_ACTION, 0.f));
    const auto noise_memory = std::make_shared<NoiseMemory>(noise);
    const auto rollout_buffer = std::make_shared<LiquidPpoRolloutBuffer>();
    const auto collector =
        std::make_shared<LiquidPpoStepCollector>(rollout_buffer, hidden_state, noise_memory);
    const auto agent =
        std::make_shared<TorchLiquidPpoAgent>(actor, hidden_state, noise_memory, device, collector);

    auto graphics_backend = view::make_vulkan_backend();
    std::cout << "Vulkan device : " << graphics_backend->renderer_info() << std::endl;
    const auto env = std::make_unique<TrainTankEnvironment>(
        std::move(graphics_backend), nb_tanks, resources_folder, wanted_frequency,
        config.at("train").at("max_episode_steps").get<int>(),
        parser.get<int>("--vision_num_threads"), env_config.at("action_repeat").get<int>(),
        params.gamma);

    constexpr float aligned_radians = 5.f * std::numbers::pi_v<float> / 180.f;
    constexpr float toward_min_radians = 2.5f * std::numbers::pi_v<float> / 180.f;
    constexpr float toward_max_radians = 20.f * std::numbers::pi_v<float> / 180.f;
    const int64_t chunk = params.chunk_size;
    const auto nb_params = preconditioner.size(0);

    // one accumulator per term
    std::vector<torch::Tensor> term_sums, target_sums;
    for (size_t k = 0; k < names.size(); k++)
        term_sums.push_back(torch::zeros({nb_params}, device));
    for (size_t k = 0; k < TARGETS.size(); k++)
        target_sums.push_back(torch::zeros({nb_params}, device));
    double nb_rows = 0., nb_armed = 0., nb_aligned = 0., nb_off_far = 0., nb_on = 0.,
           nb_toward = 0.;
    std::vector<double> target_values(TARGETS.size(), 0.);
    // per rollout: row-mean ascent direction of each term
    std::vector<std::vector<torch::Tensor>> rollout_terms;

    torch::Tensor critic_carry;
    // [T][tank] aim geometry of the steps waiting in the rollout buffer
    std::vector<std::vector<AimGeometry>> geometries;
    // [T][tank] impact reward per landed shell, exp(-miss / sigma), miss to the shell's target
    std::vector<std::vector<float>> impacts;

    const auto consume_rollout = [&] {
        auto rollout = rollout_buffer->get_rollout();
        const auto nb_steps = rollout.rewards.size(0);
        const auto impact = torch::zeros({nb_steps, nb_tanks});
        for (int64_t t = 0; t < nb_steps; t++)
            for (int i = 0; i < nb_tanks; i++) impact[t][i] = impacts[t][i];
        impacts.erase(impacts.begin(), impacts.begin() + nb_steps);
        const auto advantages_per_scale = rollout_advantages(
            rollout, impact, impact_scales, critic, scaler, critic_carry, params.gamma,
            params.gae_lambda, device);
        const auto aligned = torch::zeros({nb_steps, nb_tanks, 1});
        const auto buckets = torch::zeros({nb_steps, nb_tanks, 1});
        // nearest-enemy distance bucket, nearest < 100 m within 5°, sign lowering its 2.5-20° bearing
        const auto nears = torch::zeros({nb_steps, nb_tanks, 1});
        const auto on_targets = torch::zeros({nb_steps, nb_tanks, 1});
        const auto towards = torch::zeros({nb_steps, nb_tanks, 1});
        for (int64_t t = 0; t < nb_steps; t++)
            for (int i = 0; i < nb_tanks; i++) {
                const auto &geometry = geometries[t][i];
                const bool is_aligned = geometry.best_angle < aligned_radians;
                const int range = geometry.best_distance < 100.f   ? 0
                                  : geometry.best_distance < 200.f ? 1
                                                                   : 2;
                aligned[t][i][0] = is_aligned ? 1.f : 0.f;
                buckets[t][i][0] = static_cast<float>((is_aligned ? 0 : 3) + range);
                const bool has_near = geometry.distance >= 0.f && geometry.distance < 100.f;
                const float bearing = std::abs(geometry.yaw);
                nears[t][i][0] = has_near ? 0.f : geometry.distance < 200.f ? 1.f : 2.f;
                if (geometry.distance < 0.f) nears[t][i][0] = 2.f;
                on_targets[t][i][0] = has_near && bearing < aligned_radians ? 1.f : 0.f;
                if (has_near && bearing >= toward_min_radians && bearing < toward_max_radians)
                    towards[t][i][0] = geometry.yaw > 0.f ? -1.f : 1.f;
            }
        geometries.erase(geometries.begin(), geometries.begin() + nb_steps);

        std::vector<torch::Tensor> local_sums;
        for (size_t k = 0; k < names.size(); k++)
            local_sums.push_back(torch::zeros({nb_params}, device));
        double local_rows = 0.;

        actor->train(true);
        for (int64_t start = 0; start + chunk <= nb_steps; start += chunk) {
            for (int first = 0; first < nb_tanks; first += tanks_per_block) {
                const auto tanks =
                    torch::arange(first, std::min(first + tanks_per_block, nb_tanks));
                // [T, N, ...] -> [tanks, chunk, ...]
                const auto cut = [&](const torch::Tensor &tensor) {
                    return tensor.slice(0, start, start + chunk)
                        .index_select(1, tanks)
                        .transpose(0, 1)
                        .contiguous()
                        .to(device);
                };
                const auto out = actor->act_sequence(
                    cut(rollout.states.get_vision()), cut(rollout.states.get_panorama()),
                    cut(rollout.states.get_state()), cut(rollout.actor_hiddens),
                    cut(rollout.episode_starts.unsqueeze(1).expand({-1, rollout.rewards.size(1)})));

                const auto valid = cut(rollout.valids).to(torch::kFloat).flatten(0, 1);
                const auto rows = [&](const torch::Tensor &tensor) { return tensor.flatten(0, 1); };
                const auto mu = rows(out.mu);
                const auto sigma = rows(out.sigma);
                const auto proba = rows(out.discrete);
                const auto fire_mask = rows(cut(rollout.states.get_fire_mask()));
                const auto mask = TorchState::discrete_action_mask(fire_mask, proba.size(-1));
                const auto adv = rows(cut(advantages_per_scale[0]));
                const auto log_pdf =
                    gaussian_tanh_log_pdf(rows(cut(rollout.continuous_pre_tanhs)), mu, sigma);
                const auto log_bern =
                    bernoulli_log_proba(rows(cut(rollout.actions.discrete_action)), proba) * mask;
                const auto h_cont = alphas.continuous().detach() * gaussian_tanh_entropy(mu, sigma);
                const auto h_disc = alphas.discrete().detach() * bernoulli_entropy(proba) * mask;

                const auto live = [&](const torch::Tensor &tensor) {
                    return (tensor * valid).sum();
                };
                std::vector<torch::Tensor> terms{
                    live(adv * log_pdf.slice(1, 0, 2).sum(-1, true)),
                    live(adv * log_pdf.slice(1, 2, 4).sum(-1, true)),
                    live(adv * log_bern.slice(1, 0, 1)),
                    live(adv * log_bern.slice(1, 1, 2)),
                    live(h_cont.slice(1, 0, 2).sum(-1, true)),
                    live(h_cont.slice(1, 2, 4).sum(-1, true)),
                    live(h_disc.slice(1, 0, 1)),
                    live(h_disc.slice(1, 1, 2))};
                const auto bucket = rows(cut(buckets));
                for (int b = 0; b < 6; b++)
                    terms.push_back(live(adv * log_bern.slice(1, 0, 1) * (bucket == b)));
                for (size_t v = 1; v < impact_scales.size(); v++) {
                    const auto adv_v = rows(cut(advantages_per_scale[v]));
                    terms.push_back(live(adv_v * log_bern.slice(1, 0, 1)));
                    for (int b = 0; b < 6; b++)
                        terms.push_back(live(adv_v * log_bern.slice(1, 0, 1) * (bucket == b)));
                }

                const auto near = rows(cut(nears));
                terms.push_back(live(adv * log_pdf.slice(1, 2, 3)));
                terms.push_back(live(adv * log_pdf.slice(1, 3, 4)));
                for (int b = 0; b < 3; b++)
                    terms.push_back(live(adv * log_pdf.slice(1, 2, 4).sum(-1, true) * (near == b)));
                for (const int axis: {2, 3, 0, 1})
                    terms.push_back(live(h_cont.slice(1, axis, axis + 1)));

                const auto armed = fire_mask.slice(1, 0, 1) * valid;
                const auto armed_aligned = armed * rows(cut(aligned));
                const auto z_fire = torch::logit(proba.slice(1, 0, 1), 1e-6);
                // off-axis, target >= 200 m: where spraying would grow
                const auto armed_off_far = armed * (bucket == 5);
                const auto on_target = rows(cut(on_targets)) * valid;
                const auto toward = rows(cut(towards)) * valid;
                const std::vector<torch::Tensor> targets{
                    (z_fire * armed).sum(),
                    (z_fire * armed_aligned).sum(),
                    (z_fire * armed_off_far).sum(),
                    (sigma.slice(1, 2, 3).log() * on_target).sum(),
                    (sigma.slice(1, 3, 4).log() * on_target).sum(),
                    (mu.slice(1, 2, 3) * toward).sum()};

                for (size_t k = 0; k < terms.size(); k++) {
                    const auto grad = flat_grad(terms[k], cell_params);
                    term_sums[k] += grad;
                    local_sums[k] += grad;
                }
                local_rows += valid.sum().item<double>();
                for (size_t k = 0; k < targets.size(); k++) {
                    target_sums[k] += flat_grad(targets[k], cell_params);
                    target_values[k] += targets[k].item<double>();
                }
                nb_on += on_target.sum().item<double>();
                nb_toward += toward.abs().sum().item<double>();
                nb_rows += valid.sum().item<double>();
                nb_armed += armed.sum().item<double>();
                nb_aligned += armed_aligned.sum().item<double>();
                nb_off_far += armed_off_far.sum().item<double>();
            }
        }
        actor->train(false);
        for (auto &sum: local_sums) sum /= local_rows;
        rollout_terms.push_back(local_sums);
        std::cout << "rollout : " << nb_steps << " steps, " << nb_rows << " rows" << std::endl;
    };

    for (int episode = 0; episode < nb_episodes; episode++) {
        auto state = TorchState(env->reset(
            {.center = {0.f, 0.f}, .width = spawn_side, .height = spawn_side},
            sample_shell_economies(shell_economy, nb_tanks, reserve_rng)));
        bool is_done = false;
        while (!is_done) {
            geometries.push_back(env->aim_geometry());
            const auto action = agent->act(state.to(device), true);
            const auto steps = env->step(wanted_frequency, action.to_actions());
            const TorchStep torch_step(steps);
            std::vector<float> step_impacts;
            for (const auto &detail: env->last_step_reward_details()) {
                const auto landed = static_cast<float>(detail.landed_shells.size());
                float sum_miss_distance = 0.f;
                for (const auto &shell: detail.landed_shells)
                    sum_miss_distance += shell.miss_distance;
                step_impacts.push_back(
                    landed > 0.f ? landed * std::exp(-sum_miss_distance / landed / impact_sigma)
                                 : 0.f);
            }
            impacts.push_back(step_impacts);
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
    if (rollout_buffer->nb_complete_steps() >= static_cast<size_t>(chunk)) consume_rollout();

    // per objective term: ascent direction d (row mean) projected on the gradient of each target mean
    nlohmann::json result;
    result["rows"] = nb_rows;
    result["armed"] = nb_armed;
    result["aligned"] = nb_aligned;
    const std::vector<double> target_counts{nb_armed, nb_aligned, nb_off_far,
                                            nb_on,    nb_on,      nb_toward};
    for (size_t j = 0; j < TARGETS.size(); j++) {
        const auto g = target_sums[j] / target_counts[j];
        result["target_rows"][TARGETS[j]] = target_counts[j];
        result["target_mean"][TARGETS[j]] = target_values[j] / target_counts[j];
        for (size_t k = 0; k < names.size(); k++) {
            const auto d = term_sums[k] / nb_rows;
            const auto d_adam = d * preconditioner;
            std::vector<double> per_rollout;
            for (const auto &terms: rollout_terms)
                per_rollout.push_back((g * terms[k] * preconditioner).sum().item<double>());
            result[TARGETS[j]][names[k]] = {
                {"adam_dz_rollouts", per_rollout},
                {"sgd_dz", (g * d).sum().item<double>()},
                {"sgd_cos", torch::cosine_similarity(g, d, 0).item<double>()},
                {"adam_dz", (g * d_adam).sum().item<double>()},
                {"adam_cos", torch::cosine_similarity(g, d_adam, 0).item<double>()},
                {"norm", d.norm().item<double>()}};
        }
    }
    std::ofstream(parser.get<std::string>("--output")) << result.dump(2) << std::endl;
    std::cout << result.dump(2) << std::endl;
    return 0;
}
