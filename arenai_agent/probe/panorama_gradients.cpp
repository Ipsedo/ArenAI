#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numbers>
#include <stdexcept>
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
#include "./agents/heading_lead.h"
#include "./agents/ppo_liquid/liquid_hidden_state.h"
#include "./agents/ppo_liquid/liquid_ppo_agent.h"
#include "./agents/ppo_liquid/liquid_ppo_collector.h"
#include "./agents/ppo_liquid/liquid_ppo_hyperparams.h"
#include "./agents/ppo_liquid/liquid_ppo_rollout_buffer.h"
#include "./agents/ppo_objective.h"
#include "./agents/return_scaler.h"
#include "./agents/torch_types.h"
#include "./core/aim_potential_shaping.h"
#include "./core/train_environment.h"
#include "./distributions/bernoulli.h"
#include "./distributions/gaussian_tanh.h"
#include "./networks/recurrent/liquid_actor.h"
#include "./networks/recurrent/liquid_critic.h"
#include "./networks_utils/torch_loader.h"

using namespace arenai;
using namespace arenai::agent;

namespace {
    // nearest living enemy: off the main field (30-150 deg) by distance (m), in field (5-30 deg, < 100 m)
    const std::vector<std::string> BUCKETS{
        "off_0_60", "off_60_100", "off_100_200", "off_200_inf", "in_0_100"};
    constexpr int NB_BUCKETS = 5;
    // advantages: the run's, an oracle paying the canon yaw noise toward an off-field nearest, the run's shuffled
    const std::vector<std::string> ADVANTAGES{"run", "oracle", "shuffled"};
    const std::vector<std::string> HEADS{"canon_x", "canon_y", "drive", "fire", "zoom"};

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

    // LiquidPpoTrainer::compute_gae advantages: normalised event GAE plus the one-step aim shaping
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
        return shaped_advantages(
                   generalized_advantages(deltas, segment_ends, gamma * lambda),
                   scaler->in_return_units(rollout.aim_shapings), value_tensor,
                   rollout.valids.to(torch::kFloat))
            .advantages;
    }
}// namespace

int main(const int argc, char **argv) {
    argparse::ArgumentParser parser("arenai panorama gradients");

    parser.add_argument("--run_folder").required();
    parser.add_argument("--save").required();
    parser.add_argument("--resources_folder").required();
    parser.add_argument("--output").required();
    parser.add_argument("--nb_episodes").scan<'i', int>().default_value(8);
    parser.add_argument("--spawn_side").scan<'g', float>().default_value(500.f);
    parser.add_argument("--tanks_per_block").scan<'i', int>().default_value(8);
    parser.add_argument("--cuda").default_value(false).implicit_value(true);
    parser.add_argument("--projected")
        .nargs(argparse::nargs_pattern::at_least_one)
        .default_value(std::vector<std::string>{"panorama_encoder."});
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
    const torch::Device device =
        parser.get<bool>("--cuda") ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);

    // objective terms: PG of each head under each advantage, canon yaw PG by bucket, entropy bonus
    std::vector<std::string> names;
    for (const auto &advantage: ADVANTAGES)
        for (const auto &head: HEADS) names.push_back("pg_" + head + "@" + advantage);
    for (const auto &bucket: BUCKETS) names.push_back("pg_canon_x_" + bucket + "@run");
    names.emplace_back("entropy");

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

    // projected parameters: one group per name prefix, laid end to end in one flat vector
    const auto groups = parser.get<std::vector<std::string>>("--projected");
    std::vector<std::string> projected;
    std::vector<torch::Tensor> preconditioners;
    // [group] first index and size of the group in the flat vector
    std::vector<int64_t> group_offsets, group_sizes;
    int64_t offset = 0;
    for (const auto &group: groups) {
        group_offsets.push_back(offset);
        for (const auto &item: actor->named_parameters()) {
            if (item.key().rfind(group, 0) != 0) continue;
            const auto found = actor_optim.state().find(item.value().unsafeGetTensorImpl());
            if (found == actor_optim.state().end()) continue;
            projected.push_back(item.key());
            const auto &state = static_cast<torch::optim::AdamParamState &>(*found->second);
            preconditioners.push_back((1.f / (state.exp_avg_sq().sqrt() + 1e-8f)).flatten());
            offset += preconditioners.back().size(0);
        }
        group_sizes.push_back(offset - group_offsets.back());
        if (group_sizes.back() == 0)
            throw std::invalid_argument("no actor parameter starts with " + group);
    }
    const auto preconditioner = torch::cat(preconditioners).to(device);

    actor->to(device);
    critic->to(device);
    alphas.to(device);
    critic->eval();
    std::map<std::string, torch::Tensor> named;
    for (const auto &item: actor->named_parameters()) named[item.key()] = item.value();
    std::vector<torch::Tensor> projected_params;
    for (const auto &key: projected) projected_params.push_back(named.at(key));
    std::cout << "projected parameters : " << projected.size() << " tensors, "
              << preconditioner.size(0) << " values" << std::endl;

    const auto hidden_state = std::make_shared<LiquidHiddenState>(actor);
    const auto rollout_buffer = std::make_shared<LiquidPpoRolloutBuffer>();
    const auto collector = std::make_shared<LiquidPpoStepCollector>(rollout_buffer, hidden_state);
    const auto agent =
        std::make_shared<TorchLiquidPpoAgent>(actor, hidden_state, device, collector);
    const auto aim_shaping =
        std::make_shared<AimPotentialShaping>(params.gamma, params.aim_shaping_scale);

    auto graphics_backend = view::make_vulkan_backend();
    std::cout << "Vulkan device : " << graphics_backend->renderer_info() << std::endl;
    const auto env = std::make_unique<TrainTankEnvironment>(
        std::move(graphics_backend), nb_tanks, resources_folder, wanted_frequency,
        config.at("train").at("max_episode_steps").get<int>(),
        parser.get<int>("--vision_num_threads"), env_config.at("action_repeat").get<int>());

    constexpr float degree = std::numbers::pi_v<float> / 180.f;
    const int64_t chunk = params.chunk_size;
    const auto nb_params = preconditioner.size(0);

    // per bucket: gradient of the summed target (canon yaw mu toward the nearest), its value, its rows
    std::vector<torch::Tensor> target_sums;
    for (int b = 0; b < NB_BUCKETS; b++) target_sums.push_back(torch::zeros({nb_params}, device));
    std::vector<double> target_values(NB_BUCKETS, 0.), target_rows(NB_BUCKETS, 0.);
    // per rollout: row-mean ascent direction of each term
    std::vector<std::vector<torch::Tensor>> rollout_terms;
    std::vector<double> rollout_rows;
    double nb_rows = 0.;

    torch::Tensor critic_carry;
    torch::manual_seed(0);
    // [T][tank] aim geometry of the steps waiting in the rollout buffer
    std::vector<std::vector<AimGeometry>> geometries;

    const auto consume_rollout = [&] {
        auto rollout = rollout_buffer->get_rollout();
        const auto nb_steps = rollout.rewards.size(0);
        const auto advantages = rollout_advantages(
            rollout, critic, scaler, critic_carry, params.gamma, params.gae_lambda, device);
        // [T, N, 1] bucket of the nearest enemy (NB_BUCKETS = none), sign turning canon yaw toward it
        const auto buckets = torch::full({nb_steps, nb_tanks, 1}, static_cast<float>(NB_BUCKETS));
        const auto toward = torch::zeros({nb_steps, nb_tanks, 1});
        for (int64_t t = 0; t < nb_steps; t++)
            for (int i = 0; i < nb_tanks; i++) {
                const auto &geometry = geometries[t][i];
                if (geometry.distance < 0.f) continue;
                const float bearing = std::abs(geometry.yaw);
                toward[t][i][0] = geometry.yaw > 0.f ? -1.f : 1.f;
                if (bearing >= 30.f * degree && bearing <= 150.f * degree)
                    buckets[t][i][0] = geometry.distance < 60.f    ? 0.f
                                       : geometry.distance < 100.f ? 1.f
                                       : geometry.distance < 200.f ? 2.f
                                                                   : 3.f;
                else if (
                    bearing >= 5.f * degree && bearing < 30.f * degree && geometry.distance < 100.f)
                    buckets[t][i][0] = 4.f;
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
                    cut(rollout.states.get_state()),
                    rollout.actor_hiddens[start].index_select(0, tanks).to(device));

                const auto rows = [&](const torch::Tensor &tensor) { return tensor.flatten(0, 1); };
                const auto valid = rows(cut(rollout.valids)).to(torch::kFloat);
                const auto mu = rows(out.mu);
                const auto sigma = rows(out.sigma);
                const auto proba = rows(out.discrete);
                const auto pre_tanh = rows(cut(rollout.continuous_pre_tanhs));
                const auto mask = TorchState::discrete_action_mask(
                    rows(cut(rollout.states.get_fire_mask())), proba.size(-1));
                const auto log_pdf = gaussian_tanh_log_pdf(pre_tanh, mu, sigma);
                const auto log_bern =
                    bernoulli_log_proba(rows(cut(rollout.actions.discrete_action)), proba) * mask;
                const auto bucket = rows(cut(buckets));
                const auto sign = rows(cut(toward));
                const auto off_field = (bucket < 4.f).to(torch::kFloat) * valid;

                // advantages of this block
                const auto run = rows(cut(advantages)) * valid;
                // canon yaw noise toward an off-field nearest, scaled to the run advantage's unit row sd
                const auto noise =
                    ((pre_tanh.slice(1, 2, 3) - mu.slice(1, 2, 3)) / sigma.slice(1, 2, 3)).detach();
                const auto paid = noise * sign * off_field;
                const auto oracle =
                    paid / (paid.pow(2).sum() / valid.sum().clamp_min(1.f)).sqrt().clamp_min(1e-6f);
                const auto live_index = torch::nonzero(valid.flatten() > 0.5f).squeeze(-1);
                const auto shuffled_values =
                    run.flatten()
                        .index_select(0, live_index)
                        .index_select(
                            0, torch::randperm(
                                   live_index.size(0), torch::TensorOptions().device(device)));
                const auto shuffled = torch::zeros_like(run.flatten())
                                          .index_copy(0, live_index, shuffled_values)
                                          .reshape(run.sizes());

                const auto head_log_probs = std::vector{
                    log_pdf.slice(1, 2, 3), log_pdf.slice(1, 3, 4),
                    log_pdf.slice(1, 0, 2).sum(-1, true), log_bern.slice(1, 0, 1),
                    log_bern.slice(1, 1, 2)};
                std::vector<torch::Tensor> terms;
                for (const auto &advantage: {run, oracle, shuffled})
                    for (const auto &log_prob: head_log_probs)
                        terms.push_back((advantage * log_prob).sum());
                for (int b = 0; b < NB_BUCKETS; b++)
                    terms.push_back(
                        (run * log_pdf.slice(1, 2, 3) * (bucket == static_cast<float>(b))).sum());
                terms.push_back(
                    ((alphas.continuous().detach() * gaussian_tanh_entropy(mu, sigma)).sum(-1, true)
                     + (alphas.discrete().detach() * bernoulli_entropy(proba) * mask).sum(-1, true))
                        .mul(valid)
                        .sum());

                for (size_t k = 0; k < terms.size(); k++)
                    local_sums[k] += flat_grad(terms[k], projected_params);
                for (int b = 0; b < NB_BUCKETS; b++) {
                    const auto in_bucket =
                        (bucket == static_cast<float>(b)).to(torch::kFloat) * valid;
                    const auto target = (mu.slice(1, 2, 3) * sign * in_bucket).sum();
                    target_sums[b] += flat_grad(target, projected_params);
                    target_values[b] += target.item<double>();
                    target_rows[b] += in_bucket.sum().item<double>();
                }
                local_rows += valid.sum().item<double>();
            }
        }
        actor->train(false);
        for (auto &sum: local_sums) sum = (sum / local_rows).cpu();
        rollout_terms.push_back(local_sums);
        rollout_rows.push_back(local_rows);
        nb_rows += local_rows;
        std::cout << "rollout : " << nb_steps << " steps, " << local_rows << " rows" << std::endl;
    };

    HeadingLead heading_lead(
        nb_tanks, wanted_frequency * static_cast<float>(env_config.at("action_repeat").get<int>()));

    for (int episode = 0; episode < nb_episodes; episode++) {
        auto state = TorchState(env->reset(spawn_side, spawn_side, shell_economy));
        for (int tank = 0; tank < nb_tanks; tank++) heading_lead.reset(tank);
        aim_shaping->reset(torch::tensor(env->aim_potentials()));
        bool is_done = false;
        while (!is_done) {
            geometries.push_back(env->aim_geometry());
            const auto action = agent->act(state.to(device), true);
            const auto steps = env->step(wanted_frequency, heading_lead.actuate(action));
            const TorchStep torch_step(steps);
            collector->on_transition(
                torch_step.get_rewards(),
                aim_shaping->shape(
                    torch_step.get_is_done().logical_or(torch_step.get_is_truncated()),
                    torch::tensor(env->aim_potentials())),
                torch_step.get_is_done(), torch_step.get_is_truncated());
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

    // per target bucket and term: first-order change of the target mean along the term's step
    nlohmann::json result;
    result["rows"] = nb_rows;
    result["rollout_rows"] = rollout_rows;
    result["projected"] = projected;
    const auto cpu_preconditioner = preconditioner.cpu();
    for (int b = 0; b < NB_BUCKETS; b++) {
        result["target_rows"][BUCKETS[b]] = target_rows[b];
        result["target_mean"][BUCKETS[b]] =
            target_rows[b] > 0. ? target_values[b] / target_rows[b] : 0.;
    }
    for (size_t group = 0; group < groups.size(); group++) {
        const auto slice = [&](const torch::Tensor &flat) {
            return flat.slice(0, group_offsets[group], group_offsets[group] + group_sizes[group]);
        };
        auto &out = result["groups"][groups[group]];
        out["values"] = group_sizes[group];
        const auto group_preconditioner = slice(cpu_preconditioner);
        for (int b = 0; b < NB_BUCKETS; b++) {
            if (target_rows[b] <= 0.) continue;
            const auto g = slice((target_sums[b] / target_rows[b]).cpu());
            for (size_t k = 0; k < names.size(); k++) {
                std::vector<double> adam, sgd;
                for (const auto &terms: rollout_terms) {
                    const auto term = slice(terms[k]);
                    adam.push_back((g * term * group_preconditioner).sum().item<double>());
                    sgd.push_back((g * term).sum().item<double>());
                }
                const auto adam_tensor = torch::tensor(adam, torch::kFloat64);
                const auto n = static_cast<double>(adam.size());
                out[BUCKETS[b]][names[k]] = {
                    {"adam_dz_rollouts", adam},
                    {"adam_dz_mean", adam_tensor.mean().item<double>()},
                    {"adam_dz_se", n > 1. ? adam_tensor.std().item<double>() / std::sqrt(n) : 0.},
                    {"sgd_dz_mean", torch::tensor(sgd, torch::kFloat64).mean().item<double>()}};
            }
        }
        // gradient norm of each term on the group (row mean, per rollout mean)
        for (size_t k = 0; k < names.size(); k++) {
            double norm = 0.;
            for (const auto &terms: rollout_terms) norm += slice(terms[k]).norm().item<double>();
            out["norm"][names[k]] = norm / static_cast<double>(rollout_terms.size());
        }
    }
    std::ofstream(parser.get<std::string>("--output")) << result.dump(2) << std::endl;

    // summary: adam dz mean (se) of the canon yaw PG per group, advantage and target bucket
    for (const auto &group: groups)
        for (int b = 0; b < NB_BUCKETS; b++) {
            const auto &name = BUCKETS[b];
            const auto &out = result["groups"][group];
            if (!out.contains(name)) continue;
            std::cout << group << " " << name << " (rows " << target_rows[b] << ", mu toward "
                      << result["target_mean"][name].get<double>() << ")";
            for (const auto &advantage: ADVANTAGES) {
                const auto &cell = out[name]["pg_canon_x@" + advantage];
                std::cout << "  " << advantage << " " << cell["adam_dz_mean"].get<double>() << " ("
                          << cell["adam_dz_se"].get<double>() << ")";
            }
            std::cout << std::endl;
        }
    return 0;
}
