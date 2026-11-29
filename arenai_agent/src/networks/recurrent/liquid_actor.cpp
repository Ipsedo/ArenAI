#include "./liquid_actor.h"

#include <cmath>

#include "../../networks_utils/init.h"
#include "../constants.h"
#include "../misc.h"

using namespace arenai;
using namespace arenai::agent;

namespace arenai::agent {

    namespace {
        // leading continuous actions driven by the drive cell: dir_x, dir_y
        constexpr int NB_DRIVE_ACTIONS = 2;

        std::shared_ptr<LiquidCell> make_cell(
            const int neuron_number, const int input_size, const int unfolding_steps,
            const float delta_t) {
            return std::make_shared<LiquidCell>(
                neuron_number, input_size, neuron_number, unfolding_steps,
                torch::nn::AnyModule(torch::nn::SiLU()), delta_t);
        }
    }// namespace

    LiquidActor::LiquidActor(
        const int &nb_sensors, const int &nb_continuous_actions, const int &nb_discrete_actions,
        const int &hidden_size_sensors, const std::vector<std::tuple<int, int>> &vision_channels,
        const std::vector<int> &group_norm_nums,
        const std::shared_ptr<PanoramaMaskNetwork> &panorama_encoder, const int &neuron_number,
        const int &unfolding_steps, const float &delta_t, const float &initial_sigma,
        const std::vector<float> &initial_discrete_probas)
        : vision_encoder(register_module(
            "vision_encoder", std::make_shared<AimMaskNetwork>(vision_channels, group_norm_nums))),
          panorama_encoder(register_module("panorama_encoder", panorama_encoder)),
          sensors_encoder(register_module(
              "sensors_encoder",
              torch::nn::Sequential(
                  torch::nn::Linear(
                      torch::nn::LinearOptions(nb_sensors, hidden_size_sensors).bias(false)),
                  torch::nn::LayerNorm(torch::nn::LayerNormOptions({hidden_size_sensors})),
                  torch::nn::SiLU()))),
          liquid(register_module(
              "liquid", make_cell(
                            neuron_number,
                            hidden_size_sensors + vision_encoder->get_output_size()
                                + panorama_encoder->get_output_size(),
                            unfolding_steps, delta_t))),
          drive_liquid(register_module(
              "drive_liquid", make_cell(
                                  neuron_number,
                                  hidden_size_sensors + vision_encoder->get_output_size()
                                      + panorama_encoder->get_output_size(),
                                  unfolding_steps, delta_t))),
          mu(register_module(
              "mu", torch::nn::Linear(neuron_number, nb_continuous_actions - NB_DRIVE_ACTIONS))),
          sigma(register_module(
              "sigma",
              torch::nn::Sequential(
                  torch::nn::Linear(neuron_number, nb_continuous_actions - NB_DRIVE_ACTIONS),
                  SoftClamp(LOG_SIGMA_MIN, LOG_SIGMA_MAX), Exp()))),
          discrete(register_module(
              "discrete",
              torch::nn::Sequential(
                  torch::nn::Linear(neuron_number, nb_discrete_actions), torch::nn::Sigmoid()))),
          drive_mu(register_module("drive_mu", torch::nn::Linear(neuron_number, NB_DRIVE_ACTIONS))),
          drive_sigma(register_module(
              "drive_sigma", torch::nn::Sequential(
                                 torch::nn::Linear(neuron_number, NB_DRIVE_ACTIONS),
                                 SoftClamp(LOG_SIGMA_MIN, LOG_SIGMA_MAX), Exp()))) {

        TORCH_CHECK(
            nb_continuous_actions > NB_DRIVE_ACTIONS,
            "the aim cell needs continuous actions after dir_x, dir_y");

        sensors_encoder->apply(init_hidden_weights);

        // zero bias puts the initial mode at the action-range center
        mu->apply(init_mu_output_weights);
        drive_mu->apply(init_mu_output_weights);
        const auto init_sigma = [initial_sigma](Module &m) {
            init_log_sigma_output_weights(m, initial_sigma);
        };
        sigma->apply(init_sigma);
        drive_sigma->apply(init_sigma);

        discrete->apply([&initial_discrete_probas](Module &m) {
            init_discrete_output_weights(m, initial_discrete_probas);
        });
    }

    std::tuple<torch::Tensor, AimMaskOutput> LiquidActor::encode(
        const torch::Tensor &vision, const torch::Tensor &panorama, const torch::Tensor &sensors) {
        auto aim_mask = vision_encoder->forward(vision);
        auto encoded = torch::cat(
            {aim_mask.spatial, panorama_encoder->forward(panorama),
             sensors_encoder->forward(sensors)},
            1);
        return {encoded, aim_mask};
    }

    LiquidActorOutput LiquidActor::act(
        const torch::Tensor &vision, const torch::Tensor &panorama, const torch::Tensor &sensors,
        const torch::Tensor &x_t) {
        const auto [encoded, aim_mask] = encode(vision, panorama, sensors);
        const auto x = x_t.chunk(2, 1);

        const auto [aim_output, next_x_aim] = liquid->forward_step(x[0], encoded);
        const auto [drive_output, next_x_drive] = drive_liquid->forward_step(x[1], encoded);
        const auto [mu_out, sigma_out, discrete_out] = heads(aim_output, drive_output);

        return {
            .mu = mu_out,
            .sigma = sigma_out,
            .discrete = discrete_out,
            .next_x = torch::cat({next_x_aim, next_x_drive}, 1),
            .features = aim_output,
            .vision_features = aim_mask.spatial,
            .aim_mask_logits = aim_mask.logits};
    }

    LiquidActorOutput LiquidActor::act_sequence(
        const torch::Tensor &vision, const torch::Tensor &panorama, const torch::Tensor &sensors,
        const torch::Tensor &x_t) {
        const auto batch_size = vision.size(0);
        const auto nb_steps = vision.size(1);

        // the encoders are step-wise: fold time into the row dimension
        const auto [flat_encoded, aim_mask] =
            encode(vision.flatten(0, 1), panorama.flatten(0, 1), sensors.flatten(0, 1));
        const auto encoded = flat_encoded.reshape({batch_size, nb_steps, -1});

        const auto x = x_t.chunk(2, 1);
        auto x_aim = x[0];
        auto x_drive = x[1];

        std::vector<torch::Tensor> aim_outputs, drive_outputs;
        aim_outputs.reserve(nb_steps);
        drive_outputs.reserve(nb_steps);

        for (auto t = 0; t < nb_steps; t++) {
            const auto input_t = encoded.index({at::indexing::Slice(), t, at::indexing::Slice()});

            auto [aim_output, next_x_aim] = liquid->forward_step(x_aim, input_t);
            auto [drive_output, next_x_drive] = drive_liquid->forward_step(x_drive, input_t);

            x_aim = next_x_aim;
            x_drive = next_x_drive;
            aim_outputs.push_back(aim_output);
            drive_outputs.push_back(drive_output);
        }

        const auto aim_output = torch::stack(aim_outputs, 1);
        const auto [mu_out, sigma_out, discrete_out] =
            heads(aim_output, torch::stack(drive_outputs, 1));

        return {
            .mu = mu_out,
            .sigma = sigma_out,
            .discrete = discrete_out,
            .next_x = torch::cat({x_aim, x_drive}, 1),
            .features = aim_output,
            .vision_features = aim_mask.spatial.reshape({batch_size, nb_steps, -1}),
            .aim_mask_logits = aim_mask.logits.unflatten(0, {batch_size, nb_steps})};
    }

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
    LiquidActor::heads(const torch::Tensor &aim, const torch::Tensor &drive) {
        // continuous order: dir_x, dir_y, canon_x, canon_y
        return {
            torch::cat({drive_mu->forward(drive), mu->forward(aim)}, -1),
            torch::cat({drive_sigma->forward(drive), sigma->forward(aim)}, -1),
            discrete->forward(aim)};
    }

    torch::Tensor LiquidActor::initial_state(const int batch_size) const {
        return torch::cat(
            {liquid->get_first_x(batch_size), drive_liquid->get_first_x(batch_size)}, 1);
    }

}// namespace arenai::agent
