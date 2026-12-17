#include "./liquid_actor.h"

#include <cmath>

#include "../../networks_utils/init.h"
#include "../constants.h"
#include "../misc.h"

using namespace arenai;
using namespace arenai::agent;

namespace arenai::agent {

    LiquidActor::LiquidActor(
        const int &nb_sensors, const int &nb_continuous_actions, const int &nb_discrete_actions,
        const int &hidden_size_sensors, const std::vector<std::tuple<int, int>> &vision_channels,
        const std::vector<int> &group_norm_nums,
        const std::vector<std::tuple<int, int>> &panorama_channels,
        const std::vector<int> &panorama_group_norm_nums, const int &panorama_output_channels,
        const int &neuron_number, const int &unfolding_steps, const float &delta_t,
        const float &initial_sigma, const std::vector<float> &initial_discrete_probas)
        : vision_encoder(register_module(
              "vision_encoder",
              std::make_shared<ConvolutionNetwork>(vision_channels, group_norm_nums))),
          panorama_encoder(register_module(
              "panorama_encoder",
              std::make_shared<PanoramaEncoder>(
                  panorama_channels, panorama_group_norm_nums, panorama_output_channels))),
          sensors_encoder(register_module(
              "sensors_encoder",
              torch::nn::Sequential(
                  torch::nn::Linear(
                      torch::nn::LinearOptions(nb_sensors, hidden_size_sensors).bias(false)),
                  torch::nn::LayerNorm(torch::nn::LayerNormOptions({hidden_size_sensors})),
                  torch::nn::SiLU()))),
          liquid(register_module(
              "liquid", std::make_shared<LiquidCell>(
                            neuron_number,
                            hidden_size_sensors + vision_encoder->get_output_size()
                                + panorama_encoder->get_output_size(),
                            neuron_number, unfolding_steps, torch::nn::AnyModule(torch::nn::SiLU()),
                            delta_t))),
          mu(register_module("mu", torch::nn::Linear(neuron_number, nb_continuous_actions))),
          sigma(register_module(
              "sigma", torch::nn::Sequential(
                           torch::nn::Linear(neuron_number, nb_continuous_actions),
                           SoftClamp(LOG_SIGMA_MIN, LOG_SIGMA_MAX), Exp()))),
          discrete(register_module(
              "discrete",
              torch::nn::Sequential(
                  torch::nn::Linear(neuron_number, nb_discrete_actions), torch::nn::Sigmoid()))) {

        vision_encoder->apply(init_hidden_weights);
        sensors_encoder->apply(init_hidden_weights);

        // zero bias puts the initial mode at the action-range center
        mu->apply(init_mu_output_weights);
        sigma->apply(
            [initial_sigma](Module &m) { init_log_sigma_output_weights(m, initial_sigma); });

        discrete->apply([&initial_discrete_probas](Module &m) {
            init_discrete_output_weights(m, initial_discrete_probas);
        });
    }

    torch::Tensor LiquidActor::encode(
        const torch::Tensor &vision, const torch::Tensor &panorama, const torch::Tensor &sensors) {
        return torch::cat(
            {vision_encoder->forward(vision), panorama_encoder->forward(panorama),
             sensors_encoder->forward(sensors)},
            1);
    }

    LiquidActorOutput LiquidActor::act(
        const torch::Tensor &vision, const torch::Tensor &panorama, const torch::Tensor &sensors,
        const torch::Tensor &x_t) {
        const auto vision_encoded = vision_encoder->forward(vision);
        const auto encoded = torch::cat(
            {vision_encoded, panorama_encoder->forward(panorama),
             sensors_encoder->forward(sensors)},
            1);

        const auto [liquid_output, next_x] = liquid->forward_step(x_t, encoded);

        return {
            .mu = mu->forward(liquid_output),
            .sigma = sigma->forward(liquid_output),
            .discrete = discrete->forward(liquid_output),
            .next_x = next_x,
            .features = liquid_output,
            .vision_features = vision_encoded};
    }

    LiquidActorOutput LiquidActor::act_sequence(
        const torch::Tensor &vision, const torch::Tensor &panorama, const torch::Tensor &sensors,
        const torch::Tensor &opening_x, const torch::Tensor &episode_starts) {
        const auto batch_size = vision.size(0);
        const auto nb_steps = vision.size(1);

        // the encoders are step-wise: fold time into the row dimension
        const auto encoded =
            encode(vision.flatten(0, 1), panorama.flatten(0, 1), sensors.flatten(0, 1))
                .reshape({batch_size, nb_steps, -1});

        auto x = opening_x.select(1, 0);

        std::vector<torch::Tensor> outputs;
        outputs.reserve(nb_steps);

        for (auto t = 0; t < nb_steps; t++) {
            // an episode starting inside the sequence restarts from the state it was acted with
            x = torch::where(episode_starts.select(1, t).unsqueeze(-1), opening_x.select(1, t), x);

            auto [output, next_x] = liquid->forward_step(
                x, encoded.index({at::indexing::Slice(), t, at::indexing::Slice()}));

            x = next_x;
            outputs.push_back(output);
        }

        const auto output = torch::stack(outputs, 1);

        return {
            .mu = mu->forward(output),
            .sigma = sigma->forward(output),
            .discrete = discrete->forward(output),
            .next_x = x,
            .features = output,
            .vision_features = torch::Tensor()};
    }

    torch::Tensor LiquidActor::initial_state(const int batch_size) const {
        return liquid->get_first_x(batch_size);
    }

}// namespace arenai::agent
