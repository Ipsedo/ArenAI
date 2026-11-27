#include "./state_encoder.h"

#include "../networks_utils/init.h"

using namespace arenai;
using namespace arenai::agent;

namespace arenai::agent {

    StateEncoder::StateEncoder(
        const int nb_sensors, const int hidden_size_sensors,
        const std::vector<std::tuple<int, int>> &vision_channels,
        const std::vector<int> &group_norm_nums,
        const std::shared_ptr<PanoramaMaskNetwork> &panorama_encoder)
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
          output_size(
              vision_encoder->get_output_size() + panorama_encoder->get_output_size()
              + hidden_size_sensors) {
        sensors_encoder->apply(init_hidden_weights);
    }

    StateEncoding StateEncoder::forward(
        const torch::Tensor &vision, const torch::Tensor &panorama, const torch::Tensor &sensors) {
        const auto [aim_mask_logits, spatial] = vision_encoder->forward(vision);

        return {
            .encoding = torch::cat(
                {spatial, panorama_encoder->forward(panorama), sensors_encoder->forward(sensors)},
                1),
            .aim_mask_logits = aim_mask_logits};
    }

    int StateEncoder::get_output_size() const { return output_size; }

}// namespace arenai::agent
