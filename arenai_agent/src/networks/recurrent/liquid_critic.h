#ifndef ARENAI_LIQUID_CRITIC_H
#define ARENAI_LIQUID_CRITIC_H

#include <memory>

#include <torch/torch.h>

#include "../aim_mask.h"
#include "../panorama_mask.h"
#include "./liquid_cell.h"

namespace arenai::agent {

    struct LiquidCriticOutput {
        torch::Tensor value;
        // [B, (T,) rows, columns]
        torch::Tensor aim_mask_logits;
        // liquid state after the last processed step
        torch::Tensor next_x;
    };

    // same encoders as the liquid actor, ending on a state-value head
    class LiquidCritic final : public torch::nn::Module {
    public:
        explicit LiquidCritic(
            const int &nb_sensors, const int &hidden_size_sensors,
            const std::vector<std::tuple<int, int>> &vision_channels,
            const std::vector<int> &group_norm_nums,
            const std::shared_ptr<PanoramaMaskNetwork> &panorama_encoder, const int &neuron_number,
            const int &unfolding_steps, const float &delta_t);

        // one env step: vision [B, C, H, W], sensors [B, S], x_t [B, neuron_number]
        LiquidCriticOutput value(
            const torch::Tensor &vision, const torch::Tensor &panorama,
            const torch::Tensor &sensors, const torch::Tensor &x_t);

        LiquidCriticOutput value_sequence(
            const torch::Tensor &vision, const torch::Tensor &panorama,
            const torch::Tensor &sensors, const torch::Tensor &x_t);

        torch::Tensor initial_state(int batch_size) const;

    private:
        std::shared_ptr<AimMaskNetwork> vision_encoder;
        std::shared_ptr<PanoramaMaskNetwork> panorama_encoder;
        torch::nn::Sequential sensors_encoder;

        std::shared_ptr<LiquidCell> liquid;

        torch::nn::Linear to_value;

        // [rows, features] recurrent input: spatial softmax, panorama and sensors; mask logits
        std::tuple<torch::Tensor, torch::Tensor> encode(
            const torch::Tensor &vision, const torch::Tensor &panorama,
            const torch::Tensor &sensors);
    };

}// namespace arenai::agent

#endif//ARENAI_LIQUID_CRITIC_H
