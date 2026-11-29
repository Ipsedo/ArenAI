#ifndef ARENAI_LIQUID_ACTOR_H
#define ARENAI_LIQUID_ACTOR_H

#include <memory>

#include <torch/torch.h>

#include "../aim_mask.h"
#include "../misc.h"
#include "../panorama_mask.h"
#include "./liquid_cell.h"

namespace arenai::agent {

    struct LiquidActorOutput {
        torch::Tensor mu;
        torch::Tensor sigma;
        // independent Bernoulli probabilities, one per discrete action
        torch::Tensor discrete;
        // liquid states (aim, drive) after the last processed step
        torch::Tensor next_x;
        // aim cell output
        torch::Tensor features;
        // spatial softmax of the mask, what the cell reads of the vision
        torch::Tensor vision_features;
        // [B, (T,) rows, columns]
        torch::Tensor aim_mask_logits;
    };

    class LiquidActor final : public torch::nn::Module {
    public:
        explicit LiquidActor(
            const int &nb_sensors, const int &nb_continuous_actions, const int &nb_discrete_actions,
            const int &hidden_size_sensors,
            const std::vector<std::tuple<int, int>> &vision_channels,
            const std::vector<int> &group_norm_nums,
            const std::shared_ptr<PanoramaMaskNetwork> &panorama_encoder, const int &neuron_number,
            const int &unfolding_steps, const float &delta_t, const float &initial_sigma,
            const std::vector<float> &initial_discrete_probas);

        // one env step: vision [B, C, H, W], panorama [B, C, PH, PW], sensors [B, S], x_t [B, 2 * neuron_number]
        LiquidActorOutput
        act(const torch::Tensor &vision, const torch::Tensor &panorama,
            const torch::Tensor &sensors, const torch::Tensor &x_t);

        LiquidActorOutput act_sequence(
            const torch::Tensor &vision, const torch::Tensor &panorama,
            const torch::Tensor &sensors, const torch::Tensor &x_t);

        torch::Tensor initial_state(int batch_size) const;

    private:
        std::shared_ptr<AimMaskNetwork> vision_encoder;
        std::shared_ptr<PanoramaMaskNetwork> panorama_encoder;
        torch::nn::Sequential sensors_encoder;

        // aim cell: canon, fire, zoom; drive cell: dir_x, dir_y
        std::shared_ptr<LiquidCell> liquid;
        std::shared_ptr<LiquidCell> drive_liquid;

        torch::nn::Linear mu;
        torch::nn::Sequential sigma;
        torch::nn::Sequential discrete;
        torch::nn::Linear drive_mu;
        torch::nn::Sequential drive_sigma;

        // [rows, features] recurrent input: spatial softmax, panorama and sensors; mask logits
        std::tuple<torch::Tensor, AimMaskOutput> encode(
            const torch::Tensor &vision, const torch::Tensor &panorama,
            const torch::Tensor &sensors);

        // (mu, sigma, discrete) of the aim and drive cell outputs [.., neuron_number]
        std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
        heads(const torch::Tensor &aim, const torch::Tensor &drive);
    };

}// namespace arenai::agent

#endif//ARENAI_LIQUID_ACTOR_H
