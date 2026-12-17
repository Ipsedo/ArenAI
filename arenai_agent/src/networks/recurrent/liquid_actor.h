#ifndef ARENAI_LIQUID_ACTOR_H
#define ARENAI_LIQUID_ACTOR_H

#include <memory>

#include <torch/torch.h>

#include "../misc.h"
#include "../panorama_encoder.h"
#include "../vision.h"
#include "./liquid_cell.h"

namespace arenai::agent {

    struct LiquidActorOutput {
        torch::Tensor mu;
        torch::Tensor sigma;
        // independent Bernoulli probabilities, one per discrete action
        torch::Tensor discrete;
        // liquid state after the last processed step
        torch::Tensor next_x;
        torch::Tensor features;
        torch::Tensor vision_features;
    };

    class LiquidActor final : public torch::nn::Module {
    public:
        explicit LiquidActor(
            const int &nb_sensors, const int &nb_continuous_actions, const int &nb_discrete_actions,
            const int &hidden_size_sensors,
            const std::vector<std::tuple<int, int>> &vision_channels,
            const std::vector<int> &group_norm_nums,
            const std::vector<std::tuple<int, int>> &panorama_channels,
            const std::vector<int> &panorama_group_norm_nums, const int &panorama_output_channels,
            const int &neuron_number, const int &unfolding_steps, const float &delta_t,
            const float &initial_sigma, const std::vector<float> &initial_discrete_probas);

        // one env step: vision [B, C, H, W], panorama [B, C, PH, PW], sensors [B, S], x_t [B, neuron_number]
        LiquidActorOutput
        act(const torch::Tensor &vision, const torch::Tensor &panorama,
            const torch::Tensor &sensors, const torch::Tensor &x_t);

        // opening_x [B, T, neuron_number]: state each step opened with when acted; episode_starts [B, T]
        LiquidActorOutput act_sequence(
            const torch::Tensor &vision, const torch::Tensor &panorama,
            const torch::Tensor &sensors, const torch::Tensor &opening_x,
            const torch::Tensor &episode_starts);

        torch::Tensor initial_state(int batch_size) const;

    private:
        std::shared_ptr<ConvolutionNetwork> vision_encoder;
        std::shared_ptr<PanoramaEncoder> panorama_encoder;
        torch::nn::Sequential sensors_encoder;

        std::shared_ptr<LiquidCell> liquid;

        torch::nn::Linear mu;
        torch::nn::Sequential sigma;
        torch::nn::Sequential discrete;

        // [rows, features] recurrent input: encoded vision, panorama and sensors, concatenated
        torch::Tensor encode(
            const torch::Tensor &vision, const torch::Tensor &panorama,
            const torch::Tensor &sensors);
    };

}// namespace arenai::agent

#endif//ARENAI_LIQUID_ACTOR_H
