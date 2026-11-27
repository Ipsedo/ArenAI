#ifndef ARENAI_STATE_ENCODER_H
#define ARENAI_STATE_ENCODER_H

#include <memory>
#include <tuple>
#include <vector>

#include <torch/torch.h>

#include "./aim_mask.h"
#include "./panorama_mask.h"

namespace arenai::agent {

    struct StateEncoding {
        torch::Tensor encoding;
        // [N, rows, columns]
        torch::Tensor aim_mask_logits;
    };

    class StateEncoder final : public torch::nn::Module {
    public:
        StateEncoder(
            int nb_sensors, int hidden_size_sensors,
            const std::vector<std::tuple<int, int>> &vision_channels,
            const std::vector<int> &group_norm_nums,
            const std::shared_ptr<PanoramaMaskNetwork> &panorama_encoder);

        // encoding [N, vision output size + panorama output size + hidden_size_sensors]
        StateEncoding forward(
            const torch::Tensor &vision, const torch::Tensor &panorama,
            const torch::Tensor &sensors);

        int get_output_size() const;

    private:
        std::shared_ptr<AimMaskNetwork> vision_encoder;
        std::shared_ptr<PanoramaMaskNetwork> panorama_encoder;
        torch::nn::Sequential sensors_encoder;
        int output_size;
    };

}// namespace arenai::agent

#endif//ARENAI_STATE_ENCODER_H
