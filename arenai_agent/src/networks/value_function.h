#ifndef ARENAI_VALUE_FUNCTION_H
#define ARENAI_VALUE_FUNCTION_H

#include <torch/torch.h>

#include "./aim_mask.h"
#include "./panorama_mask.h"

namespace arenai::agent {
    struct ValueOutput {
        torch::Tensor value;
        // [B, rows, columns]
        torch::Tensor aim_mask_logits;
    };

    class ValueFunction final : public torch::nn::Module {
    public:
        ValueFunction(
            const int &nb_sensors, const int &hidden_size_sensors,
            const std::vector<int> &hidden_sizes,
            const std::vector<std::tuple<int, int>> &vision_channels,
            const std::vector<int> &group_norm_nums,
            const std::shared_ptr<PanoramaMaskNetwork> &panorama_encoder);
        ValueOutput value(
            const torch::Tensor &vision, const torch::Tensor &panorama,
            const torch::Tensor &sensors);

    private:
        std::shared_ptr<AimMaskNetwork> vision_encoder;
        std::shared_ptr<PanoramaMaskNetwork> panorama_encoder;
        torch::nn::Sequential sensors_encoder;
        torch::nn::Sequential head;
        torch::nn::Linear to_value;
    };
}// namespace arenai::agent

#endif//ARENAI_VALUE_FUNCTION_H
