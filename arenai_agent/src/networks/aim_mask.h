#ifndef ARENAI_AIM_MASK_NETWORK_H
#define ARENAI_AIM_MASK_NETWORK_H

#include <tuple>
#include <vector>

#include <torch/torch.h>

namespace arenai::agent {

    // vision CNN read through the spatial softmax of its 1x1 logits
    class AimMaskNetwork final : public torch::nn::Module {
    public:
        AimMaskNetwork(
            const std::vector<std::tuple<int, int>> &channels,
            const std::vector<int> &group_norm_nums);

        // [B, 3, H, W] uint8 -> [B, 3]: softmax-weighted x, y in [-1, 1], tanh(max logit / 4)
        torch::Tensor forward(const torch::Tensor &vision);

        // size of spatial
        int get_output_size() const;

    private:
        torch::nn::Sequential cnn{nullptr};
        torch::nn::Conv2d to_logits{nullptr};
        // [rows], [columns] cell centres in [-1, 1]
        torch::Tensor row_centres;
        torch::Tensor column_centres;
    };

}// namespace arenai::agent

#endif//ARENAI_AIM_MASK_NETWORK_H
