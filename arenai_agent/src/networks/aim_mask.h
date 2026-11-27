#ifndef ARENAI_AIM_MASK_NETWORK_H
#define ARENAI_AIM_MASK_NETWORK_H

#include <tuple>
#include <vector>

#include <torch/torch.h>

namespace arenai::agent {

    struct AimMaskOutput {
        // [B, rows, columns]
        torch::Tensor logits;
        // [B, 3]: softmax-weighted x, y in [-1, 1], tanh(max logit / 4)
        torch::Tensor spatial;
    };

    // vision CNN supervised by the mask of the enemies in sight, read through its spatial softmax
    class AimMaskNetwork final : public torch::nn::Module {
    public:
        AimMaskNetwork(
            const std::vector<std::tuple<int, int>> &channels,
            const std::vector<int> &group_norm_nums);

        // [B, 3, H, W] uint8
        AimMaskOutput forward(const torch::Tensor &vision);

        // size of spatial
        int get_output_size() const;

    private:
        torch::nn::Sequential cnn{nullptr};
        torch::nn::Conv2d to_logits{nullptr};
        // [rows], [columns] cell centres in [-1, 1]
        torch::Tensor row_centres;
        torch::Tensor column_centres;
    };

    // grid of a vision after nb_blocks stride-2 blocks
    std::tuple<int, int> aim_mask_grid(int nb_blocks);

    // weighted mean BCE over the cells: sum(w * bce) / sum(w)
    torch::Tensor aim_mask_loss(
        const torch::Tensor &logits, const torch::Tensor &labels, const torch::Tensor &weights);

}// namespace arenai::agent

#endif//ARENAI_AIM_MASK_NETWORK_H
