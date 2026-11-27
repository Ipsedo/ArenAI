#include "./aim_mask.h"

#include <arenai_core/types.h>

#include "../networks_utils/init.h"

namespace arenai::agent {

    namespace {
        constexpr int SPATIAL_SIZE = 3;
        constexpr float MAX_LOGIT_SCALE = 4.f;

        int halved(const int size) { return (size - 1) / 2 + 1; }

        torch::Tensor cell_centres(const int size) {
            return (torch::arange(size, torch::kFloat) * 2.f + 1.f) / static_cast<float>(size)
                   - 1.f;
        }
    }// namespace

    std::tuple<int, int> aim_mask_grid(const int nb_blocks) {
        int rows = core::VISION_HEIGHT, columns = core::VISION_WIDTH;
        for (int i = 0; i < nb_blocks; i++) {
            rows = halved(rows);
            columns = halved(columns);
        }
        return {rows, columns};
    }

    AimMaskNetwork::AimMaskNetwork(
        const std::vector<std::tuple<int, int>> &channels, const std::vector<int> &group_norm_nums)
        : cnn(register_module("cnn", torch::nn::Sequential())),
          to_logits(register_module(
              "to_logits",
              torch::nn::Conv2d(torch::nn::Conv2dOptions(std::get<1>(channels.back()), 1, 1)))) {

        for (int i = 0; i < static_cast<int>(channels.size()); i++) {
            const auto &[c_i, c_o] = channels[i];

            cnn->push_back(torch::nn::Conv2d(
                torch::nn::Conv2dOptions(c_i, c_o, 3).stride(2).padding(1).bias(false)));
            cnn->push_back(
                torch::nn::GroupNorm(torch::nn::GroupNormOptions(group_norm_nums[i], c_o)));
            cnn->push_back(torch::nn::SiLU());
        }

        const auto [rows, columns] = aim_mask_grid(static_cast<int>(channels.size()));
        row_centres = register_buffer("row_centres", cell_centres(rows));
        column_centres = register_buffer("column_centres", cell_centres(columns));

        apply(init_hidden_weights);
    }

    AimMaskOutput AimMaskNetwork::forward(const torch::Tensor &vision) {
        TORCH_CHECK(vision.dtype() == torch::kUInt8, "Input must be UInt8");

        const auto logits =
            to_logits
                ->forward(cnn->forward(vision.to(torch::kFloat).mul_(2.0f / 255.0f).add_(-1.0f)))
                .squeeze(1);

        // [B, rows, columns] -> softmax over the cells
        const auto weights = torch::softmax(logits.flatten(1), 1).view_as(logits);

        return {
            .logits = logits,
            .spatial = torch::stack(
                {(weights.sum(1) * column_centres).sum(1), (weights.sum(2) * row_centres).sum(1),
                 torch::tanh(logits.flatten(1).amax(1) / MAX_LOGIT_SCALE)},
                1)};
    }

    int AimMaskNetwork::get_output_size() const { return SPATIAL_SIZE; }

    torch::Tensor aim_mask_loss(
        const torch::Tensor &logits, const torch::Tensor &labels, const torch::Tensor &weights) {
        return (torch::binary_cross_entropy_with_logits(logits, labels, {}, {}, at::Reduction::None)
                * weights)
                   .sum()
               / weights.sum().clamp_min(1.f);
    }

}// namespace arenai::agent
