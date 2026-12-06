#include "./panorama_encoder.h"

#include <arenai_core/types.h>

#include "../networks_utils/init.h"

namespace arenai::agent {

    namespace F = torch::nn::functional;

    PanoramaEncoder::PanoramaEncoder(
        const std::vector<std::tuple<int, int>> &channels, const std::vector<int> &group_norm_nums,
        const int output_channels)
        : convolutions(register_module("convolutions", torch::nn::ModuleList())),
          norms(register_module("norms", torch::nn::ModuleList())) {

        int rows = core::PANORAMA_HEIGHT, columns = core::PANORAMA_WIDTH;

        for (int i = 0; i < static_cast<int>(channels.size()); i++) {
            const auto &[c_i, c_o] = channels[i];

            // the padding is applied by hand in forward: circular in width, zero in height
            convolutions->push_back(
                torch::nn::Conv2d(torch::nn::Conv2dOptions(c_i, c_o, 3).stride(2).bias(false)));
            norms->push_back(
                torch::nn::GroupNorm(torch::nn::GroupNormOptions(group_norm_nums[i], c_o)));

            rows = (rows - 1) / 2 + 1;
            columns = (columns - 1) / 2 + 1;
        }

        fold = register_module(
            "fold", torch::nn::Conv2d(
                        torch::nn::Conv2dOptions(
                            std::get<1>(channels.back()), output_channels, {rows, 1})));

        output_size = output_channels * columns;

        apply(init_hidden_weights);
    }

    torch::Tensor PanoramaEncoder::forward(const torch::Tensor &panorama) {
        TORCH_CHECK(panorama.dtype() == torch::kUInt8, "Input must be UInt8");

        auto out = panorama.to(torch::kFloat).mul_(2.0f / 255.0f).add_(-1.0f);

        for (size_t i = 0; i < convolutions->size(); i++) {
            out = F::pad(out, F::PadFuncOptions({1, 1, 0, 0}).mode(torch::kCircular));
            out = F::pad(out, F::PadFuncOptions({0, 0, 1, 1}));
            out = convolutions[i]->as<torch::nn::Conv2d>()->forward(out);
            out = torch::silu(norms[i]->as<torch::nn::GroupNorm>()->forward(out));
        }

        // [B, output_channels, 1, columns] -> [B, output_channels * columns]
        return torch::silu(fold->forward(out)).flatten(1);
    }

    int PanoramaEncoder::get_output_size() const { return output_size; }

}// namespace arenai::agent
