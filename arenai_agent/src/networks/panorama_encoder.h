#ifndef ARENAI_PANORAMA_ENCODER_H
#define ARENAI_PANORAMA_ENCODER_H

#include <tuple>
#include <vector>

#include <torch/torch.h>

namespace arenai::agent {

    // circular convolutions over the full-turn panorama, its rows folded into each bearing column
    class PanoramaEncoder final : public torch::nn::Module {
    public:
        PanoramaEncoder(
            const std::vector<std::tuple<int, int>> &channels,
            const std::vector<int> &group_norm_nums, int output_channels);

        // [B, 3, PANORAMA_HEIGHT, PANORAMA_WIDTH] uint8 -> [B, output_channels * columns]
        torch::Tensor forward(const torch::Tensor &panorama);

        int get_output_size() const;

    private:
        torch::nn::ModuleList convolutions;
        torch::nn::ModuleList norms;
        torch::nn::Conv2d fold{nullptr};
        int output_size;
    };

}// namespace arenai::agent

#endif//ARENAI_PANORAMA_ENCODER_H
