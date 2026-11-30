#include <gtest/gtest.h>
#include <networks/aim_mask.h>

#include <arenai_core/types.h>

using namespace arenai;
using namespace arenai::agent;

namespace {
    AimMaskNetwork make_network() {
        return AimMaskNetwork({{3, 8}, {8, 8}, {8, 16}, {16, 16}}, {2, 2, 4, 4});
    }

    torch::Tensor random_vision(const int batch) {
        return torch::randint(
            255, {batch, 3, core::VISION_HEIGHT, core::VISION_WIDTH},
            torch::TensorOptions().dtype(torch::kUInt8));
    }
}// namespace

TEST(AimMaskNetworkTest, OutputShapes) {
    auto network = make_network();
    const auto spatial = network.forward(random_vision(3));

    ASSERT_EQ(spatial.sizes().vec(), (std::vector<int64_t>{3, network.get_output_size()}));
    ASSERT_TRUE(torch::all(spatial.abs() <= 1.f).item<bool>());
}

TEST(AimMaskNetworkTest, RejectsFloatInput) {
    auto network = make_network();
    ASSERT_THROW(
        network.forward(torch::zeros({1, 3, core::VISION_HEIGHT, core::VISION_WIDTH})), c10::Error);
}

TEST(AimMaskNetworkTest, FlatLogitsCentreTheSpatialSoftmax) {
    auto network = make_network();
    torch::NoGradGuard no_grad;

    // zero head: every logit is 0
    for (auto &parameter: network.named_parameters())
        if (parameter.key().find("to_logits") != std::string::npos) parameter.value().zero_();

    const auto spatial = network.forward(random_vision(1));

    ASSERT_NEAR(spatial[0][0].item<float>(), 0.f, 1e-5f);
    ASSERT_NEAR(spatial[0][1].item<float>(), 0.f, 1e-5f);
    ASSERT_NEAR(spatial[0][2].item<float>(), 0.f, 1e-5f);
}

TEST(AimMaskNetworkTest, GradientReachesTheBlocksFromTheSpatialSoftmax) {
    auto network = make_network();
    network.forward(random_vision(2)).sum().backward();

    for (const auto &parameter: network.parameters()) ASSERT_TRUE(parameter.grad().defined());
}
