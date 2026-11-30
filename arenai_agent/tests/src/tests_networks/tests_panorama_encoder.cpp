#include <filesystem>

#include <gtest/gtest.h>
#include <networks/panorama_encoder.h>
#include <networks_utils/torch_loader.h>
#include <networks_utils/torch_saver.h>

#include <arenai_core/types.h>

using namespace arenai;
using namespace arenai::agent;

namespace {
    // the default architecture: 4 stride-2 blocks, 4 channels folded per column
    std::shared_ptr<PanoramaEncoder> make_encoder() {
        return std::make_shared<PanoramaEncoder>(
            std::vector<std::tuple<int, int>>{{3, 16}, {16, 32}, {32, 64}, {64, 64}},
            std::vector{2, 4, 8, 8}, 4);
    }

    torch::Tensor random_panorama(const int batch_size) {
        return torch::randint(
            255, {batch_size, 3, core::PANORAMA_HEIGHT, core::PANORAMA_WIDTH}, torch::kUInt8);
    }
}// namespace

TEST(PanoramaEncoderTest, OutputIsFourChannelsPerBearingColumn) {
    const auto encoder = make_encoder();

    const auto output = encoder->forward(random_panorama(3));

    // four stride-2 blocks: one column every 16 pixels
    ASSERT_EQ(encoder->get_output_size(), 4 * core::PANORAMA_WIDTH / 16);
    ASSERT_EQ(output.sizes().vec(), (std::vector<int64_t>{3, encoder->get_output_size()}));
    ASSERT_TRUE(torch::all(torch::isfinite(output)).item<bool>());
}

TEST(PanoramaEncoderTest, GradientReachesTheFirstBlock) {
    const auto encoder = make_encoder();

    encoder->forward(random_panorama(2)).sum().backward();

    for (const auto &item: encoder->named_parameters()) {
        ASSERT_TRUE(item.value().grad().defined()) << item.key();
        ASSERT_GT(item.value().grad().abs().sum().item<float>(), 0.f) << item.key();
    }
}

TEST(PanoramaEncoderTest, NoParameterIsNamedAfterTheMask) {
    for (const auto &item: make_encoder()->named_parameters())
        for (const auto &mask_name: {"mask", "logits", "to_columns"})
            ASSERT_EQ(item.key().find(mask_name), std::string::npos) << item.key();
}

TEST(PanoramaEncoderTest, RejectsNonUint8Input) {
    const auto encoder = make_encoder();

    ASSERT_THROW(
        encoder->forward(torch::randn({1, 3, core::PANORAMA_HEIGHT, core::PANORAMA_WIDTH})),
        c10::Error);
}

TEST(PanoramaEncoderTest, TurningThePanoramaTurnsTheColumns) {
    const auto encoder = make_encoder();
    encoder->eval();

    const auto panorama = random_panorama(2);
    const int columns = core::PANORAMA_WIDTH / 16;

    torch::NoGradGuard no_grad;
    const auto output = encoder->forward(panorama).reshape({2, 4, columns});
    // 16 pixels = 1 output column: the wrap-around border must behave like any other column
    const auto turned = encoder->forward(panorama.roll(16, 3)).reshape({2, 4, columns});

    ASSERT_TRUE(torch::allclose(turned, output.roll(1, 2), 1e-4, 1e-5));
}

TEST(PanoramaEncoderTest, SavedThenLoadedGivesIdenticalOutputs) {
    const auto encoder = make_encoder();
    encoder->eval();

    const auto folder = std::filesystem::temp_directory_path() / "arenai_panorama_encoder";
    std::filesystem::create_directories(folder);
    save_torch(folder, encoder, "encoder.pt");

    const auto loaded = make_encoder();
    load_torch(folder, loaded, "encoder.pt");
    loaded->eval();
    std::filesystem::remove_all(folder);

    const auto panorama = random_panorama(2);
    torch::NoGradGuard no_grad;
    ASSERT_TRUE(torch::equal(encoder->forward(panorama), loaded->forward(panorama)));
}
