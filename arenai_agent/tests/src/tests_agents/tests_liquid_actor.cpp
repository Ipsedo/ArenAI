#include <gtest/gtest.h>
#include <networks/recurrent/liquid_actor.h>

#include <arenai_core/types.h>

using namespace arenai;
using namespace arenai::agent;

namespace {
    constexpr int NB_TANKS = 3;
    constexpr int NB_SENSORS = 5;
    constexpr int NEURON_NUMBER = 8;
    constexpr int NB_DRIVE_ACTIONS = 2;
    constexpr int NB_STEPS = 3;

    struct LiquidActorFixture {
        std::shared_ptr<PanoramaMaskNetwork> encoder = std::make_shared<PanoramaMaskNetwork>(
            std::vector<std::tuple<int, int>>{{3, 8}, {8, 16}, {16, 16}}, std::vector{2, 4, 4}, 4);
        LiquidActor actor{
            NB_SENSORS,
            4,
            2,
            8,
            std::vector<std::tuple<int, int>>{{3, 4}},
            std::vector{2},
            encoder,
            NEURON_NUMBER,
            2,
            0.1f,
            0.1f,
            std::vector(2, 0.2f)};
        torch::Tensor vision = torch::randint(
            255, {NB_TANKS, NB_STEPS, 3, core::VISION_HEIGHT, core::VISION_WIDTH}, torch::kUInt8);
        torch::Tensor panorama = torch::randint(
            255, {NB_TANKS, NB_STEPS, 3, core::PANORAMA_HEIGHT, core::PANORAMA_WIDTH},
            torch::kUInt8);
        torch::Tensor sensors = torch::randn({NB_TANKS, NB_STEPS, NB_SENSORS});

        // gradient of one output group, per parameter prefix
        bool reaches(const torch::Tensor &loss, const std::string &prefix) {
            actor.zero_grad();
            loss.backward();
            for (const auto &item: actor.named_parameters())
                if (item.key().rfind(prefix, 0) == 0 && item.value().grad().defined()
                    && item.value().grad().abs().sum().item<float>() > 0.f)
                    return true;
            return false;
        }

        LiquidActorOutput sequence() {
            return actor.act_sequence(vision, panorama, sensors, actor.initial_state(NB_TANKS));
        }
    };

    torch::Tensor drive_part(const LiquidActorOutput &out) {
        return out.mu.narrow(-1, 0, NB_DRIVE_ACTIONS).sum()
               + out.sigma.narrow(-1, 0, NB_DRIVE_ACTIONS).sum();
    }

    torch::Tensor aim_part(const LiquidActorOutput &out) {
        return out.mu.narrow(-1, NB_DRIVE_ACTIONS, 2).sum()
               + out.sigma.narrow(-1, NB_DRIVE_ACTIONS, 2).sum() + out.discrete.sum();
    }
}// namespace

TEST(LiquidActorTest, StateHoldsBothCells) {
    LiquidActorFixture fixture;

    ASSERT_EQ(
        fixture.actor.initial_state(NB_TANKS).sizes().vec(),
        (std::vector<int64_t>{NB_TANKS, 2 * NEURON_NUMBER}));
    ASSERT_EQ(
        fixture.sequence().next_x.sizes().vec(),
        (std::vector<int64_t>{NB_TANKS, 2 * NEURON_NUMBER}));
}

TEST(LiquidActorTest, DriveOutputsSendNoGradientToTheAimCell) {
    LiquidActorFixture fixture;

    ASSERT_FALSE(fixture.reaches(drive_part(fixture.sequence()), "liquid."));
    ASSERT_FALSE(fixture.reaches(drive_part(fixture.sequence()), "mu."));
    ASSERT_TRUE(fixture.reaches(drive_part(fixture.sequence()), "drive_liquid."));
    ASSERT_TRUE(fixture.reaches(drive_part(fixture.sequence()), "sensors_encoder."));
    ASSERT_TRUE(fixture.reaches(drive_part(fixture.sequence()), "vision_encoder."));
}

TEST(LiquidActorTest, AimOutputsSendNoGradientToTheDriveCell) {
    LiquidActorFixture fixture;

    ASSERT_FALSE(fixture.reaches(aim_part(fixture.sequence()), "drive_liquid."));
    ASSERT_FALSE(fixture.reaches(aim_part(fixture.sequence()), "drive_mu."));
    ASSERT_FALSE(fixture.reaches(aim_part(fixture.sequence()), "drive_sigma."));
    ASSERT_TRUE(fixture.reaches(aim_part(fixture.sequence()), "liquid."));
    ASSERT_TRUE(fixture.reaches(aim_part(fixture.sequence()), "sensors_encoder."));
    ASSERT_TRUE(fixture.reaches(aim_part(fixture.sequence()), "vision_encoder."));
}

TEST(LiquidActorTest, StepAndSequenceAgree) {
    LiquidActorFixture fixture;
    torch::NoGradGuard no_grad;

    const auto x_0 = fixture.actor.initial_state(NB_TANKS);
    const auto sequence =
        fixture.actor.act_sequence(fixture.vision, fixture.panorama, fixture.sensors, x_0);

    auto x = x_0;
    torch::Tensor mu;
    for (int t = 0; t < NB_STEPS; t++) {
        const auto step = fixture.actor.act(
            fixture.vision.select(1, t), fixture.panorama.select(1, t),
            fixture.sensors.select(1, t), x);
        x = step.next_x;
        mu = step.mu;
    }

    ASSERT_TRUE(torch::allclose(sequence.next_x, x, 1e-5, 1e-5));
    ASSERT_TRUE(torch::allclose(sequence.mu.select(1, NB_STEPS - 1), mu, 1e-5, 1e-5));
}
