#include <cmath>

#include <agents/torch_types.h>

#include <arenai_agent_tests/tests_utils/tests_torch_types.h>
#include <arenai_model/constants.h>

using namespace arenai;
using namespace arenai::core;
using namespace arenai::agent;

TEST_F(TorchTypesTest, SingleActionMapping) {
    const auto continuous = torch::tensor({{0.1f, -0.2f, 0.3f, -0.4f}});
    const auto discrete = torch::tensor({{1.f, 0.f}});

    const auto actions = TorchAction{continuous, discrete}.to_actions();

    ASSERT_EQ(actions.size(), 1);
    ASSERT_FLOAT_EQ(actions[0].left_joystick.x, 0.1f);
    ASSERT_FLOAT_EQ(actions[0].left_joystick.y, -0.2f);
    ASSERT_FLOAT_EQ(actions[0].right_joystick.x, 0.027f);
    ASSERT_FLOAT_EQ(actions[0].right_joystick.y, -0.064f);
    ASSERT_TRUE(actions[0].fire_button.pressed);
    ASSERT_FALSE(actions[0].zoom_button.pressed);
}

TEST_F(TorchTypesTest, AimAxesCubicResponse) {
    const std::vector<float> values{-1.f, -0.5f, 0.f, 0.26f, 0.5f, 1.f};

    for (const float a: values) {
        const auto continuous = torch::tensor({{a, a, a, a}});
        const auto discrete = torch::tensor({{1.f, 0.f}});

        const auto actions = TorchAction{continuous, discrete}.to_actions();

        ASSERT_FLOAT_EQ(actions[0].right_joystick.x, a * a * a);
        ASSERT_FLOAT_EQ(actions[0].right_joystick.y, a * a * a);
        ASSERT_FLOAT_EQ(actions[0].left_joystick.x, a);
        ASSERT_FLOAT_EQ(actions[0].left_joystick.y, a);
        ASSERT_TRUE(actions[0].fire_button.pressed);
        ASSERT_FALSE(actions[0].zoom_button.pressed);
    }
}

TEST_F(TorchTypesTest, AimNoiseAttenuated) {
    constexpr float sigma = 0.05f;
    const auto continuous = torch::tensor({{0.f, 0.f, sigma, -sigma}});
    const auto discrete = torch::zeros({1, 2});

    const auto actions = TorchAction{continuous, discrete}.to_actions();

    ASSERT_NEAR(actions[0].right_joystick.x, 0.000125f, 1e-9f);
    ASSERT_NEAR(actions[0].right_joystick.y, -0.000125f, 1e-9f);
}

TEST_F(TorchTypesTest, IndependentFireAndZoom) {
    const auto continuous = torch::zeros({1, model::ENEMY_NB_CONTINUOUS_ACTION});
    const auto discrete = torch::tensor({{0.f, 1.f}});

    const auto actions = TorchAction{continuous, discrete}.to_actions();

    ASSERT_FALSE(actions[0].fire_button.pressed);
    ASSERT_TRUE(actions[0].zoom_button.pressed);
}

TEST_F(TorchTypesTest, BothActionsEngagedTogether) {
    const auto continuous = torch::zeros({1, model::ENEMY_NB_CONTINUOUS_ACTION});
    const auto discrete = torch::tensor({{1.f, 1.f}});

    const auto actions = TorchAction{continuous, discrete}.to_actions();

    ASSERT_TRUE(actions[0].fire_button.pressed);
    ASSERT_TRUE(actions[0].zoom_button.pressed);
}

TEST_F(TorchTypesTest, SingleStateToTensor) {
    constexpr int H = core::VISION_HEIGHT, W = core::VISION_WIDTH;

    State state{.remaining_shells_ratio = 0.5f, .cooldown_ratio = 0.25f, .can_fire = true};
    state.vision.pixels.resize(3 * H * W, 128);
    state.panorama.pixels.resize(3 * core::PANORAMA_HEIGHT * core::PANORAMA_WIDTH, 0);
    state.proprioception.resize(model::ENEMY_PROPRIOCEPTION_SIZE, 1.0f);

    const TorchState torch_state({state});
    const auto vision = torch_state.get_vision()[0];
    const auto proprioception = torch_state.get_state()[0];

    ASSERT_EQ(vision.dim(), 3);
    ASSERT_EQ(vision.size(0), 3);
    ASSERT_EQ(vision.size(1), H);
    ASSERT_EQ(vision.size(2), W);
    ASSERT_EQ(vision.dtype(), torch::kUInt8);

    ASSERT_EQ(proprioception.dim(), 1);
    ASSERT_EQ(proprioception.size(0), model::ENEMY_STATE_VECTOR_SIZE);
    ASSERT_EQ(proprioception.dtype(), torch::kFloat);
}

TEST_F(TorchTypesTest, StateVisionPixelsPreserved) {
    constexpr int H = core::VISION_HEIGHT, W = core::VISION_WIDTH;

    State state{.remaining_shells_ratio = 0.5f, .cooldown_ratio = 0.25f, .can_fire = true};
    // channel c holds 10 * (c + 1) + (index in the plane) % 7
    state.vision.pixels.resize(3 * H * W);
    state.panorama.pixels.resize(3 * core::PANORAMA_HEIGHT * core::PANORAMA_WIDTH, 0);
    for (int c = 0; c < 3; c++)
        for (int i = 0; i < H * W; i++)
            state.vision.pixels[c * H * W + i] = static_cast<uint8_t>(10 * (c + 1) + i % 7);
    state.proprioception.resize(model::ENEMY_PROPRIOCEPTION_SIZE, 0.0f);

    const TorchState torch_state({state});
    const auto vision = torch_state.get_vision()[0];
    const auto proprioception = torch_state.get_state()[0];

    auto acc = vision.accessor<uint8_t, 3>();
    ASSERT_EQ(acc[0][0][0], 10);
    ASSERT_EQ(acc[0][0][1], 11);
    ASSERT_EQ(acc[0][1][0], 10 + W % 7);
    ASSERT_EQ(acc[1][0][0], 20);
    ASSERT_EQ(acc[2][H - 1][W - 1], 30 + (H * W - 1) % 7);
}

TEST_F(TorchTypesTest, StateProprioceptionPreserved) {
    constexpr int H = core::VISION_HEIGHT, W = core::VISION_WIDTH;

    State state{.remaining_shells_ratio = 0.5f, .cooldown_ratio = 0.25f, .can_fire = true};
    state.vision.pixels.resize(3 * H * W, 0);
    state.panorama.pixels.resize(3 * core::PANORAMA_HEIGHT * core::PANORAMA_WIDTH, 0);
    state.proprioception.resize(model::ENEMY_PROPRIOCEPTION_SIZE);
    for (int i = 0; i < model::ENEMY_PROPRIOCEPTION_SIZE; ++i)
        state.proprioception[i] = static_cast<float>(i) * 0.1f;

    const TorchState torch_state({state});
    const auto vision = torch_state.get_vision()[0];
    const auto proprioception = torch_state.get_state()[0];

    auto acc = proprioception.accessor<float, 1>();
    for (int i = 0; i < model::ENEMY_PROPRIOCEPTION_SIZE; ++i)
        ASSERT_FLOAT_EQ(acc[i], static_cast<float>(i) * 0.1f);

    // the two ratios close the state vector, in that order
    ASSERT_FLOAT_EQ(acc[model::ENEMY_PROPRIOCEPTION_SIZE], 0.5f);
    ASSERT_FLOAT_EQ(acc[model::ENEMY_PROPRIOCEPTION_SIZE + 1], 0.25f);
}

TEST_F(TorchTypesTest, RatiosReadBackFromTheStateVector) {
    constexpr int H = core::VISION_HEIGHT, W = core::VISION_WIDTH;

    std::vector<State> states(3);
    for (int i = 0; i < 3; ++i) {
        states[i].vision.pixels.resize(3 * H * W, 0);
        states[i].panorama.pixels.resize(3 * core::PANORAMA_HEIGHT * core::PANORAMA_WIDTH, 0);
        states[i].proprioception.resize(model::ENEMY_PROPRIOCEPTION_SIZE, 0.0f);
        states[i].remaining_shells_ratio = static_cast<float>(i) * 0.1f;
        states[i].cooldown_ratio = 1.f - static_cast<float>(i) * 0.1f;
    }

    const TorchState torch_state(states);

    const auto shells = torch_state.get_remaining_shells_ratio();
    const auto cooldown = torch_state.get_cooldown_ratio();
    ASSERT_EQ(shells.size(), 3);
    ASSERT_EQ(cooldown.size(), 3);
    for (int i = 0; i < 3; ++i) {
        ASSERT_FLOAT_EQ(shells[i], static_cast<float>(i) * 0.1f);
        ASSERT_FLOAT_EQ(cooldown[i], 1.f - static_cast<float>(i) * 0.1f);
    }

    // a tensor-built state (stacked rollout, replay sample) reads the same columns
    const TorchState rebuilt(
        torch_state.get_vision(), torch_state.get_panorama(), torch_state.get_state(),
        torch_state.get_fire_mask());
    ASSERT_EQ(rebuilt.get_remaining_shells_ratio(), shells);
    ASSERT_EQ(rebuilt.get_cooldown_ratio(), cooldown);
}

TEST_F(TorchTypesTest, RejectsAProprioceptionOfTheWrongSize) {
    constexpr int H = core::VISION_HEIGHT, W = core::VISION_WIDTH;

    State state{.can_fire = true};
    state.vision.pixels.resize(3 * H * W, 0);
    state.panorama.pixels.resize(3 * core::PANORAMA_HEIGHT * core::PANORAMA_WIDTH, 0);
    state.proprioception.resize(model::ENEMY_PROPRIOCEPTION_SIZE + 1, 0.0f);

    ASSERT_THROW(TorchState({state}), c10::Error);
}

TEST_P(TensorToActionsParamTest, BatchSizePreserved) {
    const auto batch = GetParam();

    const auto continuous = torch::randn({batch, model::ENEMY_NB_CONTINUOUS_ACTION});
    const auto discrete = torch::rand({batch, 2});

    const auto actions = TorchAction{continuous, discrete}.to_actions();

    ASSERT_EQ(static_cast<int>(actions.size()), batch);
}

TEST_P(TensorToActionsParamTest, ContinuousValuesMatchTensor) {
    const auto batch = GetParam();

    const auto continuous = torch::randn({batch, model::ENEMY_NB_CONTINUOUS_ACTION});
    const auto discrete = torch::rand({batch, 2});

    const auto actions = TorchAction{continuous, discrete}.to_actions();

    auto acc = continuous.accessor<float, 2>();
    for (int i = 0; i < batch; ++i) {
        ASSERT_FLOAT_EQ(actions[i].left_joystick.x, acc[i][0]);
        ASSERT_FLOAT_EQ(actions[i].left_joystick.y, acc[i][1]);
        ASSERT_FLOAT_EQ(actions[i].right_joystick.x, std::pow(acc[i][2], 3.f));
        ASSERT_FLOAT_EQ(actions[i].right_joystick.y, std::pow(acc[i][3], 3.f));
    }
}

TEST_P(TensorToActionsParamTest, DiscreteButtonsConsistent) {
    const auto batch = GetParam();

    const auto discrete = torch::rand({batch, 2});
    const auto continuous = torch::zeros({batch, model::ENEMY_NB_CONTINUOUS_ACTION});

    const auto actions = TorchAction{continuous, discrete}.to_actions();

    auto acc = discrete.accessor<float, 2>();
    for (int i = 0; i < batch; ++i) {
        ASSERT_EQ(actions[i].fire_button.pressed, acc[i][0] > 0.5f);
        ASSERT_EQ(actions[i].zoom_button.pressed, acc[i][1] > 0.5f);
    }
}

TEST_P(TensorToActionsParamTest, WorksWithGPUTensor) {
    const auto batch = GetParam();

    auto continuous = torch::randn({batch, model::ENEMY_NB_CONTINUOUS_ACTION});
    auto discrete = torch::rand({batch, 2});

    if (torch::cuda::is_available()) {
        continuous = continuous.cuda();
        discrete = discrete.cuda();
    }

    const auto actions = TorchAction{continuous, discrete}.to_actions();

    ASSERT_EQ(static_cast<int>(actions.size()), batch);
}

INSTANTIATE_TEST_SUITE_P(TorchTypes, TensorToActionsParamTest, testing::Values(1, 2, 4, 8, 16, 32));

TEST_P(StatesToTensorParamTest, OutputShapeCorrect) {
    const auto batch = GetParam();
    constexpr int height = core::VISION_HEIGHT, width = core::VISION_WIDTH;

    std::vector<State> states(batch);
    for (auto &[vision, panorama, proprioception, shells_ratio, cooldown_ratio, can_fire]: states) {
        vision.pixels.resize(3 * height * width, 0);
        panorama.pixels.resize(3 * core::PANORAMA_HEIGHT * core::PANORAMA_WIDTH, 0);
        proprioception.resize(model::ENEMY_PROPRIOCEPTION_SIZE, 0.0f);
    }

    const TorchState torch_state(states);
    const auto &vision = torch_state.get_vision();
    const auto &proprioception = torch_state.get_state();

    ASSERT_EQ(vision.size(0), batch);
    ASSERT_EQ(vision.size(1), 3);
    ASSERT_EQ(vision.size(2), height);
    ASSERT_EQ(vision.size(3), width);
    ASSERT_EQ(vision.dtype(), torch::kUInt8);

    ASSERT_EQ(proprioception.size(0), batch);
    ASSERT_EQ(proprioception.size(1), model::ENEMY_STATE_VECTOR_SIZE);
    ASSERT_EQ(proprioception.dtype(), torch::kFloat);
}

TEST_P(StatesToTensorParamTest, NoGradient) {
    const auto batch = GetParam();
    constexpr int height = core::VISION_HEIGHT, width = core::VISION_WIDTH;

    std::vector<State> states(batch);
    for (auto &[vision, panorama, proprioception, shells_ratio, cooldown_ratio, can_fire]: states) {
        vision.pixels.resize(3 * height * width, 0);
        panorama.pixels.resize(3 * core::PANORAMA_HEIGHT * core::PANORAMA_WIDTH, 0);
        proprioception.resize(model::ENEMY_PROPRIOCEPTION_SIZE, 0.0f);
    }

    const TorchState torch_state(states);
    const auto &vision = torch_state.get_vision();
    const auto &proprioception = torch_state.get_state();

    ASSERT_FALSE(vision.requires_grad());
    ASSERT_FALSE(proprioception.requires_grad());
}

TEST_P(StatesToTensorParamTest, PixelDataPreserved) {
    const auto batch = GetParam();
    constexpr int height = core::VISION_HEIGHT, width = core::VISION_WIDTH;

    std::vector<State> states(batch);
    for (int b = 0; b < batch; ++b) {
        states[b].vision.pixels.resize(3 * height * width);
        states[b].panorama.pixels.resize(3 * core::PANORAMA_HEIGHT * core::PANORAMA_WIDTH, 0);
        for (int i = 0; i < 3 * height * width; ++i)
            states[b].vision.pixels[i] = static_cast<uint8_t>((b + i) % 256);
        states[b].proprioception.resize(model::ENEMY_PROPRIOCEPTION_SIZE, 0.0f);
    }

    const TorchState torch_state(states);
    const auto &vision = torch_state.get_vision();
    const auto &proprioception = torch_state.get_state();

    auto acc = vision.accessor<uint8_t, 4>();
    for (int b = 0; b < batch; ++b) {
        int idx = 0;
        for (int c = 0; c < 3; ++c)
            for (int h = 0; h < height; ++h)
                for (int w = 0; w < width; ++w, ++idx)
                    ASSERT_EQ(acc[b][c][h][w], static_cast<uint8_t>((b + idx) % 256));
    }
}

INSTANTIATE_TEST_SUITE_P(TorchTypes, StatesToTensorParamTest, testing::Values(1, 2, 4, 8));

TEST_F(TorchTypesTest, FireMaskFollowsCanFire) {
    constexpr int H = core::VISION_HEIGHT, W = core::VISION_WIDTH;

    std::vector<State> states(2);
    for (auto &state: states) {
        state.vision.pixels.resize(3 * H * W, 0);
        state.panorama.pixels.resize(3 * core::PANORAMA_HEIGHT * core::PANORAMA_WIDTH, 0);
        state.proprioception.resize(model::ENEMY_PROPRIOCEPTION_SIZE, 0.0f);
    }
    states[0].can_fire = true;
    states[1].can_fire = false;

    const auto fire_mask = TorchState(states).get_fire_mask();

    ASSERT_EQ(fire_mask.sizes().vec(), (std::vector<int64_t>{2, 1}));
    ASSERT_EQ(fire_mask.dtype(), torch::kFloat);
    ASSERT_FLOAT_EQ(fire_mask[0][0].item<float>(), 1.f);
    ASSERT_FLOAT_EQ(fire_mask[1][0].item<float>(), 0.f);
}

TEST_F(TorchTypesTest, DiscreteActionMaskMasksFireOnly) {
    const auto mask = TorchState::discrete_action_mask(torch::tensor({{1.f}, {0.f}}), 2);

    ASSERT_TRUE(torch::equal(mask, torch::tensor({{1.f, 1.f}, {0.f, 1.f}})));
}
