#include <cmath>
#include <vector>

#include <agents/heading_lead.h>

#include <arenai_agent_tests/tests_utils/tests_heading_lead.h>
#include <arenai_model/constants.h>

using namespace arenai;
using namespace arenai::agent;

namespace {
    // 18 deg of turret yaw at full joystick per decision
    constexpr float DECISION_SECONDS = 0.1f;

    TorchAction
    action_of(const std::vector<float> &continuous, const std::vector<float> &discrete) {
        return {
            torch::tensor(continuous).reshape({1, -1}), torch::tensor(discrete).reshape({1, -1})};
    }

    // (dir_x, dir_y, canon_x r, canon_y, heading jump o), no button
    TorchAction aim(const float r, const float o) {
        return action_of({0.f, 0.f, r, 0.f, o}, {0.f, 0.f});
    }

    float turret_joystick(HeadingLead &lead, const float r, const float o) {
        return lead.actuate(aim(r, o))[0].right_joystick.x;
    }
}// namespace

TEST_F(HeadingLeadTest, SingleActionMapping) {
    HeadingLead lead(1, DECISION_SECONDS);

    const auto actions = lead.actuate(action_of({0.1f, -0.2f, 0.3f, -0.4f, 0.f}, {1.f, 0.f}));

    ASSERT_EQ(actions.size(), 1);
    ASSERT_FLOAT_EQ(actions[0].left_joystick.x, 0.1f);
    ASSERT_FLOAT_EQ(actions[0].left_joystick.y, -0.2f);
    ASSERT_FLOAT_EQ(actions[0].right_joystick.x, 0.027f);
    ASSERT_FLOAT_EQ(actions[0].right_joystick.y, -0.064f);
    ASSERT_TRUE(actions[0].fire_button.pressed);
    ASSERT_FALSE(actions[0].zoom_button.pressed);
}

TEST_F(HeadingLeadTest, AimAxesCubicResponse) {
    HeadingLead lead(1, DECISION_SECONDS);

    for (const float a: {-1.f, -0.5f, 0.f, 0.26f, 0.5f, 1.f}) {
        const auto actions = lead.actuate(action_of({a, a, a, a, 0.f}, {1.f, 0.f}));

        ASSERT_FLOAT_EQ(actions[0].right_joystick.x, a * a * a);
        ASSERT_FLOAT_EQ(actions[0].right_joystick.y, a * a * a);
        ASSERT_FLOAT_EQ(actions[0].left_joystick.x, a);
        ASSERT_FLOAT_EQ(actions[0].left_joystick.y, a);
    }
}

TEST_F(HeadingLeadTest, IndependentFireAndZoom) {
    HeadingLead lead(1, DECISION_SECONDS);

    const auto zoom = lead.actuate(action_of({0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 1.f}));
    ASSERT_FALSE(zoom[0].fire_button.pressed);
    ASSERT_TRUE(zoom[0].zoom_button.pressed);

    const auto both = lead.actuate(action_of({0.f, 0.f, 0.f, 0.f, 0.f}, {1.f, 1.f}));
    ASSERT_TRUE(both[0].fire_button.pressed);
    ASSERT_TRUE(both[0].zoom_button.pressed);
}

TEST_F(HeadingLeadTest, CubicJumpResponse) {
    HeadingLead lead(1, DECISION_SECONDS);

    // o = 0.5: 180 deg * 0.125 = 22.5 deg, one decision of 18 deg then 4.5 deg
    ASSERT_FLOAT_EQ(turret_joystick(lead, 0.f, 0.5f), 1.f);
    ASSERT_NEAR(turret_joystick(lead, 0.f, 0.f), 0.25f, 1e-5f);
    ASSERT_NEAR(turret_joystick(lead, 0.f, 0.f), 0.f, 1e-5f);
}

TEST_F(HeadingLeadTest, FullJumpStillHalfTurns) {
    for (const float o: {-1.f, 1.f}) {
        HeadingLead lead(1, DECISION_SECONDS);

        // 180 deg: 10 decisions of 18 deg
        for (int decision = 0; decision < 10; decision++)
            ASSERT_NEAR(std::abs(turret_joystick(lead, 0.f, decision == 0 ? o : 0.f)), 1.f, 1e-5f);
        ASSERT_NEAR(turret_joystick(lead, 0.f, 0.f), 0.f, 1e-4f);
    }
}

TEST_F(HeadingLeadTest, QuarterTurnJumpRunsFiveDecisionsAtFullRate) {
    HeadingLead lead(1, DECISION_SECONDS);

    // o^3 = 0.5: a 90 deg jump, 5 decisions of 18 deg
    ASSERT_FLOAT_EQ(turret_joystick(lead, 0.f, std::cbrt(0.5f)), 1.f);
    for (int decision = 1; decision < 5; decision++)
        ASSERT_FLOAT_EQ(turret_joystick(lead, 0.f, 0.f), 1.f);

    ASSERT_NEAR(turret_joystick(lead, 0.f, 0.f), 0.f, 1e-5f);
    ASSERT_NEAR(turret_joystick(lead, 0.5f, 0.f), 0.125f, 1e-5f);
}

TEST_F(HeadingLeadTest, JumpAgainstSaturatedRateIsCarried) {
    HeadingLead lead(1, DECISION_SECONDS);

    // r = 1 already at full rate: the 90 deg jump waits
    ASSERT_FLOAT_EQ(turret_joystick(lead, 1.f, std::cbrt(0.5f)), 1.f);
    for (int decision = 0; decision < 3; decision++)
        ASSERT_FLOAT_EQ(turret_joystick(lead, 1.f, 0.f), 1.f);

    for (int decision = 0; decision < 5; decision++)
        ASSERT_FLOAT_EQ(turret_joystick(lead, 0.f, 0.f), 1.f);
    ASSERT_NEAR(turret_joystick(lead, 0.f, 0.f), 0.f, 1e-5f);
}

TEST_F(HeadingLeadTest, LeadWrapsToTheShortWay) {
    HeadingLead lead(1, DECISION_SECONDS);

    // 180 deg then 90 deg more, both carried: 270 deg is -90 deg
    turret_joystick(lead, 1.f, 1.f);
    ASSERT_FLOAT_EQ(turret_joystick(lead, 0.f, std::cbrt(0.5f)), -1.f);
}

TEST_F(HeadingLeadTest, ResetClearsTheLead) {
    HeadingLead lead(2, DECISION_SECONDS);
    // o^3 = 0.5: 90 deg jumps
    const float o = std::cbrt(0.5f);
    const auto jump =
        action_of({0.f, 0.f, 0.f, 0.f, o, 0.f, 0.f, 0.f, 0.f, o}, {0.f, 0.f, 0.f, 0.f});
    const auto still = action_of(std::vector(10, 0.f), {0.f, 0.f, 0.f, 0.f});

    lead.actuate({jump.continuous_action.reshape({2, -1}), jump.discrete_action.reshape({2, -1})});
    lead.reset(0);
    const auto actions = lead.actuate(
        {still.continuous_action.reshape({2, -1}), still.discrete_action.reshape({2, -1})});

    ASSERT_FLOAT_EQ(actions[0].right_joystick.x, 0.f);
    ASSERT_FLOAT_EQ(actions[1].right_joystick.x, 1.f);
}

TEST_F(HeadingLeadTest, RejectsABatchOfAnotherSize) {
    HeadingLead lead(2, DECISION_SECONDS);

    ASSERT_THROW(lead.actuate(aim(0.f, 0.f)), c10::Error);
}

TEST_P(HeadingLeadParamTest, WithoutJumpMatchesTheJoystickMapping) {
    const auto batch = GetParam();
    HeadingLead lead(batch, DECISION_SECONDS);

    auto continuous = torch::tanh(torch::randn({batch, model::ENEMY_NB_CONTINUOUS_ACTION}));
    continuous.select(1, 4).zero_();
    const auto discrete = torch::rand({batch, model::ENEMY_NB_DISCRETE_ACTION});

    const auto actions = lead.actuate({continuous, discrete});

    ASSERT_EQ(static_cast<int>(actions.size()), batch);
    const auto cont = continuous.accessor<float, 2>();
    const auto disc = discrete.accessor<float, 2>();
    for (int i = 0; i < batch; ++i) {
        ASSERT_EQ(actions[i].left_joystick.x, cont[i][0]);
        ASSERT_EQ(actions[i].left_joystick.y, cont[i][1]);
        ASSERT_EQ(actions[i].right_joystick.x, cont[i][2] * cont[i][2] * cont[i][2]);
        ASSERT_EQ(actions[i].right_joystick.y, cont[i][3] * cont[i][3] * cont[i][3]);
        ASSERT_EQ(actions[i].fire_button.pressed, disc[i][0] > 0.5f);
        ASSERT_EQ(actions[i].zoom_button.pressed, disc[i][1] > 0.5f);
    }
}

TEST_P(HeadingLeadParamTest, WorksWithGPUTensor) {
    const auto batch = GetParam();
    HeadingLead lead(batch, DECISION_SECONDS);

    auto continuous = torch::randn({batch, model::ENEMY_NB_CONTINUOUS_ACTION});
    auto discrete = torch::rand({batch, model::ENEMY_NB_DISCRETE_ACTION});
    if (torch::cuda::is_available()) {
        continuous = continuous.cuda();
        discrete = discrete.cuda();
    }

    ASSERT_EQ(static_cast<int>(lead.actuate({continuous, discrete}).size()), batch);
}

INSTANTIATE_TEST_SUITE_P(HeadingLead, HeadingLeadParamTest, testing::Values(1, 2, 4, 8, 16, 32));
