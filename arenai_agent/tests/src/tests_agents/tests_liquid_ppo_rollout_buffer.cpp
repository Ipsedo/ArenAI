#include <arenai_agent_tests/tests_agents/tests_liquid_ppo_rollout_buffer.h>
#include <arenai_agent_tests/tests_core/empty_aim_mask.h>

using namespace arenai;
using namespace arenai::agent;

TorchState LiquidPpoRolloutBufferTest::make_state() {
    return TorchState(
        torch::randn({NB_TANKS, 3, VISION_SIZE, VISION_SIZE}),
        torch::randn({NB_TANKS, 3, arenai::core::PANORAMA_HEIGHT, arenai::core::PANORAMA_WIDTH}),
        torch::randn({NB_TANKS, NB_SENSORS}),
        torch::randint(0, 2, {NB_TANKS, 1}).to(torch::kFloat));
}

LiquidPpoInputStep LiquidPpoRolloutBufferTest::make_step(
    const TorchState &state, const torch::Tensor &done, const bool episode_start) {
    return {
        .state = state,
        .action =
            {.continuous_action = torch::randn({NB_TANKS, NB_CONTINUOUS_ACTIONS}),
             .discrete_action = torch::eye(NB_DISCRETE_ACTIONS)
                                    .index_select(
                                        0, torch::randint(
                                               NB_DISCRETE_ACTIONS, {NB_TANKS},
                                               torch::TensorOptions().dtype(torch::kInt64)))},
        .continuous_pre_tanh = torch::randn({NB_TANKS, NB_CONTINUOUS_ACTIONS}),
        .continuous_log_prob = torch::randn({NB_TANKS, 1}),
        .discrete_log_prob = torch::randn({NB_TANKS, 1}),
        .reward = torch::randn({NB_TANKS, 1}),
        .done = done,
        .truncated = torch::zeros({NB_TANKS, 1}),
        .aim_mask_labels = empty_aim_mask(NB_TANKS, 1).labels,
        .aim_mask_weights = empty_aim_mask(NB_TANKS, 1).weights,
        .actor_hidden = torch::randn({NB_TANKS, NEURON_NUMBER}),
        .episode_start = episode_start};
}

LiquidPpoInputStep LiquidPpoRolloutBufferTest::make_step(const TorchState &state) {
    return make_step(state, torch::zeros({NB_TANKS, 1}), false);
}

TEST_F(LiquidPpoRolloutBufferTest, EmptyBufferHasNoCompleteStep) {
    LiquidPpoRolloutBuffer buffer;

    ASSERT_EQ(buffer.nb_complete_steps(), 0);
    ASSERT_THROW(buffer.get_rollout(), c10::Error);
}

TEST_F(LiquidPpoRolloutBufferTest, LastAddedStepStaysPending) {
    LiquidPpoRolloutBuffer buffer;

    buffer.add(make_step(make_state()));
    ASSERT_EQ(buffer.nb_complete_steps(), 0);

    buffer.add(make_step(make_state()));
    ASSERT_EQ(buffer.nb_complete_steps(), 1);
}

TEST_F(LiquidPpoRolloutBufferTest, FinishEpisodeCompletesPendingStep) {
    LiquidPpoRolloutBuffer buffer;

    buffer.add(make_step(make_state()));
    buffer.add(make_step(make_state()));
    buffer.finish_episode(make_state());

    ASSERT_EQ(buffer.nb_complete_steps(), 2);
}

TEST_F(LiquidPpoRolloutBufferTest, GetRolloutKeepsPendingStep) {
    LiquidPpoRolloutBuffer buffer;

    buffer.add(make_step(make_state()));
    buffer.add(make_step(make_state()));
    buffer.add(make_step(make_state()));

    const auto rollout = buffer.get_rollout();
    ASSERT_EQ(rollout.rewards.size(0), 2);

    // the pending step stays and is closed by the next observation
    ASSERT_EQ(buffer.nb_complete_steps(), 0);
    buffer.add(make_step(make_state()));
    ASSERT_EQ(buffer.nb_complete_steps(), 1);
}

TEST_F(LiquidPpoRolloutBufferTest, RolloutShapes) {
    LiquidPpoRolloutBuffer buffer;

    constexpr int nb_steps = 3;
    for (int t = 0; t < nb_steps; t++) buffer.add(make_step(make_state()));
    buffer.finish_episode(make_state());

    const auto rollout = buffer.get_rollout();

    const auto expected_vision =
        std::vector<int64_t>{nb_steps, NB_TANKS, 3, VISION_SIZE, VISION_SIZE};
    ASSERT_EQ(rollout.states.get_vision().sizes().vec(), expected_vision);

    // the bootstrap state has no time dimension
    ASSERT_EQ(
        rollout.bootstrap_state.get_vision().sizes().vec(),
        (std::vector<int64_t>{NB_TANKS, 3, VISION_SIZE, VISION_SIZE}));

    const auto expected_scalar = std::vector<int64_t>{nb_steps, NB_TANKS, 1};
    ASSERT_EQ(rollout.rewards.sizes().vec(), expected_scalar);
    ASSERT_EQ(rollout.continuous_log_probs.sizes().vec(), expected_scalar);
    ASSERT_EQ(rollout.discrete_log_probs.sizes().vec(), expected_scalar);
    ASSERT_EQ(rollout.valids.sizes().vec(), expected_scalar);
    ASSERT_EQ(rollout.states.get_fire_mask().sizes().vec(), expected_scalar);

    ASSERT_EQ(
        rollout.actions.continuous_action.sizes().vec(),
        (std::vector<int64_t>{nb_steps, NB_TANKS, NB_CONTINUOUS_ACTIONS}));
    ASSERT_EQ(
        rollout.continuous_pre_tanhs.sizes().vec(),
        (std::vector<int64_t>{nb_steps, NB_TANKS, NB_CONTINUOUS_ACTIONS}));

    // liquid extras: the per-step actor states and the episode-start flags
    ASSERT_EQ(
        rollout.actor_hiddens.sizes().vec(),
        (std::vector<int64_t>{nb_steps, NB_TANKS, NEURON_NUMBER}));
    ASSERT_EQ(rollout.episode_starts.sizes().vec(), (std::vector<int64_t>{nb_steps}));
    ASSERT_EQ(rollout.episode_starts.dtype(), torch::kBool);
}

TEST_F(LiquidPpoRolloutBufferTest, ActorHiddenRoundTrip) {
    LiquidPpoRolloutBuffer buffer;

    const auto step_0 = make_step(make_state());
    const auto step_1 = make_step(make_state());

    buffer.add(step_0);
    buffer.add(step_1);
    buffer.finish_episode(make_state());

    const auto rollout = buffer.get_rollout();

    ASSERT_TRUE(torch::allclose(rollout.actor_hiddens[0], step_0.actor_hidden));
    ASSERT_TRUE(torch::allclose(rollout.actor_hiddens[1], step_1.actor_hidden));
}

TEST_F(LiquidPpoRolloutBufferTest, FireMaskRoundTrip) {
    LiquidPpoRolloutBuffer buffer;

    const auto step_0 = make_step(make_state());
    const auto step_1 = make_step(make_state());

    buffer.add(step_0);
    buffer.add(step_1);
    buffer.finish_episode(make_state());

    const auto rollout = buffer.get_rollout();

    ASSERT_TRUE(torch::equal(rollout.states.get_fire_mask()[0], step_0.state.get_fire_mask()));
    ASSERT_TRUE(torch::equal(rollout.states.get_fire_mask()[1], step_1.state.get_fire_mask()));
}

TEST_F(LiquidPpoRolloutBufferTest, EpisodeStartFlagsRoundTrip) {
    LiquidPpoRolloutBuffer buffer;

    const auto zeros = torch::zeros({NB_TANKS, 1});
    buffer.add(make_step(make_state(), zeros, true));
    buffer.add(make_step(make_state(), zeros, false));
    buffer.add(make_step(make_state(), zeros, true));
    buffer.finish_episode(make_state());

    const auto episode_starts = buffer.get_rollout().episode_starts;

    ASSERT_TRUE(episode_starts[0].item<bool>());
    ASSERT_FALSE(episode_starts[1].item<bool>());
    ASSERT_TRUE(episode_starts[2].item<bool>());
}

TEST_F(LiquidPpoRolloutBufferTest, BootstrapStateIsEpisodeFinalObservation) {
    LiquidPpoRolloutBuffer buffer;

    const auto state_0 = make_state();
    const auto state_1 = make_state();
    const auto final_state = make_state();

    buffer.add(make_step(state_0));
    buffer.add(make_step(state_1));
    buffer.finish_episode(final_state);

    const auto rollout = buffer.get_rollout();

    ASSERT_EQ(rollout.rewards.size(0), 2);
    ASSERT_TRUE(torch::allclose(rollout.bootstrap_state.get_vision(), final_state.get_vision()));
}

TEST_F(LiquidPpoRolloutBufferTest, BootstrapStateIsPendingObservationMidEpisode) {
    LiquidPpoRolloutBuffer buffer;

    const auto state_0 = make_state();
    const auto state_1 = make_state();

    buffer.add(make_step(state_0));
    buffer.add(make_step(state_1));

    const auto rollout = buffer.get_rollout();

    // only the first step is complete; the pending step's own observation closes it
    ASSERT_EQ(rollout.rewards.size(0), 1);
    ASSERT_TRUE(torch::allclose(rollout.bootstrap_state.get_vision(), state_1.get_vision()));
}

TEST_F(LiquidPpoRolloutBufferTest, TerminatedTankInvalidatesFollowingSteps) {
    LiquidPpoRolloutBuffer buffer;

    // tank 0 dies at the first step
    const auto done = torch::cat({torch::ones({1, 1}), torch::zeros({1, 1})}, 0);

    buffer.add(make_step(make_state(), done, false));
    buffer.add(make_step(make_state()));
    buffer.add(make_step(make_state()));
    buffer.finish_episode(make_state());

    const auto valids = buffer.get_rollout().valids.squeeze(-1);

    // the dying transition itself is valid, the following ones are not for tank 0
    ASSERT_TRUE(valids[0][0].item<bool>());
    ASSERT_FALSE(valids[1][0].item<bool>());
    ASSERT_FALSE(valids[2][0].item<bool>());

    // tank 1 stays valid the whole rollout
    ASSERT_TRUE(valids[0][1].item<bool>());
    ASSERT_TRUE(valids[1][1].item<bool>());
    ASSERT_TRUE(valids[2][1].item<bool>());
}

TEST_F(LiquidPpoRolloutBufferTest, TruncatedStepIsStackedAndStaysValid) {
    LiquidPpoRolloutBuffer buffer;

    // tank 0 starves at the first step: done and truncated together
    const auto done = torch::cat({torch::ones({1, 1}), torch::zeros({1, 1})}, 0);

    auto step_0 = make_step(make_state(), done, false);
    step_0.truncated = done.clone();

    buffer.add(step_0);
    buffer.add(make_step(make_state()));
    buffer.finish_episode(make_state());

    const auto rollout = buffer.get_rollout();
    const auto truncateds = rollout.truncateds.squeeze(-1);
    const auto valids = rollout.valids.squeeze(-1);

    ASSERT_TRUE(truncateds[0][0].item<bool>());
    ASSERT_FALSE(truncateds[0][1].item<bool>());
    ASSERT_FALSE(truncateds[1][0].item<bool>());

    // the truncated (dying) transition itself is valid, the following one is not
    ASSERT_TRUE(valids[0][0].item<bool>());
    ASSERT_FALSE(valids[1][0].item<bool>());
}

TEST_F(LiquidPpoRolloutBufferTest, TruncatedWithoutDoneKeepsTheNextStepValid) {
    LiquidPpoRolloutBuffer buffer;

    auto step_0 = make_step(make_state());
    step_0.truncated = torch::cat({torch::ones({1, 1}), torch::zeros({1, 1})}, 0);

    buffer.add(step_0);
    buffer.add(make_step(make_state()));
    buffer.finish_episode(make_state());

    const auto rollout = buffer.get_rollout();
    const auto truncateds = rollout.truncateds.squeeze(-1);
    const auto valids = rollout.valids.squeeze(-1);

    ASSERT_TRUE(truncateds[0][0].item<bool>());
    ASSERT_FALSE(truncateds[1][0].item<bool>());
    ASSERT_FALSE(torch::any(rollout.dones).item<bool>());

    ASSERT_TRUE(valids[0][0].item<bool>());
    ASSERT_TRUE(valids[1][0].item<bool>());
}

TEST_F(LiquidPpoRolloutBufferTest, FinishEpisodeResetsTermination) {
    LiquidPpoRolloutBuffer buffer;

    buffer.add(make_step(make_state(), torch::ones({NB_TANKS, 1}), false));
    buffer.finish_episode(make_state());

    // new episode: every tank is alive again
    buffer.add(make_step(make_state()));
    buffer.finish_episode(make_state());

    const auto valids = buffer.get_rollout().valids.squeeze(-1);

    ASSERT_TRUE(torch::all(valids[0]).item<bool>());
    ASSERT_TRUE(torch::all(valids[1]).item<bool>());
}

TEST_F(LiquidPpoRolloutBufferTest, EpisodeEndKeepsItsClosingStateInsideTheRollout) {
    LiquidPpoRolloutBuffer buffer;

    buffer.add(make_step(make_state()));
    buffer.add(make_step(make_state()));
    const auto closing_state = make_state();
    buffer.finish_episode(closing_state);

    buffer.add(make_step(make_state(), torch::zeros({NB_TANKS, 1}), true));
    buffer.add(make_step(make_state()));

    const auto rollout = buffer.get_rollout();

    ASSERT_EQ(rollout.rewards.size(0), 3);
    ASSERT_FALSE(rollout.episode_ends[0].item<bool>());
    ASSERT_TRUE(rollout.episode_ends[1].item<bool>());
    ASSERT_FALSE(rollout.episode_ends[2].item<bool>());
    ASSERT_EQ(rollout.closing_states.size(), 1);
    ASSERT_TRUE(torch::allclose(rollout.closing_states[0].get_state(), closing_state.get_state()));
}
