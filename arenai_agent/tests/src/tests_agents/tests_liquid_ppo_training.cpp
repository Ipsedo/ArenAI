#include <cmath>
#include <filesystem>

#include <distributions/bernoulli.h>
#include <distributions/gaussian_tanh.h>

#include <arenai_agent_tests/tests_agents/tests_liquid_ppo_training.h>
#include <arenai_agent_tests/tests_utils/saved_parameter.h>

using namespace arenai;
using namespace arenai::agent;

std::unique_ptr<LiquidPpoTorchAgentFactory>
LiquidPpoTrainingTest::make_factory(const LiquidPpoTrainingTestConfig &cfg) const {
    const LiquidPpoHyperParams params{
        .actor_learning_rate = 1e-3f,
        .critic_learning_rate = 1e-3f,
        .hidden_size_sensors = 8,
        .vision_channels = {{3, 4}},
        .group_norm_nums = {2},
        .neuron_number = NEURON_NUMBER,
        .unfolding_steps = UNFOLDING_STEPS,
        .delta_t = DELTA_T,
        .chunk_size = CHUNK_SIZE,
        .metric_window_size = 10,
        .gamma = 0.99f,
        .gae_lambda = 0.95f,
        .clip_epsilon = 0.2f,
        .continuous_target_entropy = std::vector(cfg.nb_continuous_actions, 0.f),
        .noise_persistence = std::vector(cfg.nb_continuous_actions, 0.f),
        .actor_epochs = 2,
        .critic_epochs = 2,
        .rollout_size = ROLLOUT_SIZE,
        .actor_batch_size = MINIBATCH_SIZE,
        .actor_gpu_batch_size = MINIBATCH_SIZE,
        .critic_batch_size = MINIBATCH_SIZE,
        .critic_gpu_batch_size = MINIBATCH_SIZE};

    return std::make_unique<LiquidPpoTorchAgentFactory>(
        cfg.nb_sensors, cfg.nb_continuous_actions, cfg.nb_discrete_actions, device, params);
}

TorchState
LiquidPpoTrainingTest::make_state(const LiquidPpoTrainingTestConfig &cfg, const int nb_tanks) {
    return TorchState(
        torch::randint(
            0, 255, {nb_tanks, 3, arenai::core::VISION_HEIGHT, arenai::core::VISION_WIDTH},
            torch::kUInt8),
        torch::randint(
            0, 255, {nb_tanks, 3, arenai::core::PANORAMA_HEIGHT, arenai::core::PANORAMA_WIDTH},
            torch::kUInt8),
        torch::randn({nb_tanks, cfg.nb_sensors}),
        torch::randint(0, 2, {nb_tanks, 1}).to(torch::kFloat));
}

TEST_F(LiquidPpoTrainingTest, ActProducesValidOutput) {
    constexpr LiquidPpoTrainingTestConfig cfg{
        .nb_sensors = 3, .nb_continuous_actions = 2, .nb_discrete_actions = 2};
    const auto factory = make_factory(cfg);

    const auto [continuous_action, discrete_action] =
        factory->get_agent()->act(make_state(cfg, 1), true);

    ASSERT_EQ(continuous_action.size(0), 1);
    ASSERT_EQ(continuous_action.size(1), 2);
    ASSERT_EQ(discrete_action.size(0), 1);
    ASSERT_EQ(discrete_action.size(1), 2);

    ASSERT_TRUE(torch::all(torch::isfinite(continuous_action)).item<bool>());
    ASSERT_TRUE(torch::all(torch::isfinite(discrete_action)).item<bool>());
}

TEST_F(LiquidPpoTrainingTest, CountParametersPositive) {
    constexpr LiquidPpoTrainingTestConfig cfg{
        .nb_sensors = 3, .nb_continuous_actions = 2, .nb_discrete_actions = 2};
    const auto factory = make_factory(cfg);

    ASSERT_GT(factory->get_trainer()->count_parameters(), 0)
        << "Agent should have a positive number of parameters";
}

TEST_F(LiquidPpoTrainingTest, HiddenStateAdvancesAndResetsAcrossEpisodes) {
    // build the triad by hand to keep a handle on the rollout buffer
    constexpr LiquidPpoTrainingTestConfig cfg{
        .nb_sensors = 3, .nb_continuous_actions = 2, .nb_discrete_actions = 3};

    constexpr int nb_tanks = 2;
    const std::vector<std::tuple<int, int>> vision_channels{{3, 4}};
    const std::vector group_norm_nums{2};
    const std::vector<std::tuple<int, int>> panorama_channels{{3, 4}};
    const std::vector panorama_group_norm_nums{2};
    constexpr int panorama_output_channels = 2;

    const auto actor = std::make_shared<LiquidActor>(
        cfg.nb_sensors, cfg.nb_continuous_actions, cfg.nb_discrete_actions, 8, vision_channels,
        group_norm_nums, panorama_channels, panorama_group_norm_nums, panorama_output_channels,
        NEURON_NUMBER, UNFOLDING_STEPS, DELTA_T, 0.1f, std::vector(cfg.nb_discrete_actions, 0.2f));
    const auto hidden_state = std::make_shared<LiquidHiddenState>(actor);
    const LastingNoise noise(std::vector(cfg.nb_continuous_actions, 0.f));
    const auto noise_memory = std::make_shared<NoiseMemory>(noise);
    const auto rollout_buffer = std::make_shared<LiquidPpoRolloutBuffer>();
    const auto collector =
        std::make_shared<LiquidPpoStepCollector>(rollout_buffer, hidden_state, noise_memory);
    const auto agent =
        std::make_shared<TorchLiquidPpoAgent>(actor, hidden_state, noise_memory, device, collector);

    // first episode: two steps
    agent->act(make_state(cfg, nb_tanks), true);
    collector->on_transition(
        torch::randn({nb_tanks, 1}), torch::zeros({nb_tanks, 1}), torch::zeros({nb_tanks, 1}));
    agent->act(make_state(cfg, nb_tanks), true);
    collector->on_transition(
        torch::randn({nb_tanks, 1}), torch::zeros({nb_tanks, 1}), torch::zeros({nb_tanks, 1}));
    collector->on_episode_end(make_state(cfg, nb_tanks));

    // second episode: one step
    agent->act(make_state(cfg, nb_tanks), true);
    collector->on_transition(
        torch::randn({nb_tanks, 1}), torch::zeros({nb_tanks, 1}), torch::zeros({nb_tanks, 1}));
    collector->on_episode_end(make_state(cfg, nb_tanks));

    const auto rollout = rollout_buffer->get_rollout();

    // within the episode, the liquid state advanced between the steps
    ASSERT_FALSE(torch::allclose(rollout.actor_hiddens[1], rollout.actor_hiddens[0]));

    // episode boundaries: first step of each episode is flagged
    ASSERT_TRUE(rollout.episode_starts[0].item<bool>());
    ASSERT_FALSE(rollout.episode_starts[1].item<bool>());
    ASSERT_TRUE(rollout.episode_starts[2].item<bool>());
}

TEST_F(LiquidPpoTrainingTest, TrainingUpdatesActorParameters) {
    // build the triad by hand to keep a handle on the actor's parameters
    constexpr LiquidPpoTrainingTestConfig cfg{
        .nb_sensors = 3, .nb_continuous_actions = 2, .nb_discrete_actions = 3};

    const std::vector<std::tuple<int, int>> vision_channels{{3, 4}};
    const std::vector group_norm_nums{2};
    const std::vector<std::tuple<int, int>> panorama_channels{{3, 4}};
    const std::vector panorama_group_norm_nums{2};
    constexpr int panorama_output_channels = 2;

    const auto actor = std::make_shared<LiquidActor>(
        cfg.nb_sensors, cfg.nb_continuous_actions, cfg.nb_discrete_actions, 8, vision_channels,
        group_norm_nums, panorama_channels, panorama_group_norm_nums, panorama_output_channels,
        NEURON_NUMBER, UNFOLDING_STEPS, DELTA_T, 0.1f, std::vector(cfg.nb_discrete_actions, 0.2f));
    const auto hidden_state = std::make_shared<LiquidHiddenState>(actor);
    const LastingNoise noise(std::vector(cfg.nb_continuous_actions, 0.f));
    const auto noise_memory = std::make_shared<NoiseMemory>(noise);
    const auto rollout_buffer = std::make_shared<LiquidPpoRolloutBuffer>();
    const auto collector =
        std::make_shared<LiquidPpoStepCollector>(rollout_buffer, hidden_state, noise_memory);
    const auto agent =
        std::make_shared<TorchLiquidPpoAgent>(actor, hidden_state, noise_memory, device, collector);
    // target_kl = 0 : early stop disabled so every optimizer batch applies its update
    const auto trainer = std::make_shared<LiquidPpoTrainer>(
        actor, rollout_buffer, noise, cfg.nb_continuous_actions, cfg.nb_discrete_actions,
        cfg.nb_sensors, 1e-3f, 1e-3f, 8, vision_channels, group_norm_nums, panorama_channels,
        panorama_group_norm_nums, panorama_output_channels, NEURON_NUMBER, UNFOLDING_STEPS, DELTA_T,
        device, 10, 0.99f, CreditLambdas{.advantage = 0.95f, .critic = 0.95f}, 0.2f, 0.f, 1.f,
        0.001f, 3e-4f, std::vector(cfg.nb_continuous_actions, -1.f), 0.05f, 2, 2, ROLLOUT_SIZE,
        MINIBATCH_SIZE, MINIBATCH_SIZE, MINIBATCH_SIZE, MINIBATCH_SIZE, CHUNK_SIZE);

    std::vector<torch::Tensor> initial_parameters;
    for (const auto &parameter: actor->parameters())
        initial_parameters.push_back(parameter.detach().clone());

    for (int t = 0; t < ROLLOUT_SIZE + 2; t++) {
        constexpr int nb_tanks = 2;

        agent->act(make_state(cfg, nb_tanks), true);
        collector->on_transition(
            torch::randn({nb_tanks, 1}), torch::zeros({nb_tanks, 1}), torch::zeros({nb_tanks, 1}));
        trainer->step();
    }

    // the rollout has been consumed by the training
    ASSERT_LT(rollout_buffer->nb_complete_steps(), static_cast<size_t>(ROLLOUT_SIZE));

    const auto parameters = actor->parameters();
    ASSERT_EQ(parameters.size(), initial_parameters.size());

    bool any_changed = false;
    for (size_t i = 0; i < parameters.size(); i++)
        if (!torch::allclose(parameters[i], initial_parameters[i])) {
            any_changed = true;
            break;
        }

    ASSERT_TRUE(any_changed) << "Training should update the actor's parameters";
}

TEST_F(LiquidPpoTrainingTest, MaskedFireReceivesNoUpdate) {
    // fire never possible: its head row must stay untouched while zoom keeps learning
    constexpr LiquidPpoTrainingTestConfig cfg{
        .nb_sensors = 3, .nb_continuous_actions = 2, .nb_discrete_actions = 2};

    const std::vector<std::tuple<int, int>> vision_channels{{3, 4}};
    const std::vector group_norm_nums{2};
    const std::vector<std::tuple<int, int>> panorama_channels{{3, 4}};
    const std::vector panorama_group_norm_nums{2};
    constexpr int panorama_output_channels = 2;

    const auto actor = std::make_shared<LiquidActor>(
        cfg.nb_sensors, cfg.nb_continuous_actions, cfg.nb_discrete_actions, 8, vision_channels,
        group_norm_nums, panorama_channels, panorama_group_norm_nums, panorama_output_channels,
        NEURON_NUMBER, UNFOLDING_STEPS, DELTA_T, 0.1f, std::vector(cfg.nb_discrete_actions, 0.2f));
    const auto hidden_state = std::make_shared<LiquidHiddenState>(actor);
    const LastingNoise noise(std::vector(cfg.nb_continuous_actions, 0.f));
    const auto noise_memory = std::make_shared<NoiseMemory>(noise);
    const auto rollout_buffer = std::make_shared<LiquidPpoRolloutBuffer>();
    const auto collector =
        std::make_shared<LiquidPpoStepCollector>(rollout_buffer, hidden_state, noise_memory);
    const auto agent =
        std::make_shared<TorchLiquidPpoAgent>(actor, hidden_state, noise_memory, device, collector);
    // target_kl = 0 : early stop disabled so every optimizer batch applies its update
    const auto trainer = std::make_shared<LiquidPpoTrainer>(
        actor, rollout_buffer, noise, cfg.nb_continuous_actions, cfg.nb_discrete_actions,
        cfg.nb_sensors, 1e-3f, 1e-3f, 8, vision_channels, group_norm_nums, panorama_channels,
        panorama_group_norm_nums, panorama_output_channels, NEURON_NUMBER, UNFOLDING_STEPS, DELTA_T,
        device, 10, 0.99f, CreditLambdas{.advantage = 0.95f, .critic = 0.95f}, 0.2f, 0.f, 1.f,
        0.001f, 3e-4f, std::vector(cfg.nb_continuous_actions, -1.f), 0.05f, 2, 2, ROLLOUT_SIZE,
        MINIBATCH_SIZE, MINIBATCH_SIZE, MINIBATCH_SIZE, MINIBATCH_SIZE, CHUNK_SIZE);

    auto named_parameters = actor->named_parameters();
    const auto weight = named_parameters["discrete.0.weight"];
    const auto bias = named_parameters["discrete.0.bias"];
    const auto initial_weight = weight.detach().clone();
    const auto initial_bias = bias.detach().clone();

    for (int t = 0; t < ROLLOUT_SIZE + 2; t++) {
        constexpr int nb_tanks = 2;

        auto state = make_state(cfg, nb_tanks);
        state = TorchState(
            state.get_vision(), state.get_panorama(), state.get_state(),
            torch::zeros({nb_tanks, 1}));

        agent->act(state, true);
        collector->on_transition(
            torch::randn({nb_tanks, 1}), torch::zeros({nb_tanks, 1}), torch::zeros({nb_tanks, 1}));
        trainer->step();
    }

    // the rollout has been consumed by the training
    ASSERT_LT(rollout_buffer->nb_complete_steps(), static_cast<size_t>(ROLLOUT_SIZE));

    // row 0 = fire, row 1 = zoom
    ASSERT_TRUE(torch::equal(weight[0], initial_weight[0]));
    ASSERT_TRUE(torch::equal(bias[0], initial_bias[0]));
    ASSERT_FALSE(torch::equal(weight[1], initial_weight[1]));
}

TEST_F(LiquidPpoTrainingTest, TrainedCheckpointReloads) {
    constexpr LiquidPpoTrainingTestConfig cfg{
        .nb_sensors = 3, .nb_continuous_actions = 2, .nb_discrete_actions = 2};

    const std::vector<std::tuple<int, int>> vision_channels{{3, 4}};
    const std::vector group_norm_nums{2};
    const std::vector<std::tuple<int, int>> panorama_channels{{3, 4}};
    const std::vector panorama_group_norm_nums{2};
    constexpr int panorama_output_channels = 2;

    const auto actor = std::make_shared<LiquidActor>(
        cfg.nb_sensors, cfg.nb_continuous_actions, cfg.nb_discrete_actions, 8, vision_channels,
        group_norm_nums, panorama_channels, panorama_group_norm_nums, panorama_output_channels,
        NEURON_NUMBER, UNFOLDING_STEPS, DELTA_T, 0.1f, std::vector(cfg.nb_discrete_actions, 0.2f));
    const auto hidden_state = std::make_shared<LiquidHiddenState>(actor);
    const LastingNoise noise(std::vector(cfg.nb_continuous_actions, 0.f));
    const auto noise_memory = std::make_shared<NoiseMemory>(noise);
    const auto rollout_buffer = std::make_shared<LiquidPpoRolloutBuffer>();
    const auto collector =
        std::make_shared<LiquidPpoStepCollector>(rollout_buffer, hidden_state, noise_memory);
    const auto agent =
        std::make_shared<TorchLiquidPpoAgent>(actor, hidden_state, noise_memory, device, collector);
    const auto make_trainer = [&] {
        return std::make_shared<LiquidPpoTrainer>(
            actor, rollout_buffer, noise, cfg.nb_continuous_actions, cfg.nb_discrete_actions,
            cfg.nb_sensors, 1e-3f, 1e-3f, 8, vision_channels, group_norm_nums, panorama_channels,
            panorama_group_norm_nums, panorama_output_channels, NEURON_NUMBER, UNFOLDING_STEPS,
            DELTA_T, device, 10, 0.99f, CreditLambdas{.advantage = 0.95f, .critic = 0.95f}, 0.2f,
            0.f, 1.f, 0.001f, 3e-4f, std::vector(cfg.nb_continuous_actions, -1.f), 0.05f, 2, 2,
            ROLLOUT_SIZE, MINIBATCH_SIZE, MINIBATCH_SIZE, MINIBATCH_SIZE, MINIBATCH_SIZE,
            CHUNK_SIZE);
    };
    const auto trainer = make_trainer();

    for (int t = 0; t < ROLLOUT_SIZE + 2; t++) {
        constexpr int nb_tanks = 2;

        agent->act(make_state(cfg, nb_tanks), true);
        collector->on_transition(
            torch::randn({nb_tanks, 1}), torch::zeros({nb_tanks, 1}), torch::zeros({nb_tanks, 1}));
        trainer->step();
    }

    ASSERT_LT(rollout_buffer->nb_complete_steps(), static_cast<size_t>(ROLLOUT_SIZE));

    const auto folder = std::filesystem::temp_directory_path() / "arenai_liquid_ppo_checkpoint";
    std::filesystem::create_directories(folder);
    trainer->save(folder);

    ASSERT_NO_THROW(make_trainer()->load(folder));

    std::filesystem::remove_all(folder);
}

TEST_F(LiquidPpoTrainingTest, EachNetworkTrainsItsOwnPanoramaEncoder) {
    constexpr LiquidPpoTrainingTestConfig cfg{
        .nb_sensors = 3, .nb_continuous_actions = 2, .nb_discrete_actions = 2};
    const auto factory = make_factory(cfg);

    const auto folder = std::filesystem::temp_directory_path() / "arenai_liquid_ppo_panorama";
    const auto before = folder / "before", after = folder / "after";
    std::filesystem::create_directories(before);
    std::filesystem::create_directories(after);
    factory->get_trainer()->save(before);

    for (int t = 0; t < ROLLOUT_SIZE + 2; t++) {
        constexpr int nb_tanks = 2;

        factory->get_agent()->act(make_state(cfg, nb_tanks), true);
        factory->get_collector()->on_transition(
            torch::randn({nb_tanks, 1}), torch::zeros({nb_tanks, 1}), torch::zeros({nb_tanks, 1}));
        factory->get_trainer()->step();
    }
    factory->get_trainer()->save(after);

    const auto fold = [](const std::filesystem::path &file) {
        return read_saved_parameter(file, {"panorama_encoder", "fold"}, "weight");
    };
    const auto actor_before = fold(before / "actor.pt"), actor_after = fold(after / "actor.pt");
    const auto critic_before = fold(before / "critic.pt"), critic_after = fold(after / "critic.pt");
    std::filesystem::remove_all(folder);

    ASSERT_FALSE(torch::equal(actor_before, actor_after)) << "the policy loss trains the actor's";
    ASSERT_FALSE(torch::equal(critic_before, critic_after)) << "the value loss trains the critic's";
    ASSERT_FALSE(torch::equal(actor_after, critic_after)) << "two instances, not one shared";
}

void LiquidPpoUpdateCheckTest::SetUp() { build_trainer(); }

void LiquidPpoUpdateCheckTest::build_trainer() {
    const std::vector<std::tuple<int, int>> vision_channels{{3, 4}};
    const std::vector group_norm_nums{2};
    const std::vector<std::tuple<int, int>> panorama_channels{{3, 4}};
    const std::vector panorama_group_norm_nums{2};
    constexpr int panorama_output_channels = 2;
    constexpr int nb_rollout_rows = ROLLOUT_SIZE * NB_TANKS;

    actor = std::make_shared<LiquidActor>(
        CONFIG.nb_sensors, CONFIG.nb_continuous_actions, CONFIG.nb_discrete_actions, 8,
        vision_channels, group_norm_nums, panorama_channels, panorama_group_norm_nums,
        panorama_output_channels, NEURON_NUMBER, UNFOLDING_STEPS, DELTA_T, 0.1f,
        std::vector(CONFIG.nb_discrete_actions, 0.2f));
    rollout_buffer = std::make_shared<LiquidPpoRolloutBuffer>();
    // target_kl = 0 : early stop disabled
    trainer = std::make_shared<LiquidPpoTrainer>(
        actor, rollout_buffer, LastingNoise(noise_persistence), CONFIG.nb_continuous_actions,
        CONFIG.nb_discrete_actions, CONFIG.nb_sensors, 1e-3f, 1e-3f, 8, vision_channels,
        group_norm_nums, panorama_channels, panorama_group_norm_nums, panorama_output_channels,
        NEURON_NUMBER, UNFOLDING_STEPS, DELTA_T, device, 10, GAMMA,
        CreditLambdas{.advantage = GAE_LAMBDA, .critic = GAE_LAMBDA}, 0.2f, 0.f, 1.f, 0.001f, 3e-4f,
        std::vector(CONFIG.nb_continuous_actions, -1.f), 0.05f, 2, 2, ROLLOUT_SIZE, nb_rollout_rows,
        nb_rollout_rows, MINIBATCH_SIZE, MINIBATCH_SIZE, CHUNK_SIZE);
}

void LiquidPpoUpdateCheckTest::play_rollout(
    const std::function<torch::Tensor(int)> &reward_at_step) const {
    const auto hidden_state = std::make_shared<LiquidHiddenState>(actor);
    const auto noise_memory = std::make_shared<NoiseMemory>(LastingNoise(noise_persistence));
    const auto collector =
        std::make_shared<LiquidPpoStepCollector>(rollout_buffer, hidden_state, noise_memory);
    const auto agent =
        std::make_shared<TorchLiquidPpoAgent>(actor, hidden_state, noise_memory, device, collector);

    for (int t = 0; t < ROLLOUT_SIZE + 1; t++) {
        agent->act(make_state(CONFIG, NB_TANKS), true);
        collector->on_transition(
            reward_at_step(t), torch::zeros({NB_TANKS, 1}), torch::zeros({NB_TANKS, 1}));
        trainer->step();
    }
}

float LiquidPpoUpdateCheckTest::csv_only_metric(const std::string &name) const {
    for (const auto &metric: trainer->get_csv_only_metrics())
        if (metric->get_name() == name) return metric->last_value();
    throw std::runtime_error("no CSV-only metric named " + name);
}

TEST_F(LiquidPpoUpdateCheckTest, NoRatioGapOnRolloutNoUpdatePrecedes) {
    play_rollout([](int) { return torch::randn({NB_TANKS, 1}); });

    ASSERT_LT(csv_only_metric("ratio_gap"), 1e-4f);
    ASSERT_LT(csv_only_metric("ratio_gap_open"), 1e-4f);
}

TEST_F(LiquidPpoUpdateCheckTest, LastingNoiseIsScoredUnderTheLawThatPlayed) {
    noise_persistence = {0.f, 0.82f};
    build_trainer();
    play_rollout([](int) { return torch::randn({NB_TANKS, 1}); });

    ASSERT_LT(csv_only_metric("ratio_gap"), 1e-4f);
    ASSERT_LT(csv_only_metric("ratio_gap_open"), 1e-4f);
}

TEST_F(LiquidPpoUpdateCheckTest, RawAdvantageMeanFollowsTheScaledRewards) {
    const auto reward_at_step = [](const int t) {
        return 0.5f * static_cast<float>(t + 1)
               * torch::arange(1, NB_TANKS + 1).to(torch::kFloat).reshape({NB_TANKS, 1});
    };

    // twin rollouts but for their rewards: the critic's share of the advantage cancels
    torch::manual_seed(0);
    build_trainer();
    play_rollout([](int) { return torch::zeros({NB_TANKS, 1}); });
    const auto without_rewards = csv_only_metric("adv_mean");

    torch::manual_seed(0);
    build_trainer();
    play_rollout(reward_at_step);
    const auto with_rewards = csv_only_metric("adv_mean");

    std::vector<torch::Tensor> rewards;
    for (int t = 0; t < ROLLOUT_SIZE; t++) rewards.push_back(reward_at_step(t));
    const auto no_cut = torch::zeros({ROLLOUT_SIZE, NB_TANKS, 1});
    const auto scaled_rewards =
        ReturnScaler(GAMMA).scale(torch::stack(rewards, 0), no_cut, torch::ones_like(no_cut));
    const auto reward_share =
        generalized_advantages(scaled_rewards, no_cut, GAMMA * GAE_LAMBDA).mean().item<float>();

    ASSERT_NEAR(with_rewards - without_rewards, reward_share, 1e-4f);
}

TEST_F(LiquidPpoUpdateCheckTest, LogProbsShiftedOutsideFirstChunkShowInTheirRatioGapOnly) {
    constexpr float shift = 0.1f;

    {
        torch::NoGradGuard no_grad;

        auto x = actor->initial_state(NB_TANKS);
        for (int t = 0; t < ROLLOUT_SIZE + 1; t++) {
            const auto state = make_state(CONFIG, NB_TANKS);
            const auto out =
                actor->act(state.get_vision(), state.get_panorama(), state.get_state(), x);

            const auto [continuous_action, continuous_pre_tanh] =
                gaussian_tanh_sample(out.mu, out.sigma);
            const auto discrete_action = bernoulli_sample(out.discrete);
            const auto discrete_log_prob = (bernoulli_log_proba(discrete_action, out.discrete)
                                            * state.get_discrete_action_mask(out.discrete.size(-1)))
                                               .sum(-1, true);

            rollout_buffer->add(
                {.state = state,
                 .action =
                     {.continuous_action = continuous_action, .discrete_action = discrete_action},
                 .continuous_pre_tanh = continuous_pre_tanh,
                 .continuous_log_prob =
                     gaussian_tanh_log_pdf(continuous_pre_tanh, out.mu, out.sigma),
                 .discrete_log_prob =
                     t < CHUNK_SIZE ? discrete_log_prob : discrete_log_prob + shift,
                 .reward = torch::randn({NB_TANKS, 1}),
                 .done = torch::zeros({NB_TANKS, 1}),
                 .truncated = torch::zeros({NB_TANKS, 1}),
                 .actor_hidden = x,
                 .episode_start = t == 0});

            x = out.next_x;
        }
    }

    trainer->step();

    // stored log-probabilities raised by the shift: ratio = exp(-shift) on those rows
    ASSERT_NEAR(csv_only_metric("ratio_gap"), 1.f - std::exp(-shift), 1e-4f);
    ASSERT_LT(csv_only_metric("ratio_gap_open"), 1e-4f);
}
