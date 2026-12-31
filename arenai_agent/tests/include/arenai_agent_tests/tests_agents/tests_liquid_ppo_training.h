#ifndef ARENAI_TESTS_LIQUID_PPO_TRAINING_H
#define ARENAI_TESTS_LIQUID_PPO_TRAINING_H

#include <functional>
#include <memory>
#include <vector>

#include <agents/ppo_liquid/liquid_ppo_factory.h>
#include <gtest/gtest.h>

// test code: the arenai sub-namespaces are used unqualified
using namespace arenai;

struct LiquidPpoTrainingTestConfig {
    int nb_sensors;
    int nb_continuous_actions;
    int nb_discrete_actions;
};

class LiquidPpoTrainingTest : public testing::Test {
protected:
    // small enough for the trainer to trigger during the test loop
    static constexpr int ROLLOUT_SIZE = 4;
    // smaller than the number of valid rows so the loop exercises several minibatches
    static constexpr int MINIBATCH_SIZE = 4;
    static constexpr int CHUNK_SIZE = 2;
    static constexpr int NEURON_NUMBER = 16;
    static constexpr int UNFOLDING_STEPS = 2;
    static constexpr float DELTA_T = 1.f / 30.f;

    torch::Device device{torch::kCPU};

    std::unique_ptr<arenai::agent::LiquidPpoTorchAgentFactory>
    make_factory(const LiquidPpoTrainingTestConfig &cfg) const;

    static arenai::agent::TorchState
    make_state(const LiquidPpoTrainingTestConfig &cfg, int nb_tanks);
};

// one actor minibatch holds the whole rollout: the first one sees every row
class LiquidPpoUpdateCheckTest : public LiquidPpoTrainingTest {
protected:
    static constexpr int NB_TANKS = 2;
    static constexpr float GAMMA = 0.99f;
    static constexpr float GAE_LAMBDA = 0.95f;
    static constexpr LiquidPpoTrainingTestConfig CONFIG{
        .nb_sensors = 3,
        .nb_continuous_actions = 2,
        .nb_discrete_actions = 2};

    void SetUp() override;

    // fresh actor, rollout buffer and trainer
    void build_trainer();

    // ROLLOUT_SIZE + 1 decisions through the agent and its collector: the trainer updates once
    void play_rollout(const std::function<torch::Tensor(int)> &reward_at_step) const;

    // last value added to a CSV-only metric of the trainer
    float csv_only_metric(const std::string &name) const;

    std::vector<float> noise_persistence = std::vector(CONFIG.nb_continuous_actions, 0.f);
    std::shared_ptr<arenai::agent::LiquidActor> actor;
    std::shared_ptr<arenai::agent::LiquidPpoRolloutBuffer> rollout_buffer;
    std::shared_ptr<arenai::agent::LiquidPpoTrainer> trainer;
};

#endif//ARENAI_TESTS_LIQUID_PPO_TRAINING_H
