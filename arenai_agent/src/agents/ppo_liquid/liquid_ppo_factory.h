#ifndef ARENAI_LIQUID_PPO_FACTORY_H
#define ARENAI_LIQUID_PPO_FACTORY_H

#include "../torch_factory.h"
#include "./liquid_hidden_state.h"
#include "./liquid_ppo_agent.h"
#include "./liquid_ppo_collector.h"
#include "./liquid_ppo_hyperparams.h"
#include "./liquid_ppo_rollout_buffer.h"
#include "./liquid_ppo_trainer.h"

namespace arenai::agent {

    class LiquidPpoTorchAgentFactory final : public AbstractTorchAgentFactory {
    public:
        LiquidPpoTorchAgentFactory(
            int nb_sensors, int nb_continuous_actions, int nb_discrete_actions,
            torch::Device device, const LiquidPpoHyperParams &params);

        std::shared_ptr<AbstractTorchAgent> get_agent() override;
        std::shared_ptr<AbstractStepCollector> get_collector() override;
        std::shared_ptr<AbstractTrainer> get_trainer() override;
        std::shared_ptr<PanoramaMaskLearner> get_panorama_mask_learner() override;
        std::shared_ptr<AimPotentialShaping> get_aim_potential_shaping() override;

        nlohmann::json get_config() const override;

    private:
        nlohmann::json config;

        std::shared_ptr<PanoramaMaskNetwork> panorama_encoder;
        std::shared_ptr<PanoramaMaskLearner> panorama_mask_learner;

        // triad built once, sharing actor + hidden state + rollout_buffer
        std::shared_ptr<LiquidActor> actor;
        std::shared_ptr<LiquidHiddenState> hidden_state;

        std::shared_ptr<LiquidPpoRolloutBuffer> rollout_buffer;
        std::shared_ptr<LiquidPpoStepCollector> collector;
        std::shared_ptr<TorchLiquidPpoAgent> agent;
        std::shared_ptr<LiquidPpoTrainer> trainer;

        std::shared_ptr<AimPotentialShaping> aim_potential_shaping;
    };

}// namespace arenai::agent

#endif//ARENAI_LIQUID_PPO_FACTORY_H
