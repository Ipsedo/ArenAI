#ifndef ARENAI_PPO_FACTORY_H
#define ARENAI_PPO_FACTORY_H

#include "../torch_factory.h"
#include "./ppo_agent.h"
#include "./ppo_collector.h"
#include "./ppo_hyperparams.h"
#include "./ppo_rollout_buffer.h"
#include "./ppo_trainer.h"

namespace arenai::agent {

    class PpoTorchAgentFactory final : public AbstractTorchAgentFactory {
    public:
        PpoTorchAgentFactory(
            int nb_sensors, int nb_continuous_actions, int nb_discrete_actions,
            torch::Device device, const PpoHyperParams &params);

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

        // triad built once, sharing actor + rollout_buffer
        std::shared_ptr<Actor> actor;

        std::shared_ptr<PpoRolloutBuffer> rollout_buffer;
        std::shared_ptr<PpoStepCollector> collector;
        std::shared_ptr<TorchPpoAgent> agent;
        std::shared_ptr<PpoTrainer> trainer;

        std::shared_ptr<AimPotentialShaping> aim_potential_shaping;
    };

}// namespace arenai::agent

#endif//ARENAI_PPO_FACTORY_H
