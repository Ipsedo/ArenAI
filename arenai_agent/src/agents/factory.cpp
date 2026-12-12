#include <tuple>
#include <vector>

#include <arenai_agent/factory.h>

#include "./heading_lead_agent.h"
#include "./ppg/ppg_agent.h"
#include "./ppo/ppo_agent.h"
#include "./ppo_liquid/liquid_ppo_agent.h"

using namespace arenai;
using namespace arenai::agent;

namespace arenai::agent {

    bool cuda_available() { return torch::cuda::is_available(); }

    AgentFactory::AgentFactory(const nlohmann::json &config)
        : agent_arguments(config.at("agent")),
          wanted_frequency(config.at("environment").at("wanted_frequency").get<float>()),
          action_repeat(config.at("environment").at("action_repeat").get<int>()) {}

    // needed for game
    float AgentFactory::get_wanted_frequency() const { return wanted_frequency; }

    int AgentFactory::get_action_repeat() const { return action_repeat; }

    // factory method
    std::shared_ptr<AbstractAgent> AgentFactory::get_agent(
        const AgentAlgorithm algorithm, const int &nb_sensors, const int &nb_continuous_actions,
        const int &nb_discrete_actions, const bool cuda) {
        switch (algorithm) {
            case PPO:
                return create_ppo_agent(
                    nb_sensors, nb_continuous_actions, nb_discrete_actions, cuda);
            case PPO_LIQUID:
                return create_liquid_ppo_agent(
                    nb_sensors, nb_continuous_actions, nb_discrete_actions, cuda);
            case PPG:
                return create_ppg_agent(
                    nb_sensors, nb_continuous_actions, nb_discrete_actions, cuda);
            default: throw std::runtime_error("Unknown agent algorithm");
        }
    }

    std::shared_ptr<AbstractAgent> AgentFactory::create_ppo_agent(
        const int &nb_sensors, const int &nb_continuous_actions, const int &nb_discrete_action,
        const bool cuda) {
        return std::make_shared<HeadingLeadAgent>(
            std::make_shared<TorchPpoAgent>(
                std::make_shared<Actor>(
                    nb_sensors, nb_continuous_actions, nb_discrete_action,
                    get_value<int>("hidden_size_sensors"),
                    get_value<std::vector<int>>("actor_hidden_sizes"),
                    get_value<std::vector<std::tuple<int, int>>>("vision_channels"),
                    get_value<std::vector<int>>("group_norm_nums"),
                    get_value<std::vector<std::tuple<int, int>>>("panorama_channels"),
                    get_value<std::vector<int>>("panorama_group_norm_nums"),
                    get_value<int>("panorama_output_channels"), 0.f, std::vector{0.5f, 0.5f}),
                cuda ? torch::kCUDA : torch::kCPU),
            wanted_frequency * static_cast<float>(action_repeat));
    }

    std::shared_ptr<AbstractAgent> AgentFactory::create_liquid_ppo_agent(
        const int &nb_sensors, const int &nb_continuous_actions, const int &nb_discrete_action,
        const bool cuda) {
        const auto actor = std::make_shared<LiquidActor>(
            nb_sensors, nb_continuous_actions, nb_discrete_action,
            get_value<int>("hidden_size_sensors"),
            get_value<std::vector<std::tuple<int, int>>>("vision_channels"),
            get_value<std::vector<int>>("group_norm_nums"),
            get_value<std::vector<std::tuple<int, int>>>("panorama_channels"),
            get_value<std::vector<int>>("panorama_group_norm_nums"),
            get_value<int>("panorama_output_channels"), get_value<int>("neuron_number"),
            get_value<int>("unfolding_steps"), get_value<float>("delta_t"), 0.f,
            std::vector{0.5f, 0.5f});

        return std::make_shared<HeadingLeadAgent>(
            std::make_shared<TorchLiquidPpoAgent>(
                actor, std::make_shared<LiquidHiddenState>(actor),
                cuda ? torch::kCUDA : torch::kCPU),
            wanted_frequency * static_cast<float>(action_repeat));
    }

    std::shared_ptr<AbstractAgent> AgentFactory::create_ppg_agent(
        const int &nb_sensors, const int &nb_continuous_actions, const int &nb_discrete_action,
        const bool cuda) {
        return std::make_shared<HeadingLeadAgent>(
            std::make_shared<TorchPpgAgent>(
                std::make_shared<DistillationActor>(
                    nb_sensors, nb_continuous_actions, nb_discrete_action,
                    get_value<int>("hidden_size_sensors"),
                    get_value<std::vector<int>>("actor_hidden_sizes"),
                    get_value<std::vector<std::tuple<int, int>>>("vision_channels"),
                    get_value<std::vector<int>>("group_norm_nums"),
                    get_value<std::vector<std::tuple<int, int>>>("panorama_channels"),
                    get_value<std::vector<int>>("panorama_group_norm_nums"),
                    get_value<int>("panorama_output_channels"), 0.f, std::vector{0.5f, 0.5f}),
                cuda ? torch::kCUDA : torch::kCPU),
            wanted_frequency * static_cast<float>(action_repeat));
    }

}// namespace arenai::agent
