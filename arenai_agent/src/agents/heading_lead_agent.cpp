#include "./heading_lead_agent.h"

using namespace arenai;
using namespace arenai::agent;

namespace arenai::agent {

    HeadingLeadAgent::HeadingLeadAgent(
        std::shared_ptr<AbstractTorchAgent> agent, const float decision_seconds)
        : agent(std::move(agent)), decision_seconds(decision_seconds) {}

    std::vector<core::Action> HeadingLeadAgent::act(const std::vector<core::State> &states) {
        if (!lead) lead.emplace(static_cast<int>(states.size()), decision_seconds);
        return lead->actuate(agent->act(TorchState(states), false));
    }

    void HeadingLeadAgent::load(const std::filesystem::path &agent_folder) {
        agent->load(agent_folder);
    }

}// namespace arenai::agent
