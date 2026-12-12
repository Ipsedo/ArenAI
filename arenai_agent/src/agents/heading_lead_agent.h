#ifndef ARENAI_HEADING_LEAD_AGENT_H
#define ARENAI_HEADING_LEAD_AGENT_H

#include <memory>
#include <optional>

#include <arenai_agent/agent.h>

#include "./heading_lead.h"
#include "./torch_agent.h"

namespace arenai::agent {

    // the game's deterministic agent, its turret driven through the heading lead
    class HeadingLeadAgent final : public AbstractAgent {
    public:
        HeadingLeadAgent(std::shared_ptr<AbstractTorchAgent> agent, float decision_seconds);

        std::vector<core::Action> act(const std::vector<core::State> &states) override;
        void load(const std::filesystem::path &agent_folder) override;

    private:
        std::shared_ptr<AbstractTorchAgent> agent;
        float decision_seconds;
        // sized by the first act
        std::optional<HeadingLead> lead;
    };

}// namespace arenai::agent

#endif//ARENAI_HEADING_LEAD_AGENT_H
