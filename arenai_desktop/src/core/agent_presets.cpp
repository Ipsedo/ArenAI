#include "./agent_presets.h"

namespace arenai::desktop {

    std::vector<AgentPreset> agent_presets(const std::filesystem::path &resources_folder) {
        return {
            {.name = "PPO Liquid (debug model)",
             .algorithm = AiAlgorithm::PpoLiquid,
             .config = resources_folder / "trained_models" / "ppo_liquid" / "config.json",
             .folder = resources_folder / "trained_models" / "ppo_liquid" / "save_19"},
            {.name = "PPO Liquid - medium",
             .algorithm = AiAlgorithm::PpoLiquid,
             .config = resources_folder / "trained_models" / "ppo_liquid" / "config.json",
             .folder = resources_folder / "trained_models" / "ppo_liquid" / "save_33"},
        };
    }

}// namespace arenai::desktop
