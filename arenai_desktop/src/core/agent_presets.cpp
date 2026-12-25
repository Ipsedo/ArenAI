#include "./agent_presets.h"

namespace arenai::desktop {

    std::vector<AgentPreset> agent_presets(const std::filesystem::path &resources_folder) {
        return {
            {.name = "PPO Liquid (dummy)",
             .algorithm = AiAlgorithm::PpoLiquid,
             .config = resources_folder / "trained_models" / "ppo_liquid" / "config.json",
             .folder = resources_folder / "trained_models" / "ppo_liquid" / "save_3"},
            {.name = "PPO Liquid (debug)",
             .algorithm = AiAlgorithm::PpoLiquid,
             .config =
                 resources_folder / "trained_models" / "ppo_liquid" / "save_19" / "config.json",
             .folder = resources_folder / "trained_models" / "ppo_liquid" / "save_19"},
        };
    }

}// namespace arenai::desktop
