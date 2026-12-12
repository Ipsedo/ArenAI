#ifndef ARENAI_TORCH_AGENT_H
#define ARENAI_TORCH_AGENT_H

#include <filesystem>

#include "./torch_types.h"

namespace arenai::agent {

    class AbstractTorchAgent {
    public:
        virtual ~AbstractTorchAgent() = default;

        virtual TorchAction act(const TorchState &state, bool sample) = 0;
        virtual void load(const std::filesystem::path &agent_folder) = 0;
    };

}// namespace arenai::agent

#endif//ARENAI_TORCH_AGENT_H
