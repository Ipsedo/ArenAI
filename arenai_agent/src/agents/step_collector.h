#ifndef ARENAI_STEP_COLLECTOR_H
#define ARENAI_STEP_COLLECTOR_H

#include "../core/aim_mask_labels.h"
#include "./torch_types.h"

namespace arenai::agent {

    class AbstractStepCollector {
    public:
        virtual ~AbstractStepCollector() = default;

        // enemy mask of the vision about to be acted on
        virtual void on_aim_mask(const AimMaskLabels &labels) = 0;

        virtual void on_transition(
            const torch::Tensor &rewards, const torch::Tensor &done,
            const torch::Tensor &truncated) = 0;

        virtual void on_episode_end(const TorchState &final_state) = 0;
    };

}// namespace arenai::agent

#endif//ARENAI_STEP_COLLECTOR_H
