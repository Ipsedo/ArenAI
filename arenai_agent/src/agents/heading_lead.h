#ifndef ARENAI_HEADING_LEAD_H
#define ARENAI_HEADING_LEAD_H

#include <vector>

#include <arenai_core/types.h>

#include "./torch_types.h"

namespace arenai::agent {

    // per tank, the turret heading jump not yet commanded (rad)
    class HeadingLead {
    public:
        HeadingLead(int nb_tanks, float decision_seconds);

        // network actions -> joysticks, the canon yaw rate carrying the pending jump
        std::vector<core::Action> actuate(const TorchAction &action);
        void reset(int tank);

    private:
        // turret yaw at full joystick over one decision (rad)
        float full_scale;
        std::vector<float> leads;
    };

}// namespace arenai::agent

#endif//ARENAI_HEADING_LEAD_H
