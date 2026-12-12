#include "./heading_lead.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include <arenai_model/constants.h>

using namespace arenai;
using namespace arenai::agent;

namespace arenai::agent {

    namespace {
        constexpr float PI = std::numbers::pi_v<float>;

        // aim response: fine rates around zero
        float aim_response(const float action) { return action * action * action; }
    }// namespace

    HeadingLead::HeadingLead(const int nb_tanks, const float decision_seconds)
        : full_scale(model::ENEMY_TURRET_RADIAL_VELOCITY * decision_seconds), leads(nb_tanks, 0.f) {
    }

    std::vector<core::Action> HeadingLead::actuate(const TorchAction &action) {
        const auto batch_size = action.continuous_action.size(0);
        TORCH_CHECK(
            batch_size == static_cast<int64_t>(leads.size()), "HeadingLead: ", batch_size,
            " actions for ", leads.size(), " tanks");

        std::vector<core::Action> actions;
        actions.reserve(batch_size);

        const auto cont_cpu = action.continuous_action.cpu();
        const auto disc_cpu = action.discrete_action.cpu();
        auto cont_acc = cont_cpu.accessor<float, 2>();
        auto disc_acc = disc_cpu.accessor<float, 2>();

        for (int i = 0; i < batch_size; i++) {
            const float rate = aim_response(cont_acc[i][2]);
            leads[i] = std::remainder(leads[i] + PI * aim_response(cont_acc[i][4]), 2.f * PI);
            const float yaw = std::clamp(rate + leads[i] / full_scale, -1.f, 1.f);
            leads[i] -= full_scale * (yaw - rate);

            actions.push_back(
                {.left_joystick = {.x = cont_acc[i][0], .y = cont_acc[i][1]},
                 .right_joystick = {.x = yaw, .y = aim_response(cont_acc[i][3])},
                 .fire_button = controller::button(disc_acc[i][0] > 0.5f),
                 .zoom_button = controller::button(disc_acc[i][1] > 0.5f)});
        }

        return actions;
    }

    void HeadingLead::reset(const int tank) { leads[tank] = 0.f; }

}// namespace arenai::agent
