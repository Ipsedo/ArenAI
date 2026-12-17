#ifndef ARENAI_SHELL_H
#define ARENAI_SHELL_H

#include <functional>

#include <arenai_model/tank.h>
#include <arenai_utils/file_reader.h>

#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/quaternion.hpp>

#include "../../items/convex.h"

namespace arenai::model {

    class ShellItem final : public LifeItem, public ConvexItem {
    public:
        static std::shared_ptr<Shape>
        load_shape(const std::shared_ptr<utils::AbstractResourceFileReader> &file_reader);

        ShellItem(
            JoltPhysicEngine &engine,
            const std::shared_ptr<utils::AbstractResourceFileReader> &file_reader, glm::vec3 pos,
            glm::quat rot, glm::vec3 scale, float mass, float wanted_frame_frequency,
            const std::function<void(const ShellItem *, glm::vec3, glm::vec3, float, Item *)>
                &contact_callback = [](const ShellItem *, glm::vec3, glm::vec3, float, Item *) {});

        void on_contact(Item *other) override;

        static constexpr std::string NAME = "shell_item";

        void tick() override;

        glm::vec3 get_fire_position() const;
        glm::vec3 get_current_position();

        ShellFlight flight();

    private:
        std::function<void(const ShellItem *, glm::vec3, glm::vec3, float, Item *)>
            contact_callback;
        int nb_frames_alive;
        // seconds per tick
        float frame_seconds;

        glm::vec3 start_pos;
    };

}// namespace arenai::model

#endif// ARENAI_SHELL_H
