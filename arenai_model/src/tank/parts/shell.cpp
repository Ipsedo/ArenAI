#include "./shell.h"

#include <Jolt/Physics/Body/BodyInterface.h>

#include "../../jolt_engine.h"

using namespace arenai;
using namespace arenai::model;

namespace arenai::model {

    std::shared_ptr<Shape>
    ShellItem::load_shape(const std::shared_ptr<utils::AbstractResourceFileReader> &file_reader) {
        return std::make_shared<ObjShape>(file_reader, std::filesystem::path("obj") / "cone.obj");
    }

    ShellItem::ShellItem(
        JoltPhysicEngine &engine,
        const std::shared_ptr<utils::AbstractResourceFileReader> &file_reader, const glm::vec3 pos,
        const glm::quat rot, const glm::vec3 scale, const float mass,
        const float wanted_frame_frequency,
        const std::function<void(const ShellItem *, glm::vec3, glm::vec3, float, Item *)>
            &contact_callback)
        : LifeItem(1), ConvexItem(NAME, engine, load_shape(file_reader), pos, scale, mass, rot),
          contact_callback(contact_callback),
          nb_frames_alive(static_cast<int>(20.f / wanted_frame_frequency)),
          frame_seconds(wanted_frame_frequency), start_pos(pos) {
        engine.get_body_interface().SetMotionQuality(
            get_body()->GetID(), JPH::EMotionQuality::LinearCast);
    }

    void ShellItem::on_contact(Item *other) {
        if (is_dead()) return;

        const ImpactInfo impact{
            .fire_position = get_fire_position(),
            .impact_position = get_current_position(),
            .damages = 1.f};

        float dealt = 0.f;
        if (const auto t = dynamic_cast<LifeItem *>(other)) dealt = t->receive_damages(impact);
        receive_damages(impact);

        Item::on_contact(other);

        contact_callback(this, get_fire_position(), get_current_position(), dealt, other);

        if (is_dead()) destroy();
    }

    void ShellItem::tick() {
        ConvexItem::tick();

        nb_frames_alive--;

        if (nb_frames_alive <= 0) destroy();
    }

    glm::vec3 ShellItem::get_fire_position() const { return start_pos; }

    glm::vec3 ShellItem::get_current_position() {
        return {get_model_matrix() * glm::vec4(glm::vec3(0.f), 1.f)};
    }

    ShellFlight ShellItem::flight() {
        const auto velocity = get_body()->GetLinearVelocity();
        return {
            .position = get_current_position(),
            .velocity = glm::vec3(velocity.GetX(), velocity.GetY(), velocity.GetZ()),
            .remaining_seconds = static_cast<float>(nb_frames_alive) * frame_seconds};
    }

}// namespace arenai::model
