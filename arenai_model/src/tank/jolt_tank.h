#ifndef ARENAI_JOLT_TANK_H
#define ARENAI_JOLT_TANK_H

#include <functional>

#include <arenai_model/tank.h>

#include "../jolt_item.h"

namespace arenai::model {

    class JoltPhysicEngine;
    class CanonItem;
    class GunLaying;
    class ShellItem;

    class JoltTank : virtual public Tank {
    public:
        JoltTank(
            JoltPhysicEngine &engine,
            const std::shared_ptr<utils::AbstractResourceFileReader> &file_reader,
            const std::string &tank_prefix_name, glm::vec3 chassis_pos,
            float wanted_frame_frequency, float aim_turret_rad_per_second,
            float aim_canon_rad_per_second,
            const std::function<void(const ShellItem *, const ShellContactInfo &, Item *)>
                &on_contact_callback,
            const std::function<void(const std::shared_ptr<ShellItem> &)> &on_shell_fired_callback =
                [](const std::shared_ptr<ShellItem> &) {},
            const std::function<bool()> &can_fire_callback = [] { return true; });

        std::shared_ptr<view::AbstractCamera> get_camera() const override;
        std::vector<std::shared_ptr<Item>> get_items() const override;
        std::vector<std::shared_ptr<controller::Controller>> get_controllers() const override;
        std::map<std::string, std::shared_ptr<Shape>> load_shell_shapes() const override;
        bool is_dead() const override;
        std::vector<ImpactInfo> consume_received_impacts() const;
        std::shared_ptr<Item> get_chassis() const override;
        std::shared_ptr<Item> get_canon() const override;

        ~JoltTank() override;

    protected:
        void remove_constraints_from_engine() const;
        void kill_life_items() const;
        std::vector<LifeItem *> get_life_items() const;
        std::vector<JPH::BodyID> get_body_ids() const;
        // the shell enters, within seconds, the disc this tank can cover at top speed
        bool is_within_reach(const ShellFlight &shell, float seconds) const;
        JoltPhysicEngine &engine;

    private:
        std::string name;
        std::shared_ptr<view::AbstractCamera> camera;
        std::vector<std::shared_ptr<Item>> items;
        std::vector<std::shared_ptr<JoltItem>> jolt_items;
        std::vector<std::shared_ptr<controller::Controller>> controllers;
        std::vector<LifeItem *> life_items;
        std::shared_ptr<Item> chassis;
        std::shared_ptr<Item> canon;
        std::shared_ptr<GunLaying> gun_laying;
        std::shared_ptr<utils::AbstractResourceFileReader> file_reader;

        // m/s: wheel motor target times wheel radius
        float top_speed;
        // m: farthest horizontal point of any part from the chassis centre
        float reach_radius;

        void lay_gun_on_canon() const;
    };

}// namespace arenai::model

#endif// ARENAI_JOLT_TANK_H
