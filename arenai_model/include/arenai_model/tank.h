#ifndef ARENAI_TANK_H
#define ARENAI_TANK_H

#include <map>
#include <memory>
#include <vector>

#include <glm/glm.hpp>

#include <arenai_controller/controller.h>
#include <arenai_view/camera.h>

#include "./item.h"

namespace arenai::model {

    struct ShellContactInfo {
        glm::vec3 fire_position;
        glm::vec3 current_position;
        // health actually removed from the touched item (0 on anything without health)
        float damages;
    };

    // a shell in flight: world position (m), velocity (m/s), seconds of life left
    struct ShellFlight {
        glm::vec3 position;
        glm::vec3 velocity;
        float remaining_seconds;
    };

    class Tank {
    public:
        virtual ~Tank() = default;

        virtual std::shared_ptr<view::AbstractCamera> get_camera() const = 0;
        virtual std::vector<std::shared_ptr<Item>> get_items() const = 0;
        virtual std::vector<std::shared_ptr<controller::Controller>> get_controllers() const = 0;

        virtual std::map<std::string, std::shared_ptr<Shape>> load_shell_shapes() const = 0;

        virtual bool is_dead() const = 0;

        // kills * 10 + hits landed on the other tanks, player and enemies alike
        virtual int get_score() const = 0;

        virtual std::shared_ptr<Item> get_chassis() const = 0;
        virtual std::shared_ptr<Item> get_canon() const = 0;
    };

    // a shell of the tank whose flight ended
    struct LandedShell {
        // rank among the shells its tank fired, 0 the first
        int fire_rank;
        // closest distance to an enemy over the flight (m)
        float miss_distance;
        bool has_hit;
    };

    struct RewardDetail {
        float hit = 0.f;
        float kill = 0.f;
        float received = 0.f;
        float death = 0.f;

        int nb_fired_shells = 0;
        std::vector<LandedShell> landed_shells;
    };

    class EnemyTank : virtual public Tank {
    public:
        // level cameras above the turret, turning with it, left to right around the canon heading
        virtual std::vector<std::shared_ptr<view::AbstractCamera>> get_panorama_cameras() const = 0;

        virtual float get_reward() const = 0;

        virtual RewardDetail get_last_reward_detail() const = 0;

        virtual std::vector<float> get_proprioception() const = 0;

        virtual float get_remaining_shells_ratio() const = 0;

        virtual float get_cooldown_ratio() const = 0;

        virtual bool get_can_fire() const = 0;

        virtual void tick(const std::vector<std::shared_ptr<EnemyTank>> &tanks) = 0;

        virtual bool consume_has_hit() = 0;
        virtual bool consume_has_kill() = 0;
        virtual bool consume_has_fire() = 0;

        virtual bool is_first_frame_dead() const = 0;
        virtual bool is_suicide() const = 0;

        virtual void on_death() = 0;

        virtual void leave_arena() = 0;

        virtual bool is_out_of_shells() const = 0;
        virtual bool has_shells_in_flight() const = 0;

        // a shell of this tank can still reach a living tank of tanks
        virtual bool can_still_hit(const std::vector<std::shared_ptr<EnemyTank>> &tanks) const = 0;
        // living, and reachable by the shell while driving at top speed
        virtual bool may_be_hit_by(const ShellFlight &shell) const = 0;
    };

    struct PlayerHits {
        int hits = 0;
        int kills = 0;
    };

    class PlayerTank : virtual public Tank {
    public:
        virtual PlayerHits consume_hits() = 0;
        virtual std::vector<ImpactInfo> consume_received_impacts() = 0;

        virtual void destroy() = 0;
    };

}// namespace arenai::model

#endif// ARENAI_TANK_H
