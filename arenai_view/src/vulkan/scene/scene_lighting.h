#ifndef ARENAI_VK_SCENE_LIGHTING_H
#define ARENAI_VK_SCENE_LIGHTING_H

#include <glm/glm.hpp>

namespace arenai::view {

    class Target;

    // the light of a frame, as its camera sees it
    struct SceneLighting {
        glm::vec3 sun_dir_view;    // unit, toward the sun
        glm::vec4 world_up;        // view space, camera height (w)
        glm::mat4 shadow_from_view;// view space -> map uv, depth
        const Target *shadow_map;  // nullptr: shadows off
    };

}// namespace arenai::view

#endif// ARENAI_VK_SCENE_LIGHTING_H
