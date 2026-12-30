#ifndef ARENAI_SPAWN_AREA_H
#define ARENAI_SPAWN_AREA_H

#include <glm/glm.hpp>

namespace arenai::core {

    // world units: the rectangle the tanks are drawn in
    struct SpawnArea {
        // (x, z)
        glm::vec2 center;
        float width;
        float height;
    };

}// namespace arenai::core

#endif// ARENAI_SPAWN_AREA_H
