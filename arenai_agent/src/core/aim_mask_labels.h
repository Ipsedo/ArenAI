#ifndef ARENAI_AIM_MASK_LABELS_H
#define ARENAI_AIM_MASK_LABELS_H

#include <optional>
#include <vector>

#include <glm/glm.hpp>
#include <torch/torch.h>

#include "./train_environment.h"

namespace arenai::agent {

    struct AimMaskLabels {
        // [N, rows, columns]
        torch::Tensor labels;
        torch::Tensor weights;
    };

    // footprint of a tank centred at centre (world), nullopt behind the camera or outside the frame
    std::optional<ViewSighting>
    view_sighting(const glm::mat4 &view_projection, const glm::vec3 &centre, bool in_sight);

    // dead tank: zero weights
    AimMaskLabels aim_mask_labels(
        const std::vector<std::optional<std::vector<ViewSighting>>> &sightings, int rows,
        int columns);

}// namespace arenai::agent

#endif//ARENAI_AIM_MASK_LABELS_H
