#ifndef ARENAI_TESTS_EMPTY_AIM_MASK_H
#define ARENAI_TESTS_EMPTY_AIM_MASK_H

#include <tuple>

#include <core/aim_mask_labels.h>
#include <networks/aim_mask.h>

// no enemy in sight: zero labels, full weights, on the grid of a nb_blocks vision CNN
inline arenai::agent::AimMaskLabels empty_aim_mask(const int nb_tanks, const int nb_blocks) {
    const auto [rows, columns] = arenai::agent::aim_mask_grid(nb_blocks);
    return {
        .labels = torch::zeros({nb_tanks, rows, columns}),
        .weights = torch::ones({nb_tanks, rows, columns})};
}

#endif//ARENAI_TESTS_EMPTY_AIM_MASK_H
