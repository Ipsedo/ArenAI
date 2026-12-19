#ifndef ARENAI_AGENT_HOST_CURRICULUM_H
#define ARENAI_AGENT_HOST_CURRICULUM_H

#include <cstdint>
#include <deque>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "../metrics/metric.h"
#include "./episode_shooting.h"

namespace arenai::agent {

    class LearningProgressCurriculum {
    public:
        // band b spans [band_edges[b], band_edges[b + 1]], m
        LearningProgressCurriculum(
            std::vector<float> band_edges, int nb_pairs, int slope_window, int plateau_window,
            float uniform_proba, std::uint64_t seed);

        // one distance per pair, m
        std::vector<float> sample_pair_distances();

        // one per pair, in the order of the last sample_pair_distances
        void on_episode_end(const std::vector<EpisodeShooting> &pair_shootings);

        std::vector<std::shared_ptr<AbstractMetric>> get_csv_only_metrics() const;

    private:
        bool frontier_plateaued() const;
        std::vector<float> bin_probabilities() const;

        // nb_bands + 1 distance edges
        std::vector<float> edges;
        int slope_window;
        int plateau_window;
        float uniform_proba;

        // per band: (episode index, pooled hit/shell) of its last max(slope, plateau) windows
        std::vector<std::deque<std::pair<long, float>>> bins;
        std::vector<float> probabilities;

        // index of the farthest open band
        int frontier;
        long nb_episodes;
        // band of each pair at the last sample
        std::vector<int> last_bins;

        std::mt19937 rng;

        std::vector<std::shared_ptr<AbstractMetric>> probability_metrics;
    };

}// namespace arenai::agent

#endif// ARENAI_AGENT_HOST_CURRICULUM_H
