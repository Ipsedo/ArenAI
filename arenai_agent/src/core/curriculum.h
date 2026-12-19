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
        LearningProgressCurriculum(
            float min_side, float max_side, int nb_bins, int slope_window, int opening_window,
            float uniform_proba, std::uint64_t seed);

        float sample_side();

        void on_episode_end(const EpisodeShooting &shooting);

        std::vector<std::shared_ptr<AbstractMetric>> get_csv_only_metrics() const;

    private:
        bool peeked_bin_rising() const;
        std::vector<float> bin_probabilities() const;

        // nb_bins + 1 side edges
        std::vector<float> edges;
        int slope_window;
        int opening_window;
        float uniform_proba;

        // per bin: (episode index, hit/shell) of its last max(slope_window, opening_window)
        std::vector<std::deque<std::pair<long, float>>> bins;
        std::vector<float> probabilities;

        // index of the farthest open bin; the next one, when it exists, is peeked
        int frontier;
        long nb_episodes;
        int last_bin;

        std::mt19937 rng;

        std::vector<std::shared_ptr<AbstractMetric>> probability_metrics;
    };

}// namespace arenai::agent

#endif// ARENAI_AGENT_HOST_CURRICULUM_H
