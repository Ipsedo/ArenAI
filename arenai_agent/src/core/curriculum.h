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
            float min_side, float max_side, int nb_bins, int slope_window, float uniform_proba,
            std::uint64_t seed);

        float sample_side();

        void on_episode_end(const EpisodeShooting &shooting);

        std::vector<std::shared_ptr<AbstractMetric>> get_csv_only_metrics() const;

    private:
        std::vector<float> bin_probabilities() const;

        float min_side;
        float bin_width;
        int slope_window;
        float uniform_proba;

        // per bin: (episode index, hit/shell) of its last slope_window episodes
        std::vector<std::deque<std::pair<long, float>>> bins;
        std::vector<float> probabilities;

        long nb_episodes;
        int last_bin;

        std::mt19937 rng;

        std::vector<std::shared_ptr<AbstractMetric>> probability_metrics;
    };

}// namespace arenai::agent

#endif// ARENAI_AGENT_HOST_CURRICULUM_H
