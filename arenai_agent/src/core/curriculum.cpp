#include "./curriculum.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>
#include <string>

#include "../metrics/last_metric.h"

namespace arenai::agent {

    namespace {
        // |least-squares slope| of hit/shell against episode index
        float absolute_learning_progress(const std::deque<std::pair<long, float>> &bin) {
            const auto n = static_cast<double>(bin.size());

            double mean_t = 0.;
            double mean_x = 0.;
            for (const auto &[t, x]: bin) {
                mean_t += static_cast<double>(t);
                mean_x += static_cast<double>(x);
            }
            mean_t /= n;
            mean_x /= n;

            double covariance = 0.;
            double variance = 0.;
            for (const auto &[t, x]: bin) {
                const double centered_t = static_cast<double>(t) - mean_t;
                covariance += centered_t * (static_cast<double>(x) - mean_x);
                variance += centered_t * centered_t;
            }

            return variance > 0. ? static_cast<float>(std::abs(covariance / variance)) : 0.f;
        }
    }// namespace

    LearningProgressCurriculum::LearningProgressCurriculum(
        const float min_side, const float max_side, const int nb_bins, const int slope_window,
        const float uniform_proba, const std::uint64_t seed)
        : min_side(min_side), bin_width((max_side - min_side) / static_cast<float>(nb_bins)),
          slope_window(slope_window), uniform_proba(uniform_proba), bins(nb_bins),
          probabilities(nb_bins, 1.f / static_cast<float>(nb_bins)), nb_episodes(0), last_bin(0),
          rng(seed) {
        for (int b = 0; b < nb_bins; b++)
            probability_metrics.push_back(
                std::make_shared<LastMetric>("p_bin_" + std::to_string(b), 3));
    }

    float LearningProgressCurriculum::sample_side() {
        std::discrete_distribution<int> bin_distribution(
            probabilities.begin(), probabilities.end());
        last_bin = bin_distribution(rng);

        const float bin_start = min_side + static_cast<float>(last_bin) * bin_width;
        std::uniform_real_distribution side_distribution(bin_start, bin_start + bin_width);
        return side_distribution(rng);
    }

    void LearningProgressCurriculum::on_episode_end(const EpisodeShooting &shooting) {
        const long episode_index = nb_episodes++;

        if (shooting.nb_shells > 0) {
            auto &bin = bins[last_bin];
            bin.emplace_back(
                episode_index,
                static_cast<float>(shooting.nb_hits) / static_cast<float>(shooting.nb_shells));
            if (static_cast<int>(bin.size()) > slope_window) bin.pop_front();

            probabilities = bin_probabilities();
        }

        for (std::size_t b = 0; b < bins.size(); b++) probability_metrics[b]->add(probabilities[b]);
    }

    std::vector<float> LearningProgressCurriculum::bin_probabilities() const {
        const auto nb_bins = static_cast<float>(bins.size());
        const std::vector uniform(bins.size(), 1.f / nb_bins);

        if (std::ranges::any_of(bins, [this](const auto &bin) {
                return static_cast<int>(bin.size()) < slope_window;
            }))
            return uniform;

        std::vector<float> progress;
        std::ranges::transform(bins, std::back_inserter(progress), [](const auto &bin) {
            return absolute_learning_progress(bin);
        });
        const float sum_progress = std::accumulate(progress.begin(), progress.end(), 0.f);
        if (sum_progress <= 0.f) return uniform;

        std::vector<float> result;
        std::ranges::transform(progress, std::back_inserter(result), [&](const float alp) {
            return (1.f - uniform_proba) * alp / sum_progress + uniform_proba / nb_bins;
        });
        return result;
    }

    std::vector<std::shared_ptr<AbstractMetric>>
    LearningProgressCurriculum::get_csv_only_metrics() const {
        return probability_metrics;
    }

}// namespace arenai::agent
