#include "./curriculum.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>
#include <ranges>
#include <string>
#include <utility>

#include "../metrics/last_metric.h"

namespace arenai::agent {

    namespace {
        // least-squares slope of hit/shell against episode index over the last nb_last episodes
        float slope(const std::deque<std::pair<long, float>> &bin, const int nb_last) {
            const auto first = bin.end() - std::min<std::ptrdiff_t>(nb_last, std::ssize(bin));
            const auto n = static_cast<double>(std::distance(first, bin.end()));

            double mean_t = 0.;
            double mean_x = 0.;
            for (auto it = first; it != bin.end(); ++it) {
                mean_t += static_cast<double>(it->first);
                mean_x += static_cast<double>(it->second);
            }
            mean_t /= n;
            mean_x /= n;

            double covariance = 0.;
            double variance = 0.;
            for (auto it = first; it != bin.end(); ++it) {
                const double centered_t = static_cast<double>(it->first) - mean_t;
                covariance += centered_t * (static_cast<double>(it->second) - mean_x);
                variance += centered_t * centered_t;
            }

            return variance > 0. ? static_cast<float>(covariance / variance) : 0.f;
        }
    }// namespace

    LearningProgressCurriculum::LearningProgressCurriculum(
        std::vector<float> band_edges, const int nb_pairs, const int slope_window,
        const int plateau_window, const float uniform_proba, const std::uint64_t seed)
        : edges(std::move(band_edges)), slope_window(slope_window), plateau_window(plateau_window),
          uniform_proba(uniform_proba), bins(edges.size() - 1), probabilities(bins.size(), 0.f),
          frontier(0), nb_episodes(0), last_bins(nb_pairs, 0), rng(seed) {
        probabilities[0] = 1.f;
        for (std::size_t b = 0; b < bins.size(); b++)
            probability_metrics.push_back(
                std::make_shared<LastMetric>("p_band_" + std::to_string(b), 3));
    }

    std::vector<float> LearningProgressCurriculum::sample_pair_distances() {
        std::discrete_distribution<int> bin_distribution(
            probabilities.begin(), probabilities.end());

        std::vector<float> distances;
        distances.reserve(last_bins.size());
        for (int &bin: last_bins) {
            bin = bin_distribution(rng);
            std::uniform_real_distribution distance_distribution(edges[bin], edges[bin + 1]);
            distances.push_back(distance_distribution(rng));
        }
        return distances;
    }

    void
    LearningProgressCurriculum::on_episode_end(const std::vector<EpisodeShooting> &pair_shootings) {
        const long episode_index = nb_episodes++;

        // the pairs of one band pooled: one hit/shell per band played this episode
        std::vector<EpisodeShooting> band_shootings(bins.size(), {.nb_hits = 0, .nb_shells = 0});
        for (std::size_t p = 0; p < pair_shootings.size(); p++) {
            band_shootings[last_bins[p]].nb_hits += pair_shootings[p].nb_hits;
            band_shootings[last_bins[p]].nb_shells += pair_shootings[p].nb_shells;
        }

        bool has_shot = false;
        for (std::size_t b = 0; b < bins.size(); b++) {
            if (band_shootings[b].nb_shells == 0) continue;
            has_shot = true;

            auto &bin = bins[b];
            bin.emplace_back(
                episode_index, static_cast<float>(band_shootings[b].nb_hits)
                                   / static_cast<float>(band_shootings[b].nb_shells));
            if (static_cast<int>(bin.size()) > std::max(slope_window, plateau_window))
                bin.pop_front();
        }

        if (has_shot) {
            if (frontier_plateaued()) frontier++;
            probabilities = bin_probabilities();
        }

        for (std::size_t b = 0; b < bins.size(); b++) probability_metrics[b]->add(probabilities[b]);
    }

    bool LearningProgressCurriculum::frontier_plateaued() const {
        const auto &bin = bins[frontier];
        return frontier < static_cast<int>(bins.size()) - 1
               && static_cast<int>(bin.size()) >= plateau_window
               && slope(bin, plateau_window) <= 0.f;
    }

    std::vector<float> LearningProgressCurriculum::bin_probabilities() const {
        const auto open_bins = bins | std::views::take(frontier + 1);
        const auto nb_open = static_cast<float>(frontier + 1);

        std::vector result(bins.size(), 0.f);
        const auto uniform = [&] {
            std::fill_n(result.begin(), frontier + 1, 1.f / nb_open);
            return result;
        };

        if (std::ranges::any_of(open_bins, [this](const auto &bin) {
                return static_cast<int>(bin.size()) < slope_window;
            }))
            return uniform();

        std::vector<float> progress;
        std::ranges::transform(open_bins, std::back_inserter(progress), [this](const auto &bin) {
            return std::abs(slope(bin, slope_window));
        });
        const float sum_progress = std::accumulate(progress.begin(), progress.end(), 0.f);
        if (sum_progress <= 0.f) return uniform();

        std::ranges::transform(progress, result.begin(), [&](const float alp) {
            return (1.f - uniform_proba) * alp / sum_progress + uniform_proba / nb_open;
        });
        return result;
    }

    std::vector<std::shared_ptr<AbstractMetric>>
    LearningProgressCurriculum::get_csv_only_metrics() const {
        return probability_metrics;
    }

}// namespace arenai::agent
