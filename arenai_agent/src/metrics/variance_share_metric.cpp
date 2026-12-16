#include "./variance_share_metric.h"

#include <numeric>

namespace arenai::agent {

    namespace {
        float variance(const std::vector<float> &values) {
            if (values.empty()) return 0.f;
            const float size = static_cast<float>(values.size());
            const float mean = std::accumulate(values.begin(), values.end(), 0.f) / size;
            return std::accumulate(
                       values.begin(), values.end(), 0.f,
                       [mean](const float acc, const float value) {
                           return acc + (value - mean) * (value - mean);
                       })
                   / size;
        }
    }// namespace

    VarianceShareMetric::VarianceShareMetric(const std::string &name, const int window_size)
        : AbstractMetric(name, window_size, 3), window_size(window_size) {}

    void VarianceShareMetric::add(const float part, const float whole) {
        wholes.push_back(whole);
        while (wholes.size() > window_size) wholes.erase(wholes.begin());
        AbstractMetric::add(part);
    }

    float VarianceShareMetric::compute_metric_impl(const std::vector<float> &parts) {
        const float whole_variance = variance(wholes);
        return whole_variance > 0.f ? variance(parts) / whole_variance : 0.f;
    }

}// namespace arenai::agent
