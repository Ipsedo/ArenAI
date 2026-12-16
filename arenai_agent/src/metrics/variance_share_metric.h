#ifndef ARENAI_AGENT_HOST_VARIANCE_SHARE_METRIC_H
#define ARENAI_AGENT_HOST_VARIANCE_SHARE_METRIC_H

#include "./metric.h"

namespace arenai::agent {

    // Var(part) / Var(whole) over the window
    class VarianceShareMetric final : public AbstractMetric {
    public:
        VarianceShareMetric(const std::string &name, int window_size);

        void add(float part, float whole);

    protected:
        float compute_metric_impl(const std::vector<float> &parts) override;

    private:
        int window_size;
        std::vector<float> wholes;
    };

}// namespace arenai::agent

#endif//ARENAI_AGENT_HOST_VARIANCE_SHARE_METRIC_H
