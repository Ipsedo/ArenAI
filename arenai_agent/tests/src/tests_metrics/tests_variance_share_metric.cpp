#include <gtest/gtest.h>
#include <metrics/variance_share_metric.h>

using namespace arenai;
using namespace arenai::agent;

TEST(VarianceShareMetric, IsTheVarianceRatioOverTheWindow) {
    VarianceShareMetric metric("share", 4);

    // pushed out of the window
    metric.add(100.f, -100.f);
    // parts: 1, -1, 1, -1 (variance 1); wholes: 2, -2, 2, -2 (variance 4)
    for (int i = 0; i < 4; i++) {
        const float sign = i % 2 == 0 ? 1.f : -1.f;
        metric.add(sign, 2.f * sign);
    }

    EXPECT_FLOAT_EQ(metric.compute_metric(), 0.25f);
}

TEST(VarianceShareMetric, IsZeroWhenTheWholeIsConstant) {
    VarianceShareMetric metric("share", 4);
    metric.add(1.f, 3.f);
    metric.add(-1.f, 3.f);
    EXPECT_FLOAT_EQ(metric.compute_metric(), 0.f);
}
