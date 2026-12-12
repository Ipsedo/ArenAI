#ifndef ARENAI_TESTS_HEADING_LEAD_H
#define ARENAI_TESTS_HEADING_LEAD_H

#include <gtest/gtest.h>

class HeadingLeadTest : public testing::Test {};

typedef int BatchSize;

class HeadingLeadParamTest : public testing::TestWithParam<BatchSize> {};

#endif//ARENAI_TESTS_HEADING_LEAD_H
