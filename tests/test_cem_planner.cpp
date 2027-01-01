// The planner without a model. test_le_world_model.cpp compares it with PyTorch.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <campello_jepa/cem_planner.hpp>

using systems::leal::campello_jepa::CemPlanner;
using systems::leal::campello_jepa::CemPlannerConfig;

namespace
{
    const std::vector<float> kTarget = {0.5f, -1.5f, 2.0f, 0.0f, 1.0f, -0.25f};

    CemPlannerConfig smallConfig()
    {
        CemPlannerConfig config;
        config.horizon = 3;
        config.actionSize = 2;
        return config;
    }

    // How far each candidate is from the target
    std::vector<float> distances(std::span<const float> candidates)
    {
        std::vector<float> costs(candidates.size() / kTarget.size());
        for (std::size_t i = 0; i < candidates.size(); ++i)
            costs[i / kTarget.size()] += std::pow(candidates[i] - kTarget[i % kTarget.size()], 2.0f);
        return costs;
    }
} // namespace

TEST(CemPlanner, FindsTheBestActions)
{
    const CemPlanner::Plan plan = CemPlanner(smallConfig()).plan(distances);
    ASSERT_EQ(plan.actions.size(), kTarget.size());
    for (std::size_t i = 0; i < kTarget.size(); ++i)
    {
        EXPECT_NEAR(plan.actions[i], kTarget[i], 1e-3f) << "at " << i;
        EXPECT_LT(plan.deviation[i], 1e-3f) << "at " << i;
    }
    EXPECT_LT(plan.cost, 1e-5f);
}

TEST(CemPlanner, MakesNormalNoise)
{
    CemPlannerConfig config = smallConfig();
    config.candidates = 20001;
    config.elites = config.iterations = 1;
    config.initialDeviation = 2;
    double sum = 0, squares = 0, fourths = 0;
    std::size_t count = 0;
    CemPlanner(config).plan([&](std::span<const float> candidates) {
        for (float value : candidates.subspan(6)) // without the first, which is the start
        {
            sum += value;
            squares += value * value;
            fourths += std::pow(value, 4);
            ++count;
        }
        return std::vector<float>(candidates.size() / 6);
    });
    EXPECT_NEAR(sum / count, 0, 0.03);
    EXPECT_NEAR(squares / count, 4, 0.1);
    EXPECT_NEAR(fourths / count, 48, 3); // 3 deviation^4, if normal
}

TEST(CemPlanner, SameSeedSamePlan)
{
    CemPlannerConfig config = smallConfig();
    config.iterations = 2;
    const std::vector<float> first = CemPlanner(config).plan(distances).actions;
    EXPECT_EQ(CemPlanner(config).plan(distances).actions, first);
    config.seed = 1;
    EXPECT_NE(CemPlanner(config).plan(distances).actions, first);
}

TEST(CemPlanner, StartsFromAnEarlierPlan)
{
    CemPlannerConfig config = smallConfig();
    config.iterations = 1;
    const std::vector<float> start = {7, 8, 9, 10};
    std::vector<float> first;
    CemPlanner(config).plan(
        [&](std::span<const float> candidates) {
            first.assign(candidates.begin(), candidates.begin() + 6);
            return distances(candidates);
        },
        start);
    EXPECT_EQ(first, (std::vector<float>{7, 8, 9, 10, 0, 0}));
}

TEST(CemPlanner, AvoidsCostsThatAreNotNumbers)
{
    const CemPlanner::Plan plan = CemPlanner(smallConfig()).plan([](std::span<const float> candidates) {
        std::vector<float> costs = distances(candidates);
        for (std::size_t i = 1; i < costs.size(); i += 2)
            costs[i] = std::numeric_limits<float>::quiet_NaN();
        return costs;
    });
    for (std::size_t i = 0; i < kTarget.size(); ++i)
        EXPECT_NEAR(plan.actions[i], kTarget[i], 1e-2f) << "at " << i;
}

TEST(CemPlanner, RejectsWrongSizes)
{
    auto with = [](auto change) {
        CemPlannerConfig config = smallConfig();
        change(config);
        return config;
    };
    EXPECT_THROW(CemPlanner(with([](auto &c) { c.horizon = 0; })), std::invalid_argument);
    EXPECT_THROW(CemPlanner(with([](auto &c) { c.actionSize = 0; })), std::invalid_argument);
    EXPECT_THROW(CemPlanner(with([](auto &c) { c.elites = 0; })), std::invalid_argument);
    EXPECT_THROW(CemPlanner(with([](auto &c) { c.iterations = 0; })), std::invalid_argument);
    EXPECT_THROW(CemPlanner(with([](auto &c) { c.candidates = 29; })), std::invalid_argument);

    CemPlanner planner(smallConfig());
    EXPECT_THROW(planner.plan(distances, std::vector<float>(3)), std::invalid_argument);
    EXPECT_THROW(planner.plan(distances, std::vector<float>(8)), std::invalid_argument);
    EXPECT_THROW(planner.plan([](auto) { return std::vector<float>(299); }), std::runtime_error);
}
