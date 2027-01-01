#include <campello_jepa/cem_planner.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace systems::leal::campello_jepa
{

    CemPlanner::CemPlanner(CemPlannerConfig config) : config_(std::move(config)), random_(config_.seed)
    {
        if (config_.horizon < 1 || config_.actionSize < 1 || config_.elites < 1 || config_.iterations < 1)
            throw std::invalid_argument("campello_jepa: CemPlanner's sizes have to be positive");
        if (config_.elites > config_.candidates)
            throw std::invalid_argument("campello_jepa: CemPlanner has more elites than candidates");
    }

    // Box-Muller. std::normal_distribution gives other values with each standard library.
    void CemPlanner::fillWithNoise(std::span<float> values)
    {
        if (config_.noise)
            return config_.noise(values);
        auto uniform = [&] { return (static_cast<double>(random_() >> 11) + 0.5) * 0x1p-53; }; // never 0
        for (std::size_t i = 0; i < values.size(); i += 2)
        {
            const double radius = std::sqrt(-2.0 * std::log(uniform()));
            const double angle = 2.0 * std::numbers::pi * uniform();
            values[i] = static_cast<float>(radius * std::cos(angle));
            if (i + 1 < values.size())
                values[i + 1] = static_cast<float>(radius * std::sin(angle));
        }
    }

    CemPlanner::Plan CemPlanner::plan(const CostFunction &cost, std::span<const float> start)
    {
        const std::size_t count = static_cast<std::size_t>(config_.candidates);
        const std::size_t elites = static_cast<std::size_t>(config_.elites);
        const std::size_t actionSize = static_cast<std::size_t>(config_.actionSize);
        const std::size_t size = static_cast<std::size_t>(config_.horizon) * actionSize;
        if (start.size() > size || start.size() % actionSize != 0)
            throw std::invalid_argument("campello_jepa: plan() can't start from more steps than the horizon, or parts");

        Plan plan;
        plan.actions.assign(start.begin(), start.end());
        plan.actions.resize(size, 0.0f);
        plan.deviation.assign(size, config_.initialDeviation);

        std::vector<float> candidates(count * size);
        std::vector<std::size_t> order(count);
        for (std::int64_t iteration = 0; iteration < config_.iterations; ++iteration)
        {
            fillWithNoise(candidates);
            // The first candidate is the plan so far.
            std::copy(plan.actions.begin(), plan.actions.end(), candidates.begin());
            for (std::size_t i = size; i < candidates.size(); ++i)
                candidates[i] = candidates[i] * plan.deviation[i % size] + plan.actions[i % size];

            std::vector<float> costs = cost(candidates);
            if (costs.size() != count)
                throw std::runtime_error("campello_jepa: plan() needs one cost for each candidate");
            for (float &value : costs)
                if (std::isnan(value))
                    value = std::numeric_limits<float>::infinity();

            std::iota(order.begin(), order.end(), std::size_t{0});
            std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(elites), order.end(),
                              [&](std::size_t a, std::size_t b) {
                                  return costs[a] != costs[b] ? costs[a] < costs[b] : a < b;
                              });

            for (std::size_t i = 0; i < size; ++i)
            {
                double sum = 0, squares = 0;
                for (std::size_t e = 0; e < elites; ++e)
                    sum += candidates[order[e] * size + i];
                const double mean = sum / static_cast<double>(elites);
                for (std::size_t e = 0; e < elites; ++e)
                {
                    const double difference = candidates[order[e] * size + i] - mean;
                    squares += difference * difference;
                }
                plan.actions[i] = static_cast<float>(mean);
                plan.deviation[i] = static_cast<float>(std::sqrt(squares / static_cast<double>(elites)));
            }
            double total = 0;
            for (std::size_t e = 0; e < elites; ++e)
                total += costs[order[e]];
            plan.cost = static_cast<float>(total / static_cast<double>(elites));
        }
        return plan;
    }

} // namespace systems::leal::campello_jepa
