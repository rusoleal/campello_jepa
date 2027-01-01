#pragma once

#include <cstdint>
#include <functional>
#include <random>
#include <span>
#include <vector>

namespace systems::leal::campello_jepa
{

    /**
     * @brief How a `CemPlanner` searches. The defaults are LeWorldModel's.
     */
    struct CemPlannerConfig
    {
        std::int64_t horizon = 5; ///< The steps of a plan.
        std::int64_t actionSize = 10;

        std::int64_t candidates = 300; ///< Action sequences tried in each iteration.
        std::int64_t elites = 30;      ///< The best ones, which the next iteration starts from.
        std::int64_t iterations = 30;

        float initialDeviation = 1.0f; ///< Of the first iteration's actions. Normalized actions have 1.
        std::uint64_t seed = 0;

        /**
         * @brief Fills its argument with normal random values (mean 0, deviation 1), for
         * [candidates, horizon, actionSize]. If empty, they're made from `seed`.
         */
        std::function<void(std::span<float>)> noise;
    };

    /**
     * @brief Plans with the cross-entropy method: tries random action sequences, and
     * then others that are close to the best ones, several times.
     *
     * It gives the same plans as the CEMSolver of stable-worldmodel, which
     * LeWorldModel's authors use, if it gets the same random values.
     *
     * It knows no model: the cost function does (see `LeWorldModel::goalCosts()`).
     */
    class CemPlanner
    {
    public:
        /**
         * @brief Gets action sequences, [candidates, horizon, actionSize], and returns
         * the cost of each, lower being better. One that isn't a number is the worst.
         */
        using CostFunction = std::function<std::vector<float>(std::span<const float> candidates)>;

        struct Plan
        {
            std::vector<float> actions;   ///< [horizon, actionSize]: the mean of the last elites.
            std::vector<float> deviation; ///< [horizon, actionSize]: theirs. Small if they agree.
            float cost = 0;               ///< The mean of theirs.
        };

        /// @throws std::invalid_argument if a size isn't positive, or there are more elites than candidates.
        explicit CemPlanner(CemPlannerConfig config);

        const CemPlannerConfig &config() const { return config_; }

        /**
         * @brief Searches for the actions with the lowest cost.
         * @param start [steps, actionSize], `steps` up to the horizon: where to start
         * searching; zeros from there on. To replan, pass the last plan without the
         * steps that were taken.
         * @throws std::invalid_argument if `start` has a wrong size, or
         * std::runtime_error if `cost` returns a wrong number of costs.
         */
        Plan plan(const CostFunction &cost, std::span<const float> start = {});

    private:
        void fillWithNoise(std::span<float> values);

        CemPlannerConfig config_;
        std::mt19937_64 random_;
    };

} // namespace systems::leal::campello_jepa
