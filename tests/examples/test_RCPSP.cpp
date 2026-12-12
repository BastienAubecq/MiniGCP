#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <vector>
#include "utils.hpp"

#define NO_MAIN
#include "RCPSP.cpp"


static void requireFeasible(RCPSP const& rcpsp, int32_t objective, std::span<int32_t const> solution) {
    REQUIRE(solution.size() == rcpsp.nActivities);
    REQUIRE(solution[0] == 0);
    int32_t m = 0;
    for (uint32_t i = 0; i < rcpsp.nActivities; i++) {
        REQUIRE(solution[i] >= 0);
        m = max(m, solution[i]);
    }
    REQUIRE(m == objective);

    // Check precedence constraints: s[u] + d[u] <= s[v]
    for (size_t k = 0; k < rcpsp.pred.size(); k++) {
        uint32_t u = rcpsp.pred[k];
        uint32_t v = rcpsp.succ[k];
        REQUIRE(solution[u] + rcpsp.durations[u] <= solution[v]);
    }

    // Check cumulative resource capacity at every time point t in [0, objective[
    for (uint32_t r = 0; r < rcpsp.nResources; r++) {
        for (int32_t t = 0; t < objective; t++) {
            int32_t load = 0;
            for (uint32_t i = 0; i < rcpsp.nActivities; i++) {
                if (rcpsp.durations[i] > 0 && solution[i] <= t && t < solution[i] + rcpsp.durations[i]) {
                    load += rcpsp.consumption(i, r);
                }
            }
            REQUIRE(load <= rcpsp.capacities[r]);
        }
    }
}


TEST_CASE("RCPSP feasible", "[RCPSP][example]") {
    for (uint32_t nAct = 10; nAct <= 50; nAct += 10) {
        RCPSP rcpsp(nAct, 4, nAct);
        auto model = rcpsp.model();
        MinFirst strategy(model.variables, model.n);
        DFSSolver solver(model, strategy, testParams);
        solver.solve([](SearchStatistics stats) {
            return stats.nSolutions > 0 && stats.nNodes >= 1000;
        }, noLimit);

        REQUIRE(solver.getStatistics().nSolutions > 0);
        requireFeasible(rcpsp, solver.getStatistics().objective, solver.getSolution());
    }
}

TEST_CASE("RCPSP statistics", "[RCPSP][example]") {
    RCPSP rcpsp("../../data/RCPSP/j30_1_1.rcp");
    auto model = rcpsp.model();
    MinFirst strategy(model.variables, model.n);
    DFSSolver solver(model, strategy, testParams);
    solver.solve(noLimit, noLimit);
    SearchStatistics stats = solver.getStatistics();

    REQUIRE(stats.nSolutions == 7);
    REQUIRE(stats.nNodes == 291);
    REQUIRE(stats.nFailures == 139);
    REQUIRE(stats.objective == 43);
    REQUIRE(stats.stage == 1);
    requireFeasible(rcpsp, stats.objective, solver.getSolution());
}


TEST_CASE("RCPSP_binary feasible", "[RCPSP_binary][example]") {
    for (uint32_t nAct = 10; nAct <= 50; nAct += 10) {
        RCPSP rcpsp(nAct, 4, nAct);
        auto model = rcpsp.model();
        MinFirst strategy(model.variables, model.n);
        DFSSolver solver(model, strategy, testParams);
        solver.solve([](SearchStatistics stats) {
            return stats.nSolutions > 0 && stats.nNodes >= 1000;
        }, noLimit);

        REQUIRE(solver.getStatistics().nSolutions > 0);
        requireFeasible(rcpsp, solver.getStatistics().objective, solver.getSolution());
    }
}

TEST_CASE("RCPSP_binary statistics", "[RCPSP_binary][example]") {
    RCPSP rcpsp("../../data/RCPSP/j30_1_1.rcp");
    auto model = rcpsp.model();
    MinFirst strategy(model.variables, model.n);
    DFSSolver solver(model, strategy, testParams);
    solver.solve(noLimit, noLimit);
    SearchStatistics stats = solver.getStatistics();

    REQUIRE(stats.nSolutions == 7);
    REQUIRE(stats.nNodes == 291);
    REQUIRE(stats.nFailures == 139);
    REQUIRE(stats.objective == 43);
    REQUIRE(stats.stage == 1);
    requireFeasible(rcpsp, stats.objective, solver.getSolution());
}