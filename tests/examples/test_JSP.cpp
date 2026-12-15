#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <span>
#include <vector>
#include "utils.hpp"

#define NO_MAIN
#include "JSP.cpp"

using namespace std;
using namespace cp;


static void requireFeasible(JSP const& jsp, int32_t makespan, span<int32_t const> starts) {
    REQUIRE(starts.size() == jsp.nJobs * jsp.nMachines);
    for (uint32_t job = 0; job < jsp.nJobs; job++) {
        for (uint32_t op = 1; op < jsp.nMachines; op++) {
            uint32_t previous = jsp.index(job, op - 1);
            uint32_t current = jsp.index(job, op);
            REQUIRE(starts[previous] + jsp.durations[previous] <= starts[current]);
        }
    }
    for (uint32_t machine = 0; machine < jsp.nMachines; machine++) {
        for (uint32_t i = 0; i < jsp.nJobs; i++) {
            uint32_t first = machine * jsp.nJobs + i;
            REQUIRE(starts[first] >= 0);
            REQUIRE(starts[first] + jsp.durations[first] <= makespan);
            for (uint32_t j = 0; j < i; j++) {
                uint32_t second = machine * jsp.nJobs + j;
                REQUIRE((
                    starts[first] + jsp.durations[first] <= starts[second] ||
                    starts[second] + jsp.durations[second] <= starts[first]));
            }
        }
    }
}

static char const* instances[] = {
    "../../data/JSP/ft6.txt",
    "../../data/JSP/ft10.txt",
    "../../data/JSP/uclouvain.txt",
    "../../data/JSP/tiny/jobshop-2-2-0",
    "../../data/JSP/tiny/jobshop-4-4-0",
    "../../data/JSP/small/jobshop-5-5-0",
    "../../data/JSP/small/jobshop-6-6-0",
    "../../data/JSP/small/jobshop-7-7-0",
    "../../data/JSP/medium/jobshop-8-8-0",
    "../../data/JSP/medium/jobshop-9-9-0",
    "../../data/JSP/big/jobshop-10-10-0",
    "../../data/JSP/big/jobshop-15-5-0"
};


TEST_CASE("JSP_binary feasible", "[JSP][example]") {
    for (char const* path : instances) {
        JSP jsp(path);
        auto model = jsp.binaryModel();
        FirstFail strategy(model.variables, model.n);
        DFSSolver solver(model, strategy, testParams);
        solver.solve([](SearchStatistics stats) {
            return stats.nSolutions > 0 && stats.nNodes >= 1000;
        }, noLimit);

        REQUIRE(solver.getStatistics().nSolutions > 0);
        requireFeasible(jsp, solver.getStatistics().objective, solver.getSolution());
    }
}

TEST_CASE("JSP_binary statistics", "[JSP][example]") {
    JSP rcpsp("../../data/JSP/tiny/jobshop-4-4-0");
    auto model = rcpsp.binaryModel();
    FirstFail strategy(model.variables, model.n);
    DFSSolver solver(model, strategy, testParams);
    solver.solve(noLimit, noLimit);
    SearchStatistics stats = solver.getStatistics();

    REQUIRE(stats.nSolutions == 4);
    REQUIRE(stats.nNodes == 205);
    REQUIRE(stats.nFailures == 99);
    REQUIRE(stats.objective == 67);
    REQUIRE(stats.stage == 1);
    requireFeasible(rcpsp, stats.objective, solver.getSolution());
}


TEST_CASE("JSP_cumulative feasible", "[JSP][example]") {
    for (char const* path : instances) {
        JSP jsp(path);
        auto model = jsp.cumulativeModel();
        MinFirst strategy(model.variables, model.n);
        DFSSolver solver(model, strategy, testParams);
        solver.solve([](SearchStatistics stats) {
            return stats.nSolutions > 0 && stats.nNodes >= 1000;
        }, noLimit);

        REQUIRE(solver.getStatistics().nSolutions > 0);
        requireFeasible(jsp, solver.getStatistics().objective, solver.getSolution());
    }
}

TEST_CASE("JSP_cumulative statistics", "[JSP][example]") {
    JSP rcpsp("../../data/JSP/tiny/jobshop-4-4-0");
    auto model = rcpsp.cumulativeModel();
    FirstFail strategy(model.variables, model.n);
    DFSSolver solver(model, strategy, testParams);
    solver.solve(noLimit, noLimit);
    SearchStatistics stats = solver.getStatistics();

    REQUIRE(stats.nSolutions == 4);
    REQUIRE(stats.nNodes == 219);
    REQUIRE(stats.nFailures == 106);
    REQUIRE(stats.objective == 67);
    REQUIRE(stats.stage == 1);
    requireFeasible(rcpsp, stats.objective, solver.getSolution());
}