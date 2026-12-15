#include <catch2/catch_test_macros.hpp>
#include <span>
#include <string>
#include <vector>
#include "utils.hpp"

#define NO_MAIN
#include "BACP.cpp"

using namespace std;
using namespace cp;


static void requireFeasible(BACP const& bacp, span<int32_t const> period) {
    REQUIRE(period.size() == bacp.credits.size());
    vector<uint32_t> counts(bacp.nPeriods);
    vector<int32_t> loads(bacp.nPeriods);
    for (uint32_t c = 0; c < period.size(); c++) {
        REQUIRE(period[c] >= 0);
        REQUIRE(period[c] < bacp.nPeriods);
        counts[period[c]]++;
        loads[period[c]] += bacp.credits[c];
    }
    for (uint32_t p = 0; p < bacp.nPeriods; p++) {
        REQUIRE(counts[p] >= bacp.minCourses);
        REQUIRE(counts[p] <= bacp.maxCourses);
        REQUIRE(loads[p] >= bacp.minLoad);
        REQUIRE(loads[p] <= bacp.maxLoad);
    }
    for (auto [i, j] : bacp.prerequisites) {
        REQUIRE(period[i] < period[j]);
    }
}


TEST_CASE("BACP statistics", "[BACP][example]") {
    BACP bacp("../../data/BACP/bacp8.txt");
    auto model = bacp.model();
    FirstFail strategy(model.variables, model.n);
    DFSSolver solver(model, strategy, testParams);
    solver.solve(noLimit, noLimit);
    SearchStatistics stats = solver.getStatistics();

    REQUIRE(stats.nSolutions == 7);
    REQUIRE(stats.nNodes == 217);
    REQUIRE(stats.nFailures == 102);
    REQUIRE(stats.objective == 17);
    REQUIRE(stats.stage == 1);
    requireFeasible(bacp, solver.getSolution());
}