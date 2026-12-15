#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <span>
#include <vector>
#include "utils.hpp"

#define NO_MAIN
#include "Golomb.cpp"

using namespace std;
using namespace cp;


static void requireFeasible(uint32_t nMarks, span<int32_t const> marks) {
    REQUIRE(marks.size() == nMarks);
    REQUIRE(marks[0] == 0);
    for (uint32_t i = 1; i < nMarks; i++) {
        REQUIRE(marks[i - 1] < marks[i]);
    }
    vector<int32_t> distances;
    for (uint32_t i = 0; i < nMarks; i++) {
        for (uint32_t j = i + 1; j < nMarks; j++) {
            distances.push_back(marks[j] - marks[i]);
        }
    }
    sort(distances.begin(), distances.end());
    REQUIRE(adjacent_find(distances.begin(), distances.end()) == distances.end());
}


TEST_CASE("Golomb feasible", "[Golomb][example]") {
    for (uint32_t nMarks = 2; nMarks <= 10; nMarks++) {
        Golomb golomb(nMarks);
        auto model = golomb.model();
        FirstFail strategy(model.variables, model.n);
        DFSSolver solver(model, strategy, testParams);
        solver.solve([](SearchStatistics stats) {
            return stats.nSolutions > 0 && stats.nNodes >= 1000;
        }, noLimit);

        REQUIRE(solver.getStatistics().nSolutions > 0);
        requireFeasible(nMarks, solver.getSolution());
    }
}

TEST_CASE("Golomb statistics", "[Golomb][example]") {
    Golomb golomb(6);
    auto model = golomb.model();
    FirstFail strategy(model.variables, model.n);
    DFSSolver solver(model, strategy, testParams);
    solver.solve(noLimit, noLimit);
    SearchStatistics stats = solver.getStatistics();

    REQUIRE(stats.nSolutions == 3);
    REQUIRE(stats.nNodes == 363);
    REQUIRE(stats.nFailures == 179);
    REQUIRE(stats.objective == 17);
    REQUIRE(stats.stage == 1);
    requireFeasible(6, solver.getSolution());
}
