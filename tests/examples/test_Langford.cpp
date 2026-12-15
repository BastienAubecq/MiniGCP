#include <catch2/catch_test_macros.hpp>
#include <span>
#include <utility>
#include <vector>
#include "utils.hpp"

#define NO_MAIN
#include "Langford.cpp"

using namespace std;
using namespace cp;


static vector<int32_t> langfordSequence(Langford const& langford, span<int32_t const> starts) {
    REQUIRE(starts.size() == langford.n);
    vector<int32_t> sequence(langford.k * langford.n);
    for (uint32_t value = 0; value < langford.n; value++) {
        for (uint32_t copy = 0; copy < langford.k; copy++) {
            sequence[starts[value] + copy * (value + 2)] = value + 1;
        }
    }
    return sequence;
}

static void requireFeasible(uint32_t k, uint32_t n, span<int32_t const> sequence) {
    REQUIRE(sequence.size() == k * n);
    for (uint32_t value = 1; value <= n; value++) {
        vector<uint32_t> positions;
        for (uint32_t i = 0; i < sequence.size(); i++) {
            if (sequence[i] == static_cast<int32_t>(value)) positions.push_back(i);
        }
        REQUIRE(positions.size() == k);
        for (uint32_t copy = 1; copy < k; copy++) {
            REQUIRE(positions[copy] - positions[copy - 1] == value + 1);
        }
    }
}


TEST_CASE("Langford feasible", "[Langford][example]") {
    for (auto [k, n] : {pair{2u, 3u}, pair{2u, 4u}, pair{2u, 7u}, pair{2u, 8u}, pair{3u, 9u}}) {
        Langford langford(k, n);
        auto model = langford.model();
        FirstFail strategy(model.variables, model.n);
        DFSSolver solver(model, strategy, testParams);
        solver.solve(solutionLimit(1), noLimit);

        REQUIRE(solver.getStatistics().nSolutions == 1);
        requireFeasible(k, n, langfordSequence(langford, solver.getSolution()));
    }
}

TEST_CASE("Langford statistics", "[Langford][example]") {
    Langford langford(3, 9);
    auto model = langford.model();
    FirstFail strategy(model.variables, model.n);
    DFSSolver solver(model, strategy, testParams);
    solver.solve(noLimit, noLimit);
    SearchStatistics stats = solver.getStatistics();

    REQUIRE(stats.nSolutions == 6);
    REQUIRE(stats.nNodes == 1887);
    REQUIRE(stats.nFailures == 938);
    REQUIRE(stats.stage == 1);
    requireFeasible(langford.k, langford.n, langfordSequence(langford, solver.getSolution()));
}
