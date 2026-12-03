#include <catch2/catch_test_macros.hpp>
#include <cstdlib>
#include "utils.hpp"

#define NO_MAIN
#include "NQueens.cpp"


static void requireFeasible(uint32_t n, span<int32_t const> solution) {
    REQUIRE(solution.size() == n);
    for (uint32_t i = 0; i < n; i++) {
        REQUIRE(solution[i] >= 0);
        REQUIRE(solution[i] < n);
        for (uint32_t j = i + 1; j < n; j++) {
            REQUIRE(solution[i] != solution[j]);
            REQUIRE(std::abs(solution[i] - solution[j]) != static_cast<int32_t>(j - i));
        }
    }
}


TEST_CASE("NQueens feasible", "[NQueens][example]") {
    for (uint32_t n = 10; n <= 50; n += 10) {
        auto model = getNQueensModel(n);
        FirstFail strategy(model.output, model.outputSize);
        DFSSolver solver(model, strategy, testParams);
        solver.solve(firstSolution);

        REQUIRE(solver.getStatistics().nSolutions == 1);
        requireFeasible(n, solver.getSolution());
    }
}

TEST_CASE("NQueens statistics", "[NQueens][example]") {
    auto model = getNQueensModel(12);
    FirstFail strategy(model.output, model.outputSize);
    DFSSolver solver(model, strategy, testParams);
    solver.solve(noLimit);
    SearchStatistics stats = solver.getStatistics();

    REQUIRE(stats.nSolutions == 14200);
    REQUIRE(stats.nNodes == 232163);
    REQUIRE(stats.nFailures == 101882);
    REQUIRE(stats.completed);
    requireFeasible(12, solver.getSolution());
}


TEST_CASE("NQueens_binary feasible", "[NQueens_binary][example]") {
    for (uint32_t n = 10; n <= 50; n += 10) {
        auto model = getNQueensBinaryModel(n);
        FirstFail strategy(model.output, model.outputSize);
        DFSSolver solver(model, strategy, testParams);
        solver.solve(firstSolution);
        solver.solve(firstSolution);

        REQUIRE(solver.getStatistics().nSolutions == 1);
        requireFeasible(n, solver.getSolution());
    }
}

TEST_CASE("NQueens_binary statistics", "[NQueens_binary][example]") {
    auto model = getNQueensBinaryModel(12);
    FirstFail strategy(model.output, model.outputSize);
    DFSSolver solver(model, strategy, testParams);
    solver.solve(noLimit);
    SearchStatistics stats = solver.getStatistics();

    REQUIRE(stats.nSolutions == 14200);
    REQUIRE(stats.nNodes == 232163);
    REQUIRE(stats.nFailures == 101882);
    REQUIRE(stats.completed);
    requireFeasible(12, solver.getSolution());
}