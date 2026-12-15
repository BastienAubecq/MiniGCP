#include <catch2/catch_test_macros.hpp>
#include <span>
#include "utils.hpp"

#define NO_MAIN
#include "Square.cpp"

using namespace std;
using namespace cp;


static void requireFeasible(Square const& square, span<int32_t const> position) {
    REQUIRE(position.size() == 2 * square.nSquares);
    for (uint32_t i = 0; i < square.nSquares; i++) {
        int32_t x = position[i];
        int32_t y = position[square.nSquares + i];
        REQUIRE(x >= 0);
        REQUIRE(y >= 0);
        REQUIRE(x + square.sizes[i] <= square.boardSize);
        REQUIRE(y + square.sizes[i] <= square.boardSize);
        for (uint32_t j = i + 1; j < square.nSquares; j++) {
            int32_t otherX = position[j];
            int32_t otherY = position[square.nSquares + j];
            REQUIRE((
                x + square.sizes[i] <= otherX ||
                otherX + square.sizes[j] <= x ||
                y + square.sizes[i] <= otherY ||
                otherY + square.sizes[j] <= y));
        }
    }
}


TEST_CASE("Square statistics", "[Square][example]") {
    Square square("../../data/Square/square5.txt");
    auto model = square.model();
    FirstFail strategy(model.variables, model.n);
    DFSSolver solver(model, strategy, testParams);
    solver.solve(noLimit, noLimit);
    SearchStatistics stats = solver.getStatistics();

    REQUIRE(stats.nSolutions == 4608);
    REQUIRE(stats.nNodes == 9223);
    REQUIRE(stats.nFailures == 4);
    REQUIRE(stats.stage == 1);
    requireFeasible(square, solver.getSolution());
}
