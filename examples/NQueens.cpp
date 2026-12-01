#include <iostream>
#include "MiniGCP.hpp"

using namespace std;
using namespace cp;


/**
 * @brief Get a solver for an NQueens problem instance
 * @param n Number of queens
 * @param params Device parameters
 * @return The solver
 */
static auto getNQueensSolver(uint32_t n, IsDeviceParams auto params) {
    Model<
        AllDifferentFWC<IntBitsetPtr>,
        AllDifferentFWC<AddVec<IntBitsetPtr, Range>>,
        AllDifferentFWC<AddVec<NegVec<IntBitsetPtr>, Range>>
    > model;

    IntBitsetPtr variables(model, n, n);
    model.constraint(AllDifferentFWC(model, variables, n));
    model.constraint(AllDifferentFWC(model, variables + Range(), n));
    model.constraint(AllDifferentFWC(model, -variables + Range(), n));

    FirstFail strategy(variables, n);
    return EPSSolver(model, Satisfaction(), variables, n, strategy, params, 0.2f, 10000);
}


/**
 * @brief Get a solver for an NQueens problem instance.
 * The problem is decomposed into binary constraints.
 * @param n Number of queens
 * @param params Device parameters
 * @return The solver
 */
static auto getNQueensBinarySolver(uint32_t n, IsDeviceParams auto params) {
    Model<
        NotEqual<IntBitset, IntBitset>,
        NotEqual<Add<IntBitset, int32_t>, Add<IntBitset, int32_t>>
    > model;

    IntBitsetPtr variables(model, n, n);
    for (int32_t i = 0; i < n; i++) {
        for (int32_t j = 0; j < i; j++) {
            model.constraint(variables[i] != variables[j]);
            model.constraint(variables[i] + i != variables[j] + j);
            model.constraint(variables[i] - i != variables[j] - j);
        }
    }

    FirstFail strategy(variables, n);
    return EPSSolver(model, Satisfaction(), variables, n, strategy, params, 0.2f, 10000);
}


#ifndef NO_MAIN
int main(int argc, char const* const* argv) {
    if (argc < 2 || argc > 3) {
        cerr << "Arguments: number of queens, maximum number of solutions (optional)" << endl;
        return 1;
    }

    uint32_t n = std::stoi(argv[1]);
    uint32_t limit = argc == 3 ? std::stoi(argv[2]) : UINT32_MAX;
    DeviceParams<128> params(sycl::gpu_selector_v, 568);
    auto solver = getNQueensSolver(n, params);
    solver.solve([=](SearchStatistics stats) { return stats.nSolutions >= limit; });

    cout << solver.getStatistics() << endl;
    for (int32_t s : solver.getSolution()) {
        cout << s << " ";
    }
    cout << endl;
}
#endif