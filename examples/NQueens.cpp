#include <iostream>
#include "MiniGCP.hpp"

using namespace std;
using namespace cp;


/**
 * @brief Get a model for an NQueens problem instance
 * @param n Number of queens
 */
static auto getNQueensModel(uint32_t n) {
    Constraints<
        AllDifferentFWC<IntBitsetPtr>,
        AllDifferentFWC<AddVec<IntBitsetPtr, Range>>,
        AllDifferentFWC<AddVec<NegVec<IntBitsetPtr>, Range>>
    > constraints;

    Allocator allocator;
    IntBitsetPtr variables(allocator, n, n);
    constraints.add(AllDifferentFWC(allocator, variables, n));
    constraints.add(AllDifferentFWC(allocator, variables + Range(), n));
    constraints.add(AllDifferentFWC(allocator, -variables + Range(), n));
    return Model(allocator, constraints, Satisfaction(), variables, n);
}


/**
 * @brief Get a model for an NQueens problem instance.
 * The problem is decomposed into binary constraints.
 * @param n Number of queens
 */
static auto getNQueensBinaryModel(uint32_t n) {
    Constraints<
        NotEqual<IntBitset, IntBitset>,
        NotEqual<Add<IntBitset, int32_t>, Add<IntBitset, int32_t>>
    > constraints;

    Allocator allocator;
    IntBitsetPtr variables(allocator, n, n);
    for (int32_t i = 0; i < n; i++) {
        for (int32_t j = 0; j < i; j++) {
            constraints.add(variables[i] != variables[j]);
            constraints.add(variables[i] + i != variables[j] + j);
            constraints.add(variables[i] - i != variables[j] - j);
        }
    }
    return Model(allocator, constraints, Satisfaction(), variables, n);
}


#ifndef NO_MAIN
int main(int argc, char const* const* argv) {
    if (argc < 2 || argc > 3) {
        cerr << "Arguments: number of queens, maximum number of solutions (optional)" << endl;
        return 1;
    }

    uint32_t n = std::stoi(argv[1]);
    uint32_t limit = argc == 3 ? std::stoi(argv[2]) : UINT32_MAX;
    auto model = getNQueensModel(n);
    FirstFail strategy(model.output, model.outputSize);
    DeviceParams<128> params(sycl::gpu_selector_v, 568);
    EPSSolver solver(model, strategy, params, 0.2f, 10000);
    solver.solve([=](SearchStatistics stats) { return stats.nSolutions >= limit; });

    cout << solver.getStatistics() << endl;
    for (int32_t s : solver.getSolution()) {
        cout << s << " ";
    }
    cout << endl;
}
#endif