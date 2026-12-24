#include <iostream>
#include "MiniGCP.hpp"

using namespace std;
using namespace cp;


/**
 * @brief NQueens problem
 * https://www.csplib.org/Problems/prob054/
 */
class NQueens {
public:
    uint32_t n;

    explicit NQueens(uint32_t n) : n(n) {}

    /**
     * @brief Get a CP model for the NQueens instance
     */
    auto model() const {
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

        FirstFail branching(variables, n);
        return Model(allocator, constraints, Satisfaction(), branching, variables, n);
    }

    /**
     * @brief Get a CP model for the NQueens instance.
     * The problem is decomposed into binary constraints.
     */
    auto binaryModel() const {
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

        FirstFail branching(variables, n);
        return Model(allocator, constraints, Satisfaction(), branching, variables, n);
    }
};


#ifndef NO_MAIN
int main(int argc, char const* const* argv) {
    if (argc < 2 || argc > 3) {
        cerr << "Arguments: number of queens, maximum number of solutions (optional)" << endl;
        return 1;
    }

    NQueens nQueens(std::stoi(argv[1]));
    auto model = nQueens.model();
    DeviceParams<128> params(sycl::gpu_selector_v, 568);
    EPSSolver solver(model, params, 10000);
    uint32_t limit = argc == 3 ? std::stoi(argv[2]) : UINT32_MAX;
    solver.solve(solutionLimit(limit), noLimit);

    if (solver.getStatistics().nSolutions > 0) {
        for (int32_t s : solver.getSolution()) {
            cout << s << " ";
        }
        cout << endl;
    }
}
#endif