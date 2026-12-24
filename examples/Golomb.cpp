#include <span>
#include <iostream>
#include "MiniGCP.hpp"

using namespace std;
using namespace cp;


/**
 * @brief Golomb ruler problem
 * https://www.csplib.org/Problems/prob006/
 */
class Golomb {
public:
    uint32_t nMarks;

    explicit Golomb(uint32_t nMarks) : nMarks(nMarks) {}

    /**
     * @brief Get a CP model for the Golomb instance
     */
    auto model() const {
        Constraints<
            Plus<IntBitset, IntBitset, IntBitset>,
            Less<IntBitset, IntBitset>,
            AllDifferentFWC<IntBitsetPtr>
        > constraints;

        Allocator allocator;
        int32_t horizon = nMarks * nMarks;
        uint32_t nDistances = nMarks * (nMarks - 1) / 2;
        IntBitsetPtr marks(allocator, horizon + 1, nMarks);
        IntBitsetPtr distances(allocator, horizon + 1, nDistances);
        marks[allocator, 0][allocator].fix(0);

        uint32_t k = 0;
        for (uint32_t i = 0; i < nMarks; i++) {
            for (uint32_t j = i + 1; j < nMarks; j++) {
                distances[allocator, k][allocator].removeBelow(1);
                constraints.add(Plus(marks[j], marks[i], distances[k]));
                k++;
            }
        }
        constraints.add(distances[allocator, 0] < distances[allocator, nDistances - 1]);
        constraints.add(AllDifferentFWC(allocator, distances, nDistances));

        StaticOrder branching(marks, nMarks);
        return Model(allocator, constraints, Minimization(marks[nMarks - 1]), branching, marks, nMarks);
    }
};


#ifndef NO_MAIN
int main(int argc, char const* const* argv) {
    if (argc != 2) {
        cerr << "Arguments: number of marks" << endl;
        return 1;
    }

    Golomb golomb(stoi(argv[1]));
    auto model = golomb.model();
    DeviceParams<128> params(sycl::gpu_selector_v, 568);
    EPSSolver solver(model, params, 10000);
    solver.solve(noLimit, solutionLimit(1));

    if (solver.getStatistics().nSolutions > 0) {
        for (int32_t s : solver.getSolution()) {
            cout << s << " ";
        }
        cout << endl;
    }
}
#endif
