#include <span>
#include <iostream>
#include "MiniGCP.hpp"

using namespace std;
using namespace cp;


/**
 * @brief Langford problem
 * https://www.csplib.org/Problems/prob024/
 */
class Langford {
public:
    uint32_t k, n;

    Langford(uint32_t k, uint32_t n) : k(k), n(n) {}

    auto model() const {
        Constraints<
            AllDifferentFWC<Ptr<Add<IntBitset, int32_t>>>
        > constraints;

        Allocator allocator;
        Ptr<IntBitset> starts(allocator, n);
        Ptr<Add<IntBitset, int32_t>> occurrences(allocator, k * n);

        uint32_t occurrence = 0;
        for (int32_t i = 0; i < n; i++) {
            starts[allocator, i] = IntBitset(allocator, k * n - (k - 1) * (i + 2));
            for (int32_t j = 0; j < k; j++) {
                occurrences[allocator, occurrence++] = starts[allocator, i] + j * (i + 2);
            }
        }
        constraints.add(AllDifferentFWC(allocator, occurrences, k * n));

        return Model(allocator, constraints, Satisfaction(), starts, n);
    }
};


#ifndef NO_MAIN
int main(int argc, char const* const* argv) {
    if (argc != 3) {
        cerr << "Arguments: number of sets, number of values" << endl;
        return 1;
    }

    Langford langford(stoi(argv[1]), stoi(argv[2]));
    auto model = langford.model();
    FirstFail strategy(model.variables, model.n);
    DeviceParams<128> params(sycl::gpu_selector_v, 568);
    EPSSolver solver(model, strategy, params, 10000);
    solver.solve(noLimit, solutionLimit(1));

    if (solver.getStatistics().nSolutions > 0) {
        vector<int32_t> sequence(langford.k * langford.n);
        span<int32_t const> starts = solver.getSolution();
        for (uint32_t i = 0; i < langford.n; i++) {
            for (uint32_t j = 0; j < langford.k; j++) {
                sequence[starts[i] + j * (i + 2)] = i + 1;
            }
        }
        for (int32_t s : sequence) {
            cout << s << " ";
        }
        cout << endl;
    }
}
#endif
