#include <span>
#include <iostream>
#include <fstream>
#include <utility>
#include <vector>
#include <numeric>
#include "MiniGCP.hpp"

using namespace std;
using namespace cp;


/**
 * @brief Balanced Academic Curriculum Problem
 * https://www.csplib.org/Problems/prob030/
 */
class BACP {
public:
    int32_t nCourses;
    uint32_t nPeriods;
    int32_t minLoad;
    int32_t maxLoad;
    uint32_t minCourses;
    uint32_t maxCourses;
    vector<int32_t> credits;
    vector<pair<uint32_t, uint32_t>> prerequisites;

    /**
     * @brief Read a BACP instance from a file
     * @param path Path to the file
     */
    explicit BACP(char const* path) {
        ifstream input(path);
        input.exceptions(ios::failbit);

        input >> nCourses >> nPeriods >> minLoad >> maxLoad >> minCourses >> maxCourses;
        credits.resize(nCourses);

        for (uint32_t i = 0; i < nCourses; i++) {
            input >> credits[i];
            uint32_t n;
            input >> n;
            for (uint32_t j = 0; j < n; j++) {
                uint32_t s;
                input >> s;
                prerequisites.emplace_back(i, s - 1);
            }
        }
    }


    /**
     * @brief Get a CP model for the BACP instance
     */
    auto model() const {
        Constraints<
            Less<IntBitset, IntBitset>,
            IsEqual<Bool, IntBitset, Const<int32_t>>,
            SumSeq<IntInterval, BoolPtr>,
            SumSeq<IntInterval, MulVec<BoolPtr, Ptr<int32_t>>>,
            Sum<Const<int32_t>, IntIntervalPtr>,
            Maximum<IntInterval, IntIntervalPtr>
        > constraints;

        Allocator allocator;
        IntBitsetPtr period(allocator, nPeriods, nCourses);
        Ptr<int32_t> creditPtr(allocator, span(credits.data(), credits.size()));
        IntIntervalPtr counts(allocator, minCourses, maxCourses, nPeriods);
        IntIntervalPtr loads(allocator, minLoad, maxLoad, nPeriods);

        for (auto [i, j] : prerequisites) {
            constraints.add(period[i] < period[j]);
        }

        // Bin-packing constraints
        for (int32_t p = 0; p < nPeriods; p++) {
            BoolPtr assigned(allocator, nCourses);
            for (uint32_t c = 0; c < nCourses; c++) {
                constraints.add(IsEqual(assigned[c], period[c], Const(p)));
            }
            constraints.add(SumSeq(allocator, counts[p], assigned, nCourses));
            constraints.add(SumSeq(allocator, loads[p], assigned * creditPtr, nCourses));
        }

        // Redundant constraints
        constraints.add(Sum(allocator, Const(nCourses), counts, nPeriods));
        int32_t sumCredits = accumulate(credits.begin(), credits.end(), 0);
        constraints.add(Sum(allocator, Const(sumCredits), loads, nPeriods));

        IntInterval maximumLoad(allocator);
        constraints.add(Maximum(allocator, maximumLoad, loads, nPeriods));
        return Model(allocator, constraints, Minimization(maximumLoad), period, nCourses);
    }
};


#ifndef NO_MAIN
int main(int argc, char const* const* argv) {
    if (argc != 2) {
        cerr << "Arguments: input path" << endl;
        return 1;
    }

    BACP bacp(argv[1]);
    auto model = bacp.model();
    FirstFail strategy(model.variables, model.n);
    DeviceParams<128> params(sycl::gpu_selector_v, 568);
    EPSSolver solver(model, strategy, params, 10000);
    solver.solve(noLimit, solutionLimit(1));

    if (solver.getStatistics().nSolutions > 0) {
        for (int32_t s : solver.getSolution()) {
            cout << s << " ";
        }
        cout << endl;
    }
}
#endif
