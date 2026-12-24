#include <span>
#include <iostream>
#include <fstream>
#include <numeric>
#include <random>
#include <vector>
#include <utility>
#include "MiniGCP.hpp"

using namespace std;
using namespace cp;


/**
 * @brief Resource-Constrained Project Scheduling Problem
 * https://www.csplib.org/Problems/prob061/
 */
class RCPSP {
public:
    uint32_t nActivities;
    uint32_t nResources;
    vector<int32_t> capacities;
    vector<int32_t> durations;
    vector<int32_t> consumptions;
    vector<pair<uint32_t, uint32_t>> precedences;

    int32_t consumption(int32_t iAct, int32_t iRes) const {
        return consumptions[iRes * nActivities + iAct];
    }


    /**
     * @brief Read an RCPSP instance from a file
     * @param path Path to the file
     */
    explicit RCPSP(char const* path) {
        ifstream input(path);
        input.exceptions(std::ios::failbit);

        input >> nActivities;
        input >> nResources;
        capacities.resize(nResources);
        durations.resize(nActivities);
        consumptions.resize(nActivities * nResources);

        for (uint32_t iRes = 0; iRes < nResources; iRes++) {
            input >> capacities[iRes];
        }
        for (uint32_t iAct = 0; iAct < nActivities; iAct++) {
            input >> durations[iAct];
            for (uint32_t iRes = 0; iRes < nResources; iRes++) {
                input >> consumptions[iRes * nActivities + iAct];
            }

            uint32_t nSucc;
            input >> nSucc;
            for (uint32_t iSucc = 0; iSucc < nSucc; iSucc++) {
                uint32_t s;
                input >> s;
                precedences.emplace_back(iAct, s - 1);
            }
        }
    }


    /**
     * @brief Generate a random RCPSP instance
     * @param nActivities Number of non-dummy activities
     * @param nResources Number of renewable resources
     * @param seed Random seed
     */
    RCPSP(uint32_t nActivities, uint32_t nResources, uint32_t seed = 0) :
        nActivities(nActivities + 2),
        nResources(nResources),
        capacities(nResources, 6),
        durations(nActivities + 2, 0),
        consumptions((nActivities + 2) * nResources) {
        mt19937 gen(seed);
        uniform_int_distribution<int32_t> durDist(2, 6);
        uniform_int_distribution<int32_t> reqDist(1, 4);

        for (uint32_t iAct = 1; iAct <= nActivities; iAct++) {
            durations[iAct] = durDist(gen);
            for (uint32_t iRes = 0; iRes < nResources; iRes++) {
                consumptions[iRes * nActivities + iAct] = reqDist(gen);
            }
        }

        for (uint32_t i = 1; i <= nActivities; i++) {
            // Source precedes all activities; all activities precede sink
            precedences.emplace_back(0, i);
            precedences.emplace_back(i, nActivities + 1);

            // Random precedences
            for (uint32_t j = i + 1; j <= nActivities; j++) {
                if (j - i <= 3 && (gen() % 3 == 0)) {
                    precedences.emplace_back(i, j);
                }
            }
        }
    }


    /**
     * @brief Get a CP model for the RCPSP instance
     */
    auto model() const {
        Constraints<
            LessOrEqual<Add<IntInterval, int32_t>, IntInterval>,
            Cumulative<IntIntervalPtr, Ptr<int32_t>, Ptr<int32_t>>,
            Maximum<IntInterval, AddVec<IntIntervalPtr, Ptr<int32_t>>>
        > constraints;

        Allocator allocator;
        int32_t horizon = accumulate(durations.begin(), durations.end(), 0);
        IntIntervalPtr start(allocator, 0, horizon, nActivities);

        for (auto [i, j] : precedences) {
            constraints.add(start[i] + durations[i] <= start[j]);
        }

        Ptr<int32_t> durationsPtr(allocator, span(durations.data(), nActivities));
        for (uint32_t r = 0; r < nResources; r++) {
            Ptr<int32_t> consumptionsPtr(allocator, span(consumptions.data() + r * nActivities, nActivities));
            constraints.add(Cumulative(allocator, start, durationsPtr, consumptionsPtr, nActivities, capacities[r]));
        }

        IntInterval objective(allocator);
        constraints.add(Maximum(allocator, objective, start + durationsPtr, nActivities));
        FirstFail branching(start, nActivities);
        return Model(allocator, constraints, Minimization(objective), branching, start, nActivities);
    }


    /**
     * @brief Get a CP model for the RCPSP instance.
     * The problem is decomposed into binary constraints.
     */
    auto binaryModel() const {
        Constraints<
            LessOrEqual<Add<IntInterval, int32_t>, IntInterval>,
            IsLessOrEqual<Bool, IntInterval, Const<int32_t>>,
            IsLess<Bool, Const<int32_t>, IntInterval>,
            IsAnd<Bool, Bool, Bool>,
            SumSeq<IntInterval, MulVec<BoolPtr, Ptr<int32_t>>>,
            LessOrEqual<IntInterval, Const<int32_t>>,
            Maximum<IntInterval, AddVec<IntIntervalPtr, Ptr<int32_t>>>
        > constraints;

        Allocator allocator;
        int32_t horizon = accumulate(durations.begin(), durations.end(), 0);
        IntIntervalPtr start(allocator, 0, horizon, nActivities);

        for (auto [i, j] : precedences) {
            constraints.add(start[i] + durations[i] <= start[j]);
        }

        Ptr<int32_t> durationsPtr(allocator, span(durations.data(), nActivities));
        vector<Ptr<int32_t>> consumptionsPtrs;
        for (int32_t i = 0; i < nResources; i++) {
            consumptionsPtrs.push_back(Ptr(allocator, span(consumptions.data() + i * nActivities, nActivities)));
        }

        for (int32_t t = 0; t < horizon; t++) {
            BoolPtr overlap(allocator, nActivities);
            for (int32_t i = 0; i < nActivities; i++) {
                Bool first(allocator);
                constraints.add(IsLessOrEqual(first, start[i], Const(t)));
                Bool second(allocator);
                constraints.add(IsLess(second, Const(t - durations[i]), start[i]));
                constraints.add(IsAnd(overlap[i], first, second));
            }
            for (int32_t r = 0; r < nResources; r++) {
                IntInterval usage(allocator);
                constraints.add(SumSeq(allocator, usage, overlap * consumptionsPtrs[r], nActivities));
                constraints.add(usage <= Const(capacities[r]));
            }
        }

        IntInterval objective(allocator);
        constraints.add(Maximum(allocator, objective, start + durationsPtr, nActivities));
        FirstFail branching(start, nActivities);
        return Model(allocator, constraints, Minimization(objective), branching, start, nActivities);
    }
};


#ifndef NO_MAIN
int main(int argc, char const* const* argv) {
    if (argc != 2) {
        cerr << "Arguments: input path" << endl;
        return 1;
    }

    RCPSP rcpsp(argv[1]);
    auto model = rcpsp.model();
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