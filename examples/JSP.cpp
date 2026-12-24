#include <span>
#include <iostream>
#include <fstream>
#include <vector>
#include <numeric>
#include "MiniGCP.hpp"

using namespace std;
using namespace cp;


/**
 * @brief Job-shop scheduling problem
 */
class JSP {
public:
    uint32_t nJobs;
    uint32_t nMachines;
    vector<uint32_t> jobOperationIndex;
    vector<int32_t> durations;

    uint32_t index(uint32_t job, uint32_t operation) const {
        return jobOperationIndex[job * nMachines + operation];
    }


    /**
     * @brief Read a JSP instance from a file
     * @param path Path to the file
     */
    explicit JSP(char const* path) {
        ifstream input(path);
        input.exceptions(ios::failbit);

        input >> nJobs >> nMachines;
        vector<vector<uint32_t>> machineByJob(nJobs, vector<uint32_t>(nMachines));
        vector<vector<int32_t>> durationByJob(nJobs, vector<int32_t>(nMachines));
        for (uint32_t job = 0; job < nJobs; job++) {
            for (uint32_t operation = 0; operation < nMachines; operation++) {
                input >> machineByJob[job][operation] >> durationByJob[job][operation];
            }
        }

        jobOperationIndex.resize(nJobs * nMachines);
        durations.resize(nJobs * nMachines);
        for (uint32_t machine = 0; machine < nMachines; machine++) {
            for (uint32_t job = 0; job < nJobs; job++) {
                for (uint32_t operation = 0; operation < nMachines; operation++) {
                    if (machineByJob[job][operation] == machine) {
                        jobOperationIndex[job * nMachines + operation] = machine * nJobs + job;
                        durations[machine * nJobs + job] = durationByJob[job][operation];
                        break;
                    }
                }
            }
        }
    }


    /**
     * @brief Get a CP model for the JSP instance.
     * The problem is decomposed into binary constraints.
     */
    auto binaryModel() const {
        Constraints<
            LessOrEqual<Add<IntInterval, int32_t>, IntInterval>,
            IsLessOrEqual<Bool, Add<IntInterval, int32_t>, IntInterval>,
            Or<Bool, Bool>,
            Maximum<IntInterval, AddVec<IntIntervalPtr, Ptr<int32_t>>>
        > constraints;

        Allocator allocator;
        int32_t horizon = accumulate(durations.begin(), durations.end(), 0);
        IntIntervalPtr start(allocator, 0, horizon, nJobs * nMachines);
        Ptr<int32_t> durationPtr(allocator, span(durations.data(), durations.size()));

        for (uint32_t job = 0; job < nJobs; job++) {
            for (uint32_t op = 1; op < nMachines; op++) {
                uint32_t previous = index(job, op - 1);
                uint32_t current = index(job, op);
                constraints.add(start[previous] + durations[previous] <= start[current]);
            }
        }

        for (uint32_t machine = 0; machine < nMachines; machine++) {
            for (uint32_t i = 0; i < nJobs; i++) {
                for (uint32_t j = 0; j < i; j++) {
                    uint32_t first = machine * nJobs + i;
                    uint32_t second = machine * nJobs + j;
                    Bool firstBeforeSecond(allocator);
                    Bool secondBeforeFirst(allocator);
                    constraints.add(IsLessOrEqual(firstBeforeSecond, start[first] + durations[first], start[second]));
                    constraints.add(IsLessOrEqual(secondBeforeFirst, start[second] + durations[second], start[first]));
                    constraints.add(Or(firstBeforeSecond, secondBeforeFirst));
                }
            }
        }

        IntInterval objective(allocator);
        constraints.add(Maximum(allocator, objective, start + durationPtr, nJobs * nMachines));
        FirstFail branching(start, nJobs * nMachines);
        return Model(allocator, constraints, Minimization(objective), branching, start, nJobs * nMachines);
    }


    /**
     * @brief Get a CP model for the JSP instance.
     * The model uses cumulative constraints.
     */
    auto cumulativeModel() const {
        Constraints<
            LessOrEqual<Add<IntInterval, int32_t>, IntInterval>,
            Cumulative<IntIntervalPtr, Ptr<int32_t>, Same<Lit<1>>>,
            Maximum<IntInterval, AddVec<IntIntervalPtr, Ptr<int32_t>>>
        > constraints;

        Allocator allocator;
        int32_t horizon = accumulate(durations.begin(), durations.end(), 0);
        IntIntervalPtr start(allocator, 0, horizon, nJobs * nMachines);
        Ptr<int32_t> durationPtr(allocator, span(durations.data(), durations.size()));

        for (uint32_t job = 0; job < nJobs; job++) {
            for (uint32_t op = 1; op < nMachines; op++) {
                uint32_t previous = index(job, op - 1);
                uint32_t current = index(job, op);
                constraints.add(start[previous] + durations[previous] <= start[current]);
            }
        }

        for (uint32_t machine = 0; machine < nMachines; machine++) {
            IntIntervalPtr s = start.offset(machine * nJobs);
            Ptr<int32_t> d = durationPtr.offset(machine * nJobs);
            constraints.add(Cumulative(allocator, s, d, Same(Lit<1>()), nJobs, 1));
        }

        IntInterval objective(allocator);
        constraints.add(Maximum(allocator, objective, start + durationPtr, nJobs * nMachines));
        FirstFail branching(start, nJobs * nMachines);
        return Model(allocator, constraints, Minimization(objective), branching, start, nJobs * nMachines);
    }
};


#ifndef NO_MAIN
int main(int argc, char const* const* argv) {
    if (argc != 2) {
        cerr << "Arguments: input path" << endl;
        return 1;
    }

    JSP jsp(argv[1]);
    auto model = jsp.binaryModel();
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
