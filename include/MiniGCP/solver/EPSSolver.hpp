#ifndef MINIGCP_EPS_SOLVER
#define MINIGCP_EPS_SOLVER

#include <cmath>
#include "MiniGCP/solver/Solver.hpp"

namespace cp {

    /**
     * @brief Embarrassingly parallel search solver
     * @param subproblemDepth Proportion of the variables that are fixed at the root of the subproblems
     * @param batchSize Number of subproblems solved per kernel launch
     */
    template<Objective Objective, IntVarPtr Output, SearchStrategy Strategy, IsDeviceParams DeviceParams, Constraint... Constraints>
    class EPSSolver : public Solver<Objective, Output, Strategy, DeviceParams, Constraints...> {
    public:
        EPSSolver(
            Model<Constraints...> model, Objective objective, Output output, uint32_t outputSize, Strategy strategy, DeviceParams params,
            float subproblemDepth, uint32_t batchSize
        ) :
            Solver<Objective, Output, Strategy, DeviceParams, Constraints...>(model, objective, output, outputSize, strategy, params), batchSize(batchSize) {
            subproblems = sycl::malloc_device<DataWord>(this->solver.data.getSaveSize() * batchSize * 2, this->queue);
            if (params.nGroups <= 1) throw std::invalid_argument("EPSSolver must use multiple groups of threads");
            if (subproblemDepth < 0 || subproblemDepth > 1) throw std::invalid_argument("Subproblem depth must be between 0 and 1");
            nSubproblems = sycl::malloc_device<int32_t>(2, this->queue);
            this->queue.memset(nSubproblems, 0, 2 * sizeof(int32_t)).wait();

            // Find subproblem size
            float size = 0;
            for (uint32_t i = 0; i < outputSize; i++) {
                size += std::log(output[model, i][model].size());
            }
            subproblemSize = size * (1 - subproblemDepth);
        }

        ~EPSSolver() {
            sycl::free(subproblems, this->queue);
            sycl::free(nSubproblems, this->queue);
        }

        EPSSolver(EPSSolver&& other) :
            subproblemSize(other.subproblemSize),
            batchSize(other.batchSize),
            subproblems(other.subproblems),
            nSubproblems(other.nSubproblems) {
            other.subproblems = nullptr;
            other.nSubproblems = nullptr;
        }


        void solve(SearchLimit auto limit) {
            uint32_t subproblemSize = this->subproblemSize;
            uint32_t batchSize = this->batchSize;
            DataWord* subproblems = this->subproblems;
            int32_t* nSubproblems = this->nSubproblems;
            uint8_t leaderIndex = this->leaderIndex;

            //uint32_t* test = sycl::malloc_device<uint32_t>(this->params.nGroups, this->queue);
            //uint32_t* testArr = new uint32_t[this->params.nGroups];

            while (!this->statistics.completed && !limit(this->statistics)) {
                //std::cout << "Solve batch" << std::endl;
                //this->queue.memset(test, 0, this->params.nGroups * sizeof(uint32_t)).wait();

                this->parallelFor([=](Context ctx, auto solver) {
                    // Leader (group 0) generates subproblems, others solve previous subproblems
                    if (ctx.item.get_group(0) == 0) {
                        if (solver.firstSearch) solver.data.reset(ctx);
                        else if (!solver.data.isSolving(ctx.item.get_group(0))) return;

                        // Generate subproblems
                        //uint32_t count = 0;
                        while (nSubproblems[leaderIndex] < batchSize) {
                            // Stop if the limit is reached
                            bool stop = ctx.item.get_local_id(0) == 0 && limit(*solver.statistics);
                            stop = sycl::group_broadcast(ctx.item.get_group(), stop, 0);
                            if (stop) break;

                            // Find current subproblem size
                            float size = 0;
                            for (uint32_t i = ctx.item.get_local_id(0); i < solver.data.outputSize; i += ctx.item.get_local_range(0)) {
                                size += std::log(solver.data.output[ctx, i][ctx].size());
                            }
                            size = sycl::reduce_over_group(ctx.item.get_group(), size, sycl::plus<float>());

                            // Save subproblem if small enough
                            if (size < subproblemSize) {
                                int32_t i = nSubproblems[leaderIndex];
                                solver.data.save(ctx, subproblems + solver.data.getSaveSize() * (leaderIndex * batchSize + i));
                                if (ctx.item.get_local_id(0) == 0) nSubproblems[leaderIndex]++;
                            }

                            //if (size >= subproblemSize) count++;
                            if (size < subproblemSize || solver.exploreCurrent(ctx) || solver.moveLeft(ctx)) {
                                if (solver.moveRight(ctx)) break;
                            }
                        }
                        //test[ctx.item.get_group(0)] = count;
                    }
                    else {
                        //uint32_t count = 0;
                        while (true) {
                            // Get next subproblem
                            if (!solver.data.isSolving(ctx.item.get_group(0))) {
                                int32_t i = 0;
                                if (ctx.item.get_local_id(0) == 0) {
                                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> s(nSubproblems[1 - leaderIndex]);
                                    i = s.fetch_sub(1) - 1;
                                }
                                i = sycl::group_broadcast(ctx.item.get_group(), i, 0);
                                if (i < 0) {
                                    //test[ctx.item.get_group(0)] = count;
                                    return;
                                }
                                solver.data.restore(ctx, subproblems + solver.data.getSaveSize() * ((1 - leaderIndex) * batchSize + i));
                            }

                            // Solve subproblem
                            while (true) {
                                // Stop if the limit is reached or more subproblems are needed and available
                                bool stop = ctx.item.get_local_id(0) == 0 && (
                                    limit(*solver.statistics) || (
                                        nSubproblems[1 - leaderIndex] < 0 &&
                                        nSubproblems[leaderIndex] > 0 &&
                                        (nSubproblems[leaderIndex] == batchSize || !solver.data.isSolving(0))
                                    )
                                );
                                stop = sycl::group_broadcast(ctx.item.get_group(), stop, 0);
                                if (stop) {
                                    //test[ctx.item.get_group(0)] = count;
                                    return;
                                }
        
                                //count++;
                                if (solver.exploreCurrent(ctx) || solver.moveLeft(ctx)) {
                                    if (solver.moveRight(ctx)) {
                                        if (ctx.item.get_local_id(0) == 0) solver.statistics->addSubproblem();
                                        break;
                                    }
                                }
                            }
                        }
                    }
                });

                //this->queue.memcpy(testArr, test, this->params.nGroups * sizeof(uint32_t)).wait();
                //for (int i = 0; i < this->params.nGroups; i++) {
                //    std::cout << testArr[i] << " ";
                //}
                //std::cout << std::endl;

                // Check whether all subproblems have been generated and solved
                int32_t nSubproblemsArr[2];
                this->queue.memcpy(nSubproblemsArr, nSubproblems, sizeof(nSubproblemsArr)).wait();
                //std::cout << nSubproblemsArr[leaderIndex] << " generated, " << this->statistics.nSubproblems << " solved" << std::endl;
                if (nSubproblemsArr[leaderIndex] == 0 && !this->solver.data.isSolving(this->queue, 0)) {
                    this->statistics.completed = true;
                }
                else if (nSubproblemsArr[1 - leaderIndex] <= 0) {
                    leaderIndex = 1 - leaderIndex;
                    this->leaderIndex = leaderIndex;
                    nSubproblemsArr[leaderIndex] = 0;
                    this->queue.memcpy(nSubproblems, nSubproblemsArr, sizeof(nSubproblemsArr)).wait();
                }
            }

            //delete[] testArr;
            //sycl::free(test, this->queue);
        }


    private:
        float subproblemSize;
        uint32_t batchSize;
        DataWord* subproblems;
        int32_t* nSubproblems;
        uint8_t leaderIndex = 0;
    };

}

#endif