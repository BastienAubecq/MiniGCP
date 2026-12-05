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
    template<Objective Objective, IntVarPtr Output, SearchStrategy Strategy, IsDeviceParams DeviceParams, Constraint... Constraint>
    class EPSSolver : public Solver<Objective, Output, Strategy, DeviceParams, Constraint...> {
    public:
        EPSSolver(
            Model<Objective, Output, Constraint...> model, Strategy strategy, DeviceParams params,
            float subproblemDepth, uint32_t batchSize
        ) :
            Solver<Objective, Output, Strategy, DeviceParams, Constraint...>(model, strategy, params), batchSize(batchSize) {
            subproblems = sycl::malloc_device<DataWord>(this->solver.data.getSaveSize() * batchSize * 2, this->queue);
            if (params.nGroups <= 1) throw std::invalid_argument("EPSSolver must use multiple groups of threads");
            if (subproblemDepth < 0 || subproblemDepth > 1) throw std::invalid_argument("Subproblem depth must be between 0 and 1");

            // Find subproblem size
            float size = 0;
            for (uint32_t i = 0; i < model.n; i++) {
                size += std::log(model.variables[model.allocator, i][model.allocator].size());
            }
            subproblemSize = size * (1 - subproblemDepth);
        }

        ~EPSSolver() {
            sycl::free(subproblems, this->queue);
        }

        EPSSolver(EPSSolver&& other) :
            subproblemSize(other.subproblemSize),
            batchSize(other.batchSize),
            subproblems(other.subproblems) {
            other.subproblems = nullptr;
        }


        /**
         * @brief Solve the problem
         * @param searchLimit Limit after which the search is stopped
         * @param printLimit Limit after which the statistics are printed
         */
        void solve(SearchLimit auto searchLimit, SearchLimit auto printLimit) {
            uint32_t subproblemSize = this->subproblemSize;
            uint32_t batchSize = this->batchSize;
            DataWord* subproblems = this->subproblems;
            std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

            //uint32_t* test = sycl::malloc_device<uint32_t>(this->params.nGroups, this->queue);
            //uint32_t* testArr = new uint32_t[this->params.nGroups];

            while (!this->statistics.completed && !searchLimit(this->statistics)) {
                //this->queue.memset(test, 0, this->params.nGroups * sizeof(uint32_t)).wait();

                this->parallelFor([=](Context ctx, auto solver) {
                    uint32_t prevGenerated = solver.statistics[1].nGeneratedSubproblems;
                    uint32_t prevAssigned = solver.statistics[1].nAssignedSubproblems;
                    uint32_t assignmentLimit = std::min(prevGenerated, prevAssigned + batchSize);

                    // Leader (group 0) generates subproblems, others solve previous subproblems
                    if (ctx.item.get_group(0) == 0) {
                        if (solver.firstSearch) solver.data.reset(ctx);
                        else if (!solver.data.isSolving(ctx.item.get_group(0))) return;

                        // Generate a batch of subproblems
                        //uint32_t count = 0;
                        while (solver.statistics->nGeneratedSubproblems < assignmentLimit + batchSize) {
                            // Stop if the limit is reached
                            bool stop = ctx.item.get_local_id(0) == 0 &&
                                (searchLimit(*solver.statistics) || printLimit(*solver.statistics - solver.statistics[1]));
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
                                int32_t i = 0;
                                if (ctx.item.get_local_id(0) == 0) i = solver.statistics->addGeneratedSubproblem();
                                i = sycl::group_broadcast(ctx.item.get_group(), i, 0);
                                solver.data.save(ctx, subproblems + (i % (2 * batchSize)) * solver.data.getSaveSize());
                            }

                            //if (size >= subproblemSize) count++;
                            if (size < subproblemSize || solver.exploreCurrent(ctx) || solver.moveLeft(ctx)) {
                                if (solver.moveRight(ctx)) break;
                            }
                        }
                        //test[ctx.item.get_group(0)] = count;
                    }
                    else {
                        // Solve a batch of subproblems
                        //uint32_t count = 0;
                        while (true) {
                            // Get next subproblem
                            if (!solver.data.isSolving(ctx.item.get_group(0))) {
                                int32_t i = 0;
                                if (ctx.item.get_local_id(0) == 0) i = solver.statistics->addAssignedSubproblem();
                                i = sycl::group_broadcast(ctx.item.get_group(), i, 0);
                                if (i >= assignmentLimit) {
                                    if (ctx.item.get_local_id(0) == 0) solver.statistics->removeAssignedSubproblem();
                                    //test[ctx.item.get_group(0)] = count;
                                    return;
                                }
                                solver.data.restore(ctx, subproblems + (i % (2 * batchSize)) * solver.data.getSaveSize());
                            }

                            // Solve subproblem
                            while (true) {
                                // Stop if the limit is reached or more subproblems are needed and available
                                uint32_t nRemaining = assignmentLimit - solver.statistics->nAssignedSubproblems;
                                uint32_t nAvailable = solver.statistics->nGeneratedSubproblems - assignmentLimit;
                                bool stop = ctx.item.get_local_id(0) == 0 && (
                                    searchLimit(*solver.statistics) || printLimit(*solver.statistics - solver.statistics[1]) ||
                                    (nRemaining <= 0 && nAvailable > 0 && (nAvailable == batchSize || !solver.data.isSolving(0)))
                                );
                                stop = sycl::group_broadcast(ctx.item.get_group(), stop, 0);
                                if (stop) {
                                    //test[ctx.item.get_group(0)] = count;
                                    return;
                                }
        
                                //count++;
                                if (solver.exploreCurrent(ctx) || solver.moveLeft(ctx)) {
                                    if (solver.moveRight(ctx)) {
                                        if (ctx.item.get_local_id(0) == 0) solver.statistics->addSolvedSubproblem();
                                        break;
                                    }
                                }
                            }
                        }
                    }
                });

                //this->queue.memcpy(testArr, test, this->params.nGroups * sizeof(uint32_t)).wait();
                //for (int i = 0; i < this->params.nGroups; i++) {
                //    std::cerr << testArr[i] << " ";
                //}
                //std::cerr << std::endl;

                // Check whether all subproblems have been generated and solved
                if (this->statistics.nSolvedSubproblems == this->statistics.nGeneratedSubproblems && !this->solver.data.isSolving(this->queue, 0)) {
                    this->statistics.completed = true;
                }

                std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
                float time = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count() / 1000.0;
                std::cerr << "[" << time << "] " << this->statistics << std::endl;
            }

            //delete[] testArr;
            //sycl::free(test, this->queue);
        }


    private:
        float subproblemSize;
        uint32_t batchSize;
        DataWord* subproblems;
    };

}

#endif