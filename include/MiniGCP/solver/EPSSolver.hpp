#ifndef MINIGCP_EPS_SOLVER
#define MINIGCP_EPS_SOLVER

#include "MiniGCP/solver/DFSSolver.hpp"

namespace cp {

    /**
     * @brief Device-side embarrassingly parallel search solver
     */
    class DeviceEPSSolver {
    public:
        Ptr<float> spaceSize; // Search space size of the generated subproblems
        Ptr<uint32_t> remainingSubproblems; // Indices of the remaining subproblems
        uint32_t nSubproblems; // Target number of subproblems
        DeviceDFSSolver dfs;

        DeviceEPSSolver(Allocator& allocator, uint32_t nSubproblems, uint32_t stackSize) :
            spaceSize(allocator, nSubproblems),
            remainingSubproblems(allocator, nSubproblems),
            nSubproblems(nSubproblems),
            dfs(allocator, stackSize) {
            for (uint32_t i = 0; i < nSubproblems; i++) {
                remainingSubproblems[allocator, i] = i;
            }
        }

        void solve(Context ctx, auto solver, SearchLimit auto searchLimit, SearchLimit auto printLimit) const {
            if (solver.statistics[1].stage == 0) {
                // Generate subproblems with one group
                if (ctx.item.get_group(0) != 0) return;
                if (!solver.data.isActive(ctx)) {
                    solver.data.reset(ctx);
                    if (ctx.item.get_local_id(0) == 0) solver.data.setActive(ctx, true);
                }
                return generate(ctx, solver, searchLimit, printLimit);
            }
            else {
                while (true) {
                    // Get next subproblem
                    if (!solver.data.isActive(ctx)) {
                        int32_t i = 0;
                        if (ctx.item.get_local_id(0) == 0) i = solver.statistics->addAssignedSubproblem();
                        i = sycl::group_broadcast(ctx.item.get_group(), i, 0);
                        if (i < nSubproblems) {
                            if (ctx.item.get_local_id(0) == 0) solver.data.setActive(ctx, true);
                        }
                        else {
                            if (ctx.item.get_local_id(0) == 0) solver.statistics->removeAssignedSubproblem();
                            return;
                        }
                        solver.data.restoreLocal(ctx, i);
                        solver.data.restoreState(ctx, dfs.stackSize * ctx.item.get_group_range(0) + i);
                    }

                    // Solve subproblem
                    if (dfs.solve(ctx, solver, searchLimit, printLimit)) {
                        if (ctx.item.get_local_id(0) == 0) {
                            solver.statistics->addSolvedSubproblem();
                            solver.data.setActive(ctx, false);
                            if (solver.statistics->nSolvedSubproblems == nSubproblems) solver.statistics->stage = 2;
                        }
                        sycl::group_barrier(ctx.item.get_group());
                    }
                    else return;
                }
            }
        }

        void generate(Context ctx, auto solver, SearchLimit auto searchLimit, SearchLimit auto printLimit) const {
            // Generate balanced subproblems with a BFS
            uint32_t i = solver.statistics->nGeneratedSubproblems;
            while (solver.continueSearch(ctx, searchLimit, printLimit)) {
                if (solver.exploreCurrent(ctx)) {
                    // Add left and right children
                    solver.data.saveState(ctx, dfs.stackSize * ctx.item.get_group_range(0) + nSubproblems);
                    if (ctx.item.get_local_id(0) == 0) {
                        solver.decision[ctx].applyLeft(ctx);
                        solver.statistics->nGeneratedSubproblems++;
                    }
                    uint32_t j = remainingSubproblems[ctx, i++];
                    sycl::group_barrier(ctx.item.get_group());
                    spaceSize[ctx, j] = sizeProduct(ctx, solver.data.variables, solver.data.n);
                    solver.data.saveLocal(ctx, j);
                    solver.data.saveState(ctx, dfs.stackSize * ctx.item.get_group_range(0) + j);
                    solver.data.restoreState(ctx, dfs.stackSize * ctx.item.get_group_range(0) + nSubproblems);
                    if (ctx.item.get_local_id(0) == 0) {
                        solver.decision[ctx].applyRight(ctx);
                        solver.statistics->nGeneratedSubproblems++;
                    }
                    j = remainingSubproblems[ctx, i++];
                    sycl::group_barrier(ctx.item.get_group());
                    spaceSize[ctx, j] = sizeProduct(ctx, solver.data.variables, solver.data.n);
                    solver.data.saveLocal(ctx, j);
                    solver.data.saveState(ctx, dfs.stackSize * ctx.item.get_group_range(0) + j);
                    if (i == nSubproblems) {
                        if (ctx.item.get_local_id(0) == 0) {
                            solver.statistics->stage = 1;
                            solver.data.setActive(ctx, false);
                        }
                        return;
                    }
                }

                // Get node with largest search space
                if (i == 0) {
                    if (ctx.item.get_local_id(0) == 0) solver.statistics->stage = 2;
                    return;
                }
                float bestSize = 0;
                uint32_t bestIndex = -1;
                for (uint32_t j = ctx.item.get_local_id(0); j < nSubproblems; j += ctx.item.get_local_range(0)) {
                    float size = spaceSize[ctx, j];
                    if (size > bestSize) {
                        bestSize = size;
                        bestIndex = j;
                    }
                }
                bestIndex = groupArgmax(ctx, bestSize, bestIndex);
                solver.data.restoreLocal(ctx, bestIndex);
                solver.data.restoreState(ctx, dfs.stackSize * ctx.item.get_group_range(0) + bestIndex);
                i--;
                if (ctx.item.get_local_id(0) == 0) {
                    solver.statistics->nGeneratedSubproblems--;
                    remainingSubproblems[ctx, i] = bestIndex;
                    spaceSize[ctx, bestIndex] = 0;
                }
            }
        }

        // Compute search space size
        float sizeProduct(Context ctx, IntVarPtr auto variables, uint32_t n) const {
            float size = 0;
            for (uint32_t i = ctx.item.get_local_id(0); i < n; i += ctx.item.get_local_range(0)) {
                size += sycl::log(static_cast<float>(variables[ctx, i][ctx].size()));
            }
            return sycl::reduce_over_group(ctx.item.get_group(), size, sycl::plus<float>());
        }
    };


    /**
     * @brief Embarrassingly parallel search solver
     */
    template<Objective Objective, IntVarPtr Output, SearchStrategy Strategy, IsDeviceParams DeviceParams, Constraint... Constraint>
    class EPSSolver : public Solver<Objective, Output, Strategy, DeviceParams, Constraint...> {
    public:
        EPSSolver(Model<Objective, Output, Constraint...> model, Strategy strategy, DeviceParams params, uint32_t nSubproblems) :
            Solver<Objective, Output, Strategy, DeviceParams, Constraint...>(model, strategy, params),
            eps(model.allocator, nSubproblems, strategy.maxDepth()) {
            this->initialize(model, nSubproblems, params.nGroups * strategy.maxDepth() + nSubproblems + 1);
        }

        /**
         * @brief Solve the problem
         * @param searchLimit Limit after which the search is stopped
         * @param printLimit Limit after which the statistics are printed
         */
        void solve(SearchLimit auto searchLimit, SearchLimit auto printLimit) {
            auto eps = this->eps;
            this->solveWith(searchLimit, 2, [=](Context ctx, auto solver) {
                eps.solve(ctx, solver, searchLimit, printLimit);
            });
        }

    private:
        DeviceEPSSolver eps;
    };

}

#endif