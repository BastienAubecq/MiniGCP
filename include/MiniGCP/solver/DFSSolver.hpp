#ifndef MINIGCP_DFS_SOLVER
#define MINIGCP_DFS_SOLVER

#include "MiniGCP/solver/Solver.hpp"

namespace cp {

    /**
     * @brief Device-side depth-first search solver
     */
    class DeviceDFSSolver {
    public:
        Ref<uint32_t, Scope::local> top;
        uint32_t stackSize;

        DeviceDFSSolver(Allocator& allocator, uint32_t stackSize) :
            top(allocator, 0),
            stackSize(stackSize) {}

        /**
         * @brief Perform a DFS search starting at the current node
         * @return Whether the search is completed
         */
        bool solve(Context ctx, auto solver, Limit auto searchLimit, Limit auto printLimit) const {
            while (solver.continueSearch(ctx, searchLimit, printLimit)) {
                if (solver.exploreCurrent(ctx)) {
                    // Push state
                    uint32_t t = top[ctx];
                    if (t >= stackSize) {
                        if (ctx.item.get_local_id(0) == 0) ctx.error <<
                            "Stack overflow. This probably means that the branching specified an incorrect maximum depth.\n";
                        return true;
                    }
                    sycl::group_barrier(ctx.item.get_group());
                    if (ctx.item.get_local_id(0) == 0) top[ctx] = t + 1;
                    solver.data.saveState(ctx, ctx.item.get_group_range(0) * t + ctx.item.get_group(0));

                    // Move left
                    if (ctx.item.get_local_id(0) == 0) solver.branches[ctx].left(ctx);
                }
                else {
                    // Pop state
                    uint32_t t = top[ctx];
                    if (t == 0) return true;
                    sycl::group_barrier(ctx.item.get_group());
                    if (ctx.item.get_local_id(0) == 0) top[ctx] = t - 1;
                    solver.data.restoreState(ctx, ctx.item.get_group_range(0) * (t - 1) + ctx.item.get_group(0));

                    // Move right
                    if (ctx.item.get_local_id(0) == 0) solver.branches[ctx].right(ctx);
                }
                sycl::group_barrier(ctx.item.get_group());
            }
            return false;
        }
    };


    /**
     * @brief Depth-first search solver
     */
    template<Objective Objective, Branching Branching, IntVarPtr Variables, IsDeviceParams DeviceParams, Constraint... Constraint>
    class DFSSolver : public Solver<Objective, Branching, Variables, DeviceParams, Constraint...> {
    public:
        DFSSolver(Model<Objective, Branching, Variables, Constraint...> model, DeviceParams params) :
            Solver<Objective, Branching, Variables, DeviceParams, Constraint...>(model, params),
            dfs(model.allocator, model.branching.maxDepth()) {
            if (params.nGroups != 1) throw std::invalid_argument("DFSSolver uses a single group of threads");
            this->initialize(model, 0, params.nGroups * model.branching.maxDepth());
        }

        /**
         * @brief Solve the problem
         * @param searchLimit Limit after which the search is stopped
         * @param printLimit Limit after which the statistics are printed
         */
        void solve(Limit auto searchLimit, Limit auto printLimit) {
            auto dfs = this->dfs;
            this->solveWith(searchLimit, 1, [=](Context ctx, auto solver) {
                if (!solver.data.isActive(ctx)) {
                    solver.data.reset(ctx);
                    if (ctx.item.get_local_id(0) == 0) solver.data.setActive(ctx, true);
                }
                if (dfs.solve(ctx, solver, searchLimit, printLimit)) {
                    if (ctx.item.get_local_id(0) == 0) {
                        solver.statistics->stage = 1;
                        solver.data.setActive(ctx, false);
                    }
                    sycl::group_barrier(ctx.item.get_group());
                }
            });
        }

    private:
        DeviceDFSSolver dfs;
    };

}

#endif