#ifndef MINIGCP_DFS_SOLVER
#define MINIGCP_DFS_SOLVER

#include <iostream>
#include <chrono>
#include "MiniGCP/solver/Solver.hpp"

namespace cp {

    /**
     * @brief Depth-first search solver
     */
    template<Objective Objective, IntVarPtr Output, SearchStrategy Strategy, IsDeviceParams DeviceParams, Constraint... Constraint>
    class DFSSolver : public Solver<Objective, Output, Strategy, DeviceParams, Constraint...> {
    public:
        DFSSolver(Model<Objective, Output, Constraint...> model, Strategy strategy, DeviceParams params) :
            Solver<Objective, Output, Strategy, DeviceParams, Constraint...>(model, strategy, params) {
            if (params.nGroups != 1) throw std::invalid_argument("DFSSolver uses a single group of threads");
        }

        /**
         * @brief Solve the problem
         * @param searchLimit Limit after which the search is stopped
         * @param printLimit Limit after which the statistics are printed
         */
        void solve(SearchLimit auto searchLimit, SearchLimit auto printLimit) {
            std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

            while (!this->statistics.completed && !searchLimit(this->statistics)) {
                this->parallelFor([=](Context ctx, auto solver) {
                    if (solver.firstSearch) solver.data.reset(ctx);
                    while (true) {
                        // Stop if the limit is reached
                        bool stop = ctx.item.get_local_id(0) == 0 && (
                            searchLimit(*solver.statistics) || printLimit(*solver.statistics - solver.statistics[1])
                        );
                        stop = sycl::group_broadcast(ctx.item.get_group(), stop, 0);
                        if (stop) break;

                        if (solver.exploreCurrent(ctx) || solver.moveLeft(ctx)) {
                            if (solver.moveRight(ctx)) {
                                solver.statistics->completed = true;
                                break;
                            }
                        }
                    }
                    //if (ctx.item.get_local_id(0) == 0) printf("Passes: %ld\n", solver.constraints.nPasses);
                });

                std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
                float time = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count() / 1000.0;
                std::cerr << "[" << time << "] " << this->statistics << std::endl;
            }
        }
    };

}

#endif