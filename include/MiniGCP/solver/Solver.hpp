#ifndef MINIGCP_SOLVER
#define MINIGCP_SOLVER

#include <cstdint>
#include <optional>
#include <utility>
#include "sycl/sycl.hpp"
#include "MiniGCP/model/Model.hpp"
#include "MiniGCP/constraints/Constraint.hpp"
#include "MiniGCP/search/SearchLimit.hpp"
#include "MiniGCP/search/SearchStatistics.hpp"
#include "MiniGCP/search/SearchStrategy.hpp"
#include "MiniGCP/solver/ConstraintStore.hpp"
#include "MiniGCP/solver/Context.hpp"
#include "MiniGCP/solver/DataStore.hpp"
#include "MiniGCP/solver/DeviceParams.hpp"
#include "MiniGCP/state/IntVar.hpp"
#include "MiniGCP/state/Objective.hpp"
#include "MiniGCP/state/Ptr.hpp"

namespace cp {

    /**
     * @brief Device-side solver base class
     */
    template<Objective Objective, SearchStrategy Strategy, IntVarPtr Variables, IsDeviceParams DeviceParams, Constraint... Constraint>
    class DeviceSolver {
    public:
        Objective objective;
        Strategy strategy;
        Ref<DecisionOf<Strategy>, Scope::state> decision;
        DataStore<DecisionOf<Strategy>, Variables, DeviceParams::localLocal, DeviceParams::localState, DeviceParams::localTemporary> data;
        ConstraintStore<Constraint...> constraints;
        SearchStatistics* statistics; // current stats, previous stats

        DeviceSolver(Model<Objective, Strategy, Variables, Constraint...>& model) :
            objective(model.objective),
            strategy(model.strategy),
            decision(model.allocator),
            data(model.variables, model.n) {}

        void initialize(sycl::queue& queue, Model<Objective, Strategy, Variables, Constraint...>& model, uint32_t nGroups, uint32_t nLocals, uint32_t nStates) {
            data.initialize(queue, model.allocator.getData(), model.allocator.getTemporarySize(), nGroups, nLocals, nStates);
            constraints.initialize(queue, model.constraints.get());
            statistics = sycl::malloc_device<SearchStatistics>(2, queue);
            SearchStatistics stats;
            queue.memcpy(statistics, &stats, sizeof(SearchStatistics)).wait();
        }

        void destroy(sycl::queue& queue) const {
            data.destroy(queue);
            constraints.destroy(queue);
            sycl::free(statistics, queue);
        }

        void invalidate() {
            data.invalidate();
            constraints.invalidate();
            statistics = nullptr;
        }


        /**
         * @brief Explore the current node
         * @param ctx Current context
         * @return Whether the node has children
         */
        bool exploreCurrent(Context ctx) const {
            if (ctx.item.get_local_id(0) == 0) statistics->addNode();
            bool inconsistent = false;

            // Get global objective value
            if (ctx.item.get_local_id(0) == 0) {
                DomainChange change = objective.update(ctx, statistics->objective);
                if ((change & DomainChange::inconsistency) == DomainChange::inconsistency) inconsistent = true;
            }
            inconsistent = sycl::group_broadcast(ctx.item.get_group(), inconsistent, 0);

            // Fixpoint
            if (!inconsistent) inconsistent = constraints.fixpoint(ctx);
            if (inconsistent) {
                if (ctx.item.get_local_id(0) == 0) statistics->addFailure();
                return false;
            }

            // Get decision
            std::optional<DecisionOf<Strategy>> d = strategy.split(ctx);
            if (d) {
                if (ctx.item.get_local_id(0) == 0) decision[ctx] = *d;
                return true;
            }
            else {
                int32_t obj = objective.value(ctx);
                data.solution(ctx, obj);
                if (ctx.item.get_local_id(0) == 0) {
                    //printf("Objective: %d\n", obj);
                    statistics->addSolution();
                    statistics->updateObjective(obj);
                }
                return false;
            }
        }

        /**
         * @brief Evaluate search limits
         * @param ctx Current context
         * @param searchLimit Limit after which the search is stopped
         * @param printLimit Limit after which the statistics are printed
         * @return Whether the search should continue
         */
        bool continueSearch(Context ctx, SearchLimit auto searchLimit, SearchLimit auto printLimit) const {
            // Check only with first thread to make sure all threads get the same value
            bool stop = ctx.item.get_local_id(0) == 0 &&
                (searchLimit(*statistics) || printLimit(*statistics - statistics[1]));
            return !sycl::group_broadcast(ctx.item.get_group(), stop, 0);
        }
    };



    /**
     * @brief CP solver base class
     */
    template<Objective Objective, SearchStrategy Strategy, IntVarPtr Variables, IsDeviceParams DeviceParams, Constraint... Constraint>
    class Solver {
    public:
        Solver(Model<Objective, Strategy, Variables, Constraint...>& model, DeviceParams params) :
            queue(params.selector, sycl::property_list()),
            params(params),
            solver(model),
            solution(model.n) {}

        ~Solver() {
            solver.destroy(queue);
        }

        Solver(Solver const& other) = delete;

        Solver(Solver&& other) :
            queue(std::move(other.queue)),
            params(std::move(other.params)),
            solver(other.solver),
            statistics(std::move(other.statistics)),
            solution(std::move(other.solution)) {
            other.solver.invalidate();
        }

        /**
         * @brief Get the search statistics
         */
        SearchStatistics getStatistics() const {
            return statistics;
        }

        /**
         * @brief Get the values of the output variables
         */
        std::span<int32_t const> getSolution() const {
            return solution;
        }


    protected:
        /**
         * @brief Initialize the solver.
         * This is done outside the constructor to allow derived solvers to allocate data in their constructor.
         * @param model Final CP model
         * @param nLocals Number of local data blocks to allocate
         * @param nStates Number of state data blocks to allocate
         */
        void initialize(Model<Objective, Strategy, Variables, Constraint...>& model, uint32_t nLocals, uint32_t nStates) {
            solver.initialize(queue, model, params.nGroups, nLocals, nStates);
        }

        /**
         * @brief Launch a solving kernel
         * @param searchLimit Limit after which the search is stopped
         * @param endStage Stage at which the search is stopped
         * @param kernel The kernel
         */
        void solveWith(SearchLimit auto searchLimit, uint32_t endStage, auto kernel) {
            std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

            while (statistics.stage != endStage && !searchLimit(this->statistics)) {
                queue.memcpy(solver.statistics + 1, solver.statistics, sizeof(SearchStatistics)).wait();
                
                auto solver = this->solver;
                queue.submit([&](sycl::handler& handler) {
                    auto local = solver.data.getLocalMemory(handler);
                    sycl::stream error(8192, 1024, handler);

                    handler.parallel_for(sycl::nd_range<1>(params.nGroups * DeviceParams::groupSize, DeviceParams::groupSize), [=](sycl::nd_item<1> item) {
                        Context ctx = solver.data.getContext(item, error, local);
                        if (solver.data.isActive(ctx)) solver.data.restore(ctx);
                        kernel(ctx, solver);
                        if (solver.data.isActive(ctx)) solver.data.save(ctx);
                    });
                }).wait();

                queue.memcpy(&statistics, solver.statistics, sizeof(SearchStatistics)).wait();
                solver.data.getOutput(queue, params.nGroups, statistics.objective, solution.data());

                std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
                float time = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count() / 1000.0;
                std::cerr << "[" << time << "] " << this->statistics << std::endl;
            }
        }


    private:
        sycl::queue queue;
        DeviceParams params;
        DeviceSolver<Objective, Strategy, Variables, DeviceParams, Constraint...> solver;
        SearchStatistics statistics;
        std::vector<int32_t> solution;
    };

}

#endif