#ifndef MINIGCP_SEARCH_STATISTICS
#define MINIGCP_SEARCH_STATISTICS

#include <cstdint>
#include <ostream>

namespace cp {

    /**
     * @brief Statistics collected by the solver during the search
     */
    class SearchStatistics {
    public:
        /**
         * @brief Number of nodes explored
         */
        uint32_t nNodes = 0;

        /**
         * @brief Number of solutions found
         */
        uint32_t nSolutions = 0;

        /**
         * @brief Number of failures
         */
        uint32_t nFailures = 0;

        /**
         * @brief Number of subproblems generated
         */
        uint32_t nGeneratedSubproblems = 0;

        /**
         * @brief Number of subproblems assigned
         */
        uint32_t nAssignedSubproblems = 0;

        /**
         * @brief Number of subproblems solved
         */
        uint32_t nSolvedSubproblems = 0;

        /**
         * @brief Best objective value found for an optimization problem
         */
        int32_t objective = INT32_MAX;

        /**
         * @brief Solving stage
         */
        uint32_t stage = 0;


        /**
         * @brief Increment the node counter
         */
        void addNode() {
            u32_atomic(nNodes).fetch_add(1);
        }

        /**
         * @brief Increment the solution counter
         */
        void addSolution() {
            u32_atomic(nSolutions).fetch_add(1);
        }

        /**
         * @brief Increment the failure counter
         */
        void addFailure() {
            u32_atomic(nFailures).fetch_add(1);
        }

        /**
         * @brief Increment the generated subproblem counter
         * @return Subproblem index
         */
        uint32_t addGeneratedSubproblem() {
            return u32_atomic(nGeneratedSubproblems).fetch_add(1);
        }

        /**
         * @brief Decrement the generated subproblem counter
         * @return Subproblem index
         */
        void removeGeneratedSubproblem() {
            u32_atomic(nGeneratedSubproblems).fetch_sub(1);
        }

        /**
         * @brief Increment the assigned subproblem counter
         * @return Subproblem index
         */
        uint32_t addAssignedSubproblem() {
            return u32_atomic(nAssignedSubproblems).fetch_add(1);
        }

        /**
         * @brief Decrement the assigned subproblem counter
         */
        void removeAssignedSubproblem() {
            u32_atomic(nAssignedSubproblems).fetch_sub(1);
        }

        /**
         * @brief Increment the solved subproblem counter
         */
        void addSolvedSubproblem() {
            u32_atomic(nSolvedSubproblems).fetch_add(1);
        }
        
        /**
         * @brief Update the objective value
         * @param value New value
         */
        void updateObjective(int32_t value) {
            i32_atomic(objective).fetch_min(value);
        }


    private:
        using i32_atomic = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>;
        using u32_atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>; 
    };


    inline std::ostream& operator<<(std::ostream& stream, SearchStatistics const& stats) {
        stream << 
            stats.nNodes << " nodes, " <<
            stats.nSolutions << " solutions, " <<
            stats.nFailures << " failures, " <<
            stats.nSolvedSubproblems << "/" << stats.nAssignedSubproblems << "/" << stats.nGeneratedSubproblems <<
            " subproblems, objective = " << stats.objective <<
            ", stage " << stats.stage;
        return stream;
    }

    inline SearchStatistics operator+(SearchStatistics stats1, SearchStatistics stats2) {
        return SearchStatistics(
            stats1.nNodes + stats2.nNodes,
            stats1.nSolutions + stats2.nSolutions,
            stats1.nFailures + stats2.nFailures,
            stats1.nGeneratedSubproblems + stats2.nGeneratedSubproblems,
            stats1.nAssignedSubproblems + stats2.nAssignedSubproblems,
            stats1.nSolvedSubproblems + stats2.nSolvedSubproblems,
            stats1.objective + stats2.objective
        );
    }

    inline SearchStatistics operator-(SearchStatistics stats1, SearchStatistics stats2) {
        return SearchStatistics(
            stats1.nNodes - stats2.nNodes,
            stats1.nSolutions - stats2.nSolutions,
            stats1.nFailures - stats2.nFailures,
            stats1.nGeneratedSubproblems - stats2.nGeneratedSubproblems,
            stats1.nAssignedSubproblems - stats2.nAssignedSubproblems,
            stats1.nSolvedSubproblems - stats2.nSolvedSubproblems,
            stats1.objective - stats2.objective
        );
    }

}

#endif