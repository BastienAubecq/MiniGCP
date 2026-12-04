#ifndef MINIGCP_SEARCH_LIMIT
#define MINIGCP_SEARCH_LIMIT

#include <concepts>
#include <type_traits>
#include "sycl/sycl.hpp"
#include "MiniGCP/search/SearchStatistics.hpp"

namespace cp {

    /**
     * @brief Search limit function.
     * It determines whether the search should be stopped based on the current search statistics.
     */
    template<typename T>
    concept SearchLimit = sycl::is_device_copyable_v<T> &&
        std::invocable<T, SearchStatistics> &&
        std::same_as<std::invoke_result_t<T, SearchStatistics>, bool>;


    /**
     * @brief Search limit : fully explore the search tree
     */
    inline auto noLimit = [](SearchStatistics) {
        return false;
    };


    /**
     * @brief Search limit : stop after n nodes
     */
    inline auto nodeLimit(uint32_t n) {
        return [=](SearchStatistics stats) {
            return stats.nNodes >= n;
        };
    }


    /**
     * @brief Search limit : stop after n solutions
     */
    inline auto solutionLimit(uint32_t n) {
        return [=](SearchStatistics stats) {
            return stats.nSolutions >= n;
        };
    }

}

#endif