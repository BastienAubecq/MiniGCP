#ifndef MINIGCP_SEARCH_LIMIT
#define MINIGCP_SEARCH_LIMIT

#include <concepts>
#include <type_traits>
#include "MiniGCP/search/Statistics.hpp"

namespace cp {

    /**
     * @brief Limit function.
     * It determines whether the search should be stopped based on the current search statistics.
     */
    template<typename T>
    concept Limit = std::invocable<T, Statistics> &&
        std::same_as<std::invoke_result_t<T, Statistics>, bool>;


    /**
     * @brief Limit : fully explore the search tree
     */
    inline auto noLimit = [](Statistics) {
        return false;
    };


    /**
     * @brief Limit : stop after n nodes
     */
    inline auto nodeLimit(uint32_t n) {
        return [=](Statistics stats) {
            return stats.nNodes >= n;
        };
    }


    /**
     * @brief Limit : stop after n solutions
     */
    inline auto solutionLimit(uint32_t n) {
        return [=](Statistics stats) {
            return stats.nSolutions >= n;
        };
    }

}

#endif