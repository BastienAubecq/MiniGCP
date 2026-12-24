#ifndef MINIGCP_SEARCH
#define MINIGCP_SEARCH

#include <cstdint>
#include <optional>
#include <concepts>
#include <type_traits>
#include "MiniGCP/search/Branches.hpp"
#include "MiniGCP/solver/Context.hpp"

namespace cp {

    template<typename T>
    inline constexpr bool is_optional_branches_v = false;

    template<Branches T>
    inline constexpr bool is_optional_branches_v<std::optional<T>> = true;

    template<typename T>
    concept IsOptionalBranches = is_optional_branches_v<T>;


    template<typename T>
    concept Branching = requires(T search, Context ctx) {
        /**
         * @brief Get the branches from a node to its children.
         * This function is called by a group of threads.
         * All threads must return the same value.
         * @param ctx Current context
         * @return The branches
         */
        { search.branch(ctx) } -> IsOptionalBranches;

        /**
         * @brief Get the maximum number of left branches on any path from the root
         * of the search tree to a leaf with this branching.
         * This function is called on the host.
         */
        { search.maxDepth() } -> std::same_as<uint32_t>;
    };


    template<Branching Branching>
    using BranchesOf = std::remove_reference_t<decltype(*std::declval<Branching>().branch(std::declval<Context>()))>;

}

#endif